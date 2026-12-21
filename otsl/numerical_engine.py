"""OTSL-based numerical shape inference engine for ONNX models.

This module provides an :func:`infer_shapes` function whose interface mirrors
``onnx.shape_inference.infer_shapes``.  Internally it evaluates the bundled
OTSL operator specifications to compute output shapes numerically.
"""

from __future__ import annotations

import copy
import itertools
import math
from dataclasses import dataclass
import operator
import re
from typing import Any, Callable

import numpy as np
import onnx
from onnx import ModelProto, TensorProto, TypeProto, helper, numpy_helper

from .ast import (
    BinOp,
    Expr,
    FuncCall,
    Identifier,
    IfExpr,
    IndexExpr,
    LetStmt,
    NumberLit,
    RequireStmt,
    ResultStmt,
    ShapeLiteral,
    ShapeSpec,
    StringLit,
    UnknownDim,
)
from .dim_algebra import NUMERICAL_ALGEBRA, DimAlgebra, current_algebra, use_algebra
from .conditions import select_spec
from .embedding import embedded_specs
from .loader import load_all_spec_blocks, normalize_domain, spec_domains

__all__ = ["infer_shapes", "OtslNumericalShapeInferenceEngine"]

# Sentinel for unknown dimensions (data-dependent).
_UNKNOWN = None
DimValue = int | str | None


# ---------------------------------------------------------------------------
# Built-in OTSL functions
# ---------------------------------------------------------------------------


_INT64_MAX = 2**63 - 1


def _is_known_int(value: Any) -> bool:
    """Return ``True`` when *value* is a concrete integer dimension."""
    return current_algebra().is_known(value)


def _is_dim_name(value: Any) -> bool:
    """Return ``True`` when *value* is a dimension name (``dim_param``)."""
    return current_algebra().is_name(value)


def _is_known_number(value: Any) -> bool:
    """Return ``True`` for a concrete numeric tensor element (bools included)."""
    return isinstance(
        value, (int, float, np.integer, np.floating, np.bool_)
    ) or _is_known_int(value)


def _python_scalar(value: Any) -> Any:
    """Convert a numpy scalar or a known dimension of the algebra in effect
    (e.g. a sympy ``Integer``) to the equivalent plain Python scalar."""
    if isinstance(value, np.generic):
        return value.item()
    if _is_known_int(value) and not isinstance(value, int):
        return int(value)
    return value


# ---------------------------------------------------------------------------
# Dimension arithmetic with symbolic / unknown operands
# ---------------------------------------------------------------------------
#
# Dimension names and anonymous unknown dimensions (``None``) must never meet
# Python operators directly: ``"H" * 3`` silently yields ``"HHH"``.  The
# helpers below delegate to the dimension algebra in effect (``dim_algebra``),
# which defines how names and unknowns combine.  The numerical algebra only
# applies exact identities (``x + 0``, ``x * 1``, ``x * 0``, ...) and returns
# ``None`` (unknown) for everything else.


def _is_symbolic_or_unknown(value: Any) -> bool:
    """Return ``True`` for a dimension name or an unknown (``None``) dim."""
    return current_algebra().is_symbolic_or_unknown(value)


def _is_const(value: Any, const: int) -> bool:
    return _is_known_int(value) and value == const


def _dim_add(a: Any, b: Any) -> Any:
    return current_algebra().add(a, b)


def _dim_sub(a: Any, b: Any) -> Any:
    return current_algebra().sub(a, b)


def _dim_mul(a: Any, b: Any) -> Any:
    return current_algebra().mul(a, b)


def _dim_floordiv(a: Any, b: Any) -> Any:
    return current_algebra().floordiv(a, b)


def _dim_ceildiv(a: Any, b: Any) -> Any:
    """``ceil(a / b)``; unknown unless *b* is a known positive integer or
    both operands are known."""
    if _is_known_int(a) and _is_known_int(b):
        return -((-a) // b)
    if _is_known_int(b) and b > 0:
        return _dim_floordiv(_dim_add(a, b - 1), b)
    return None


def _dim_prod(dims: Any) -> Any:
    """Product of the dimensions *dims* (``1`` for none)."""
    result: Any = 1
    for d in dims:
        result = _dim_mul(result, d)
    return result


def _dim_decide(op: str, a: Any, b: Any) -> bool | None:
    """Evaluate the comparison *op* on two dimensions with the algebra in
    effect; ``None`` when an operand is unknown or the algebra cannot
    decide it.

    Every algebra signals an undecidable ordering with a ``TypeError``
    (a name against an integer in the numerical algebra,
    ``UndecidableComparison`` in the sympy algebra), so all of them count
    as "not decided".  Only pass dimensions.
    """
    if a is None or b is None:
        return None
    algebra = current_algebra()
    try:
        return algebra.truth(algebra.compare(op, a, b))
    except TypeError:
        return None


def _to_shape(val: Any) -> list[DimValue]:
    """Coerce *val* to a shape (list of dimension ints or None)."""
    if isinstance(val, (list, tuple)):
        return list(val)
    raise TypeError(f"Cannot coerce {type(val).__name__} to shape: {val!r}")


def _to_elem_type(val: Any) -> int:
    """Coerce *val* to an element type (a ``TensorProto.DataType`` value).

    A string names the data type (``"FLOAT"``, ``"int32"``), as the ``to``
    attribute of Cast before opset 6 does.
    """
    if isinstance(val, str):
        name = val.upper()
        if name == "UNDEFINED" or name not in TensorProto.DataType.keys():
            raise ValueError(f"unknown element type name {val!r}")
        return TensorProto.DataType.Value(name)
    return int(val)


def _builtin_shape(args: list[Any]) -> list[DimValue]:
    """``shape(X)`` - return the shape of tensor *X*."""
    (val,) = args
    return _to_shape(val)


def _builtin_dim(args: list[Any]) -> DimValue:
    """``dim(X, i)`` - return dimension *i* (supports negative indexing)."""
    shape, idx = args
    shape = _to_shape(shape)
    idx = int(idx)
    rank = len(shape)
    if idx < 0:
        idx += rank
    if idx < 0 or idx >= rank:
        raise ValueError(f"dim index {idx} out of bounds for rank {rank}")
    return shape[idx]


def _builtin_rank(args: list[Any]) -> int:
    """``rank(X)`` - number of dimensions."""
    (val,) = args
    return len(_to_shape(val))


def _builtin_prefix(args: list[Any]) -> list[DimValue]:
    """``prefix(X, k)`` - first *k* dimensions (negative *k* -> all but last |k|)."""
    shape, k = args
    shape = _to_shape(shape)
    if k < 0:
        end = len(shape) + k
        return shape[:max(end, 0)]
    return shape[:k]


def _builtin_suffix(args: list[Any]) -> list[DimValue]:
    """``suffix(X, k)`` - dimensions from index *k* onwards."""
    shape, k = args
    shape = _to_shape(shape)
    return shape[k:]


def _broadcast_two(s1: list[DimValue], s2: list[DimValue]) -> list[DimValue]:
    """NumPy-style shape broadcast.

    A known dimension other than 1 wins against a symbolic or unknown one:
    the latter must be 1 or equal to it, so the result is the known size
    either way.
    """
    result: list[DimValue] = []
    r = max(len(s1), len(s2))
    s1 = [1] * (r - len(s1)) + list(s1)
    s2 = [1] * (r - len(s2)) + list(s2)
    for a, b in zip(s1, s2):
        a_known, b_known = _is_known_int(a), _is_known_int(b)
        if a_known and not b_known:
            result.append(b if a == 1 else a)
        elif b_known and not a_known:
            result.append(a if b == 1 else b)
        elif not a_known:
            result.append(a if a == b else None)
        elif a == b:
            result.append(a)
        elif a == 1:
            result.append(b)
        elif b == 1:
            result.append(a)
        else:
            raise ValueError(f"Broadcast incompatible: {a} vs {b}")
    return result


def _builtin_broadcast(args: list[Any]) -> list[int | None]:
    """``broadcast(s1, s2)``."""
    s1, s2 = args
    return _broadcast_two(_to_shape(s1), _to_shape(s2))


def _builtin_broadcast_all(args: list[Any]) -> list[int | None]:
    """``broadcast_all(Xs)`` - multidirectional broadcast of a variadic family."""
    (shapes,) = args
    shapes = list(shapes)
    if not shapes:
        raise ValueError("broadcast_all needs at least one shape")
    result = _to_shape(shapes[0])
    for other in shapes[1:]:
        result = _broadcast_two(result, _to_shape(other))
    return result


def _builtin_concat(args: list[Any]) -> list[int | None]:
    """``concat(s1, s2)`` - concatenate two shapes."""
    s1, s2 = args
    return _to_shape(s1) + _to_shape(s2)


def _builtin_concat_shape(args: list[Any]) -> list[int | None]:
    """Compute ONNX Concat output shape from a variadic input family and axis."""
    inputs, axis = args
    if not inputs:
        raise ValueError("concat_shape requires at least one input")
    first = _to_shape(inputs[0])
    r = len(first)
    axis = _builtin_normalize_axis([axis, r])
    input_shapes = [first] + [_to_shape(inp) for inp in inputs[1:]]
    for shape in input_shapes[1:]:
        if len(shape) != r:
            raise ValueError(
                f"concat_shape rank mismatch: expected rank {r}, got {len(shape)}"
            )
    result: list[int | None] = []
    for j in range(r):
        if j == axis:
            total: Any = 0
            for shape in input_shapes:
                total = _dim_add(total, shape[j])
            result.append(total)
        else:
            # All inputs have the same size here, so a known size wins over a
            # symbolic or unknown one, and two different known sizes are an
            # error wherever they occur.  Otherwise the first real name is
            # kept; an anonymous unknown or an ``unk__N`` placeholder gives
            # way to a later name.
            ref = first[j]
            for shape in input_shapes[1:]:
                current = shape[j]
                if _is_known_int(current):
                    if not _is_known_int(ref):
                        ref = current
                    elif ref != current:
                        raise ValueError(
                            f"concat_shape mismatch at axis {j}: {ref} vs {current}"
                        )
                elif ref is None or (
                    _is_unknown_placeholder(ref)
                    and current is not None
                    and not _is_unknown_placeholder(current)
                ):
                    ref = current
            result.append(ref)
    return result


def _builtin_permute(args: list[Any]) -> list[int | None]:
    """``permute(shape, perm)`` - reorder dimensions."""
    shape, perm = args
    shape = _to_shape(shape)
    perm = list(perm)
    return [shape[i] for i in perm]


def _builtin_normalize_axis(args: list[Any]) -> int:
    """``normalize_axis(axis, rank)`` - handle negative axis values."""
    axis, rank = args
    axis = int(axis)
    rank = int(rank)
    if rank == 0:
        raise ValueError("normalize_axis requires rank > 0")
    if 0 <= axis < rank:
        return axis
    if -rank <= axis < 0:
        return axis + rank
    raise ValueError(f"axis {axis} out of range for rank {rank}")


def _builtin_reverse_perm(args: list[Any]) -> list[int]:
    """``reverse_perm(rank)`` - default transpose permutation."""
    (rank,) = args
    return list(range(rank - 1, -1, -1))


def _builtin_ones(args: list[Any]) -> list[int]:
    """``ones(rank)`` - list of ones of length *rank*."""
    (rank,) = args
    return [1] * rank


def _builtin_iota(args: list[Any]) -> list[int]:
    """``iota(n)`` - ascending integer list [0, ..., n-1]."""
    (count,) = args
    return list(range(int(count)))


def _builtin_repeat(args: list[Any]) -> list[Any]:
    """``repeat(value, count)`` - repeat a value count times."""
    value, count = args
    return [value] * int(count)


def _builtin_length(args: list[Any]) -> int:
    """``length(value)`` - length of a list-like value."""
    (value,) = args
    return len(value)


def _eval_output_count_func(env: _EvalEnv) -> int:
    """Evaluate ``output_count()`` for the current ONNX node."""
    return len(env.node_output_types)


def _builtin_overlay(args: list[Any]) -> list[int | None]:
    """``overlay(values, base, axes)`` - replace base axes with values."""
    values, base, axes = args
    base_shape = list(_to_shape(base))
    values = list(values)
    axes = list(axes)
    if not values:
        return base_shape
    if not axes:
        return list(_to_shape(values))
    for axis, value in zip(axes, values):
        ax = int(axis)
        if ax < 0:
            ax += len(base_shape)
        base_shape[ax] = value
    return base_shape


def _builtin_floordiv(args: list[Any]) -> int | None:
    """``floordiv(a, b)`` - integer division with unknown propagation."""
    left, right = args
    if _is_const(right, 0):
        return None
    return _dim_floordiv(left, right)


def _builtin_resolve_reshape(args: list[Any]) -> list[int | None]:
    """``resolve_reshape(input_shape, target)`` - ONNX reshape semantics.

    * ``0`` in *target* -> copy from *input_shape* (unless *allowzero* is set).
    * ``-1`` in *target* -> infer from total size.

    An optional third argument ``allowzero`` (default 0) controls whether
    ``0`` means "copy" (0) or literal zero (1).
    """
    input_shape = _to_shape(args[0])
    target = list(args[1])
    allowzero = args[2] if len(args) > 2 else 0
    if allowzero not in (0, 1):
        raise ValueError("allowzero must be 0 or 1")

    # Handle 0s: copy dimension from input (unless allowzero)
    result = []
    neg_idx = None
    for i, t in enumerate(target):
        if t == -1:
            if neg_idx is not None:
                raise ValueError("reshape target may contain at most one -1")
            neg_idx = i
            result.append(t)
        elif t == 0 and not allowzero and i < len(input_shape):
            result.append(input_shape[i])
        elif t == 0 and not allowzero:
            raise ValueError(
                "reshape target copies an input dimension that does not exist"
            )
        elif _is_known_int(t) and t < -1:
            raise ValueError("reshape target dimensions must be >= -1")
        else:
            result.append(t)

    # Handle -1: infer from total.  The element counts are products in the
    # dimension algebra, so a symbolic input can still resolve the -1
    # (e.g. [N, 3, 4] to [0, -1] gives 12 when the algebra cancels N).
    total = _dim_prod(input_shape)
    if neg_idx is not None:
        # The -1 placeholder must never leak into the result; it stays
        # unknown unless the total size below can be resolved.
        result[neg_idx] = None
        other = _dim_prod(d for i, d in enumerate(result) if i != neg_idx)
        if _is_known_int(total) and _is_known_int(other):
            if other > 0:
                if total % other != 0:
                    raise ValueError("reshape total element count is inconsistent")
                result[neg_idx] = total // other
        elif total is not None and other is not None and not _is_const(other, 0):
            # Exact for a valid model, whose element count is divisible.
            result[neg_idx] = _dim_floordiv(total, other)
    else:
        output_total = _dim_prod(result)
        if (
            _is_known_int(total) and _is_known_int(output_total)
            and output_total != total
        ):
            raise ValueError("reshape total element count is inconsistent")

    return result


def _builtin_squeeze_shape(args: list[Any]) -> list[int | None]:
    """``squeeze_shape(shape, axes)`` - remove dimensions at *axes*.

    Empty *axes* removes every dimension of size 1.  That needs every
    dimension to be known: an unknown one may or may not be 1, so the output
    rank cannot be determined and a ``ValueError`` is raised.
    """
    shape, axes = args
    shape = _to_shape(shape)
    axes = list(axes)
    rank = len(shape)
    if not axes:
        if not all(_is_known_int(d) for d in shape):
            raise ValueError("squeeze without axes needs fully known dimensions")
        return [d for d in shape if d != 1]
    normalised = {(a + rank if a < 0 else a) for a in axes}
    return [d for i, d in enumerate(shape) if i not in normalised]


def _builtin_unsqueeze_shape(args: list[Any]) -> list[int | None]:
    """``unsqueeze_shape(shape, axes)`` - insert 1-dimensions at *axes*."""
    shape, axes = args
    shape = _to_shape(shape)
    axes = list(axes)
    out_rank = len(shape) + len(axes)
    normalised = sorted((a + out_rank if a < 0 else a) for a in axes)
    result = list(shape)
    for offset, ax in enumerate(normalised):
        result.insert(ax, 1)
    return result


def _builtin_prod(args: list[Any]) -> int | None:
    """``prod(shape)`` - product of dimension values."""
    return _dim_prod(_to_shape(args[0]))


def _builtin_sum(args: list[Any]) -> int | None:
    """``sum(values)`` - sum of a list of dimension values (``0`` for none)."""
    result: Any = 0
    for d in _to_shape(args[0]):
        result = _dim_add(result, d)
    return result


def _builtin_subshape(args: list[Any]) -> list[int | None]:
    """``subshape(shape, start, end[, step])`` - slice a shape list.

    *step* (positive, 1 by default) takes every *step*-th element.
    """
    shape, start, end, *rest = args
    step = int(rest[0]) if rest else 1
    if len(rest) > 1 or step < 1:
        raise ValueError("subshape takes one positive step")
    dims = _to_shape(shape)
    rank = len(dims)

    if start is None:
        start = 0
    if end is None:
        end = rank

    start = int(start)
    end = int(end)

    if start < 0:
        start = max(start + rank, 0)
    if end < 0:
        end = max(end + rank, 0)

    start = min(max(start, 0), rank)
    end = min(max(end, 0), rank)
    if end < start:
        end = start

    return dims[start:end:step]


def _builtin_unknown_nonnegative(args: list[Any]) -> None:
    """``unknown_nonnegative()`` - unknown data-dependent dimension."""
    return _UNKNOWN


def _builtin_reduce_shape(args: list[Any]) -> list[int | None]:
    """``reduce_shape(shape, axes, keepdims)`` - compute output shape of reduction."""
    shape, axes, keepdims = args
    shape = _to_shape(shape)
    rank = len(shape)
    if axes and not all(_is_known_int(a) for a in axes):
        # Which axes are reduced is unknown.  With keepdims every dimension
        # either stays or becomes 1; without it the rank is unknown, since
        # duplicate axes cannot be ruled out.
        if not keepdims:
            raise ValueError("reduce_shape needs known axes without keepdims")
        return [1 if _is_const(d, 1) else _UNKNOWN for d in shape]
    if not axes:
        # Empty axes -> reduce all dimensions
        normalised = set(range(rank))
    else:
        axes = list(axes)
        normalised = {(a + rank if a < 0 else a) for a in axes}
    result: list[int | None] = []
    for i, d in enumerate(shape):
        if i in normalised:
            if keepdims:
                result.append(1)
            # else: skip (dimension removed)
        else:
            result.append(d)
    return result


def _builtin_tile_shape(args: list[Any]) -> list[int | None]:
    """``tile_shape(shape, repeats)`` - multiply dims by repeats."""
    shape, repeats = args
    shape = _to_shape(shape)
    repeats = list(repeats)
    # Pad to same length
    while len(shape) < len(repeats):
        shape = [1] + shape
    while len(repeats) < len(shape):
        repeats = [1] + repeats
    return [_dim_mul(d, r) for d, r in zip(shape, repeats)]


def _builtin_slice_shape(args: list[Any]) -> list[int | None]:
    """``slice_shape(shape, starts, ends, axes, steps)`` - ONNX Slice output shape."""
    shape, starts, ends, axes, steps = args
    shape = _to_shape(shape)
    rank = len(shape)
    result = list(shape)
    if not all(_is_known_int(a) for a in axes):
        # Any axis may be sliced: every dimension becomes unknown.
        return [_UNKNOWN] * rank
    for i in range(len(axes)):
        ax = axes[i]
        if ax < 0:
            ax += rank
        s = starts[i]
        e = ends[i]
        st = steps[i] if i < len(steps) else 1
        dim_size = shape[ax]
        if not all(_is_known_int(v) for v in (dim_size, s, e, st)):
            # x[0:end] with step 1 keeps a whole axis whose size is not a
            # known integer when *end* provably reaches past its end.
            whole_axis = (
                s == 0 and st == 1 and dim_size is not None
                and (e == dim_size or (_is_known_int(e) and e >= _INT64_MAX))
            )
            result[ax] = dim_size if whole_axis else _UNKNOWN
            continue
        if st > 0:
            # Clamp for positive step
            if s < 0:
                s = max(s + dim_size, 0)
            else:
                s = min(s, dim_size)
            if e < 0:
                e = max(e + dim_size, 0)
            else:
                e = min(e, dim_size)
            result[ax] = max(0, math.ceil((e - s) / st))
        elif st < 0:
            # Clamp for negative step
            if s < 0:
                s = max(s + dim_size, -1)
            else:
                s = min(s, dim_size - 1)
            if e < 0:
                e = max(e + dim_size, -1)
            else:
                e = min(e, dim_size - 1)
            if s > e:
                result[ax] = max(0, math.ceil((s - e) / (-st)))
            else:
                result[ax] = 0
        else:
            result[ax] = None
    return result


def _builtin_pad_shape(args: list[Any]) -> list[int | None]:
    """``pad_shape(shape, pads, axes)`` - add padding to shape dimensions."""
    shape = _to_shape(args[0])
    pads = list(args[1])
    axes = list(args[2]) if len(args) > 2 and args[2] else None
    rank = len(shape)

    if axes is not None:
        if not all(_is_known_int(a) for a in axes):
            # Any axis may be padded: every dimension becomes unknown.
            return [_UNKNOWN] * rank
        n = len(axes)
        normalised = [(a + rank if a < 0 else a) for a in axes]
        result = list(shape)
        for j, ax in enumerate(normalised):
            if 0 <= ax < rank:
                d = shape[ax]
                begin = pads[j] if j < len(pads) else 0
                end = pads[j + n] if (j + n) < len(pads) else 0
                result[ax] = _dim_add(_dim_add(d, begin), end)
        return result

    # pads format: [x1_begin, x2_begin, ..., xn_begin, x1_end, ..., xn_end]
    result: list[int | None] = []
    for i in range(rank):
        d = shape[i]
        begin = pads[i] if i < len(pads) else 0
        end = pads[i + rank] if (i + rank) < len(pads) else 0
        result.append(_dim_add(_dim_add(d, begin), end))
    return result


def _builtin_split_shape(args: list[Any]) -> list[int | None]:
    """``split_shape(shape, axis, sizes)`` - compute first split output shape.

    For the Split operator we only compute the *first* output here.
    The engine handles the multi-output case specially.
    """
    shape, axis, sizes = args
    shape = _to_shape(shape)
    result = list(shape)
    if sizes:
        result[axis] = sizes[0]
    return result


def _builtin_split_shapes(args: list[Any]) -> list[list[int | None]]:
    """``split_shapes(shape, axis, sizes, num_outputs)`` - compute all split shapes."""
    input_shape, axis, sizes, num_outputs = args
    shape = _to_shape(input_shape)
    axis = int(axis)
    rank = len(shape)
    if axis < 0:
        axis += rank

    split_sizes = list(sizes) if sizes else []
    if not split_sizes:
        count = int(num_outputs)
        if count <= 0:
            return []
        dim = shape[axis]
        if not _is_known_int(dim):
            # A symbolic or unknown axis splits into parts of unknown size.
            split_sizes = [None] * count
        else:
            base = dim // count
            remainder = dim % count
            split_sizes = [base + (1 if i < remainder else 0) for i in range(count)]

    outputs: list[list[int | None]] = []
    for size in split_sizes:
        out_shape = list(shape)
        out_shape[axis] = size
        outputs.append(out_shape)
    return outputs


def _effective_kernel(k: Any, dilation: Any) -> Any:
    """Extent of a dilated kernel: ``(k - 1) * dilation + 1``."""
    return _dim_add(_dim_mul(_dim_sub(k, 1), dilation), 1)


def _window_output_dim(
    d: Any, k: Any, stride: Any, dilation: Any,
    pad_begin: Any, pad_end: Any, auto_pad: Any, ceil_mode: Any,
) -> Any:
    """Output size of one spatial axis of a sliding window (Conv, pooling).

    Computed in the dimension algebra, so a symbolic input size gives an
    expression where the algebra builds one (``floor(H/2)`` for a 2x2
    pooling with stride 2) and
    unknown otherwise.  A known result is clamped at 0; an expression is
    not, it assumes a valid model.  With *ceil_mode* a last window that
    starts inside the end padding is dropped; when the algebra cannot
    decide that, the size is unknown.
    """
    effective_k = _effective_kernel(k, dilation)
    if isinstance(auto_pad, str) and auto_pad in ("SAME_UPPER", "SAME_LOWER"):
        out = _dim_ceildiv(d, stride)
    elif isinstance(auto_pad, str) and auto_pad == "VALID":
        out = _dim_ceildiv(_dim_add(_dim_sub(d, effective_k), 1), stride)
    else:
        # NOTSET or explicit pads
        span = _dim_sub(_dim_add(_dim_add(d, pad_begin), pad_end), effective_k)
        if ceil_mode:
            out = _dim_add(_dim_ceildiv(span, stride), 1)
            # Drop the last window if it starts inside the end padding.
            last_start = _dim_mul(_dim_sub(out, 1), stride)
            starts_in_padding = _dim_decide(">=", last_start, _dim_add(d, pad_begin))
            if starts_in_padding is None:
                return None
            if starts_in_padding:
                out = _dim_sub(out, 1)
        else:
            out = _dim_add(_dim_floordiv(span, stride), 1)
    return max(out, 0) if _is_known_int(out) else out


def _builtin_pool_shape(args: list[Any]) -> list[int | None]:
    """``pool_shape(input, kernel, strides, pads, dilations, ceil_mode, auto_pad)``."""
    input_shape, kernel_shape, strides, pads, dilations, ceil_mode, auto_pad = args
    input_shape = _to_shape(input_shape)
    rank = len(input_shape)
    spatial_rank = rank - 2  # N, C, spatial...

    if not strides:
        strides = [1] * spatial_rank
    if not pads:
        pads = [0] * (2 * spatial_rank)
    if not dilations:
        dilations = [1] * spatial_rank

    # Batch and channels stay the same
    result = [input_shape[0], input_shape[1]]

    for i in range(spatial_rank):
        d = input_shape[i + 2]
        k = kernel_shape[i] if i < len(kernel_shape) else 1
        s = strides[i] if i < len(strides) else 1
        dil = dilations[i] if i < len(dilations) else 1
        pad_begin = pads[i] if i < len(pads) else 0
        pad_end = pads[i + spatial_rank] if (i + spatial_rank) < len(pads) else 0
        result.append(
            _window_output_dim(d, k, s, dil, pad_begin, pad_end, auto_pad, ceil_mode)
        )
    return result


def _builtin_global_pool_shape(args: list[Any]) -> list[int | None]:
    """``global_pool_shape(input)`` - [N, C, 1, 1, ...]."""
    (input_shape,) = args
    input_shape = _to_shape(input_shape)
    spatial_rank = len(input_shape) - 2
    return input_shape[:2] + [1] * spatial_rank


def _builtin_conv_shape(args: list[Any]) -> list[int | None]:
    """``conv_shape(X, W, kernel_shape, strides, pads, dilations, group, auto_pad)``."""
    x_shape, w_shape, kernel_shape, strides, pads, dilations, group, auto_pad = args
    x_shape = _to_shape(x_shape)
    w_shape = _to_shape(w_shape)
    spatial_rank = len(x_shape) - 2

    if not kernel_shape:
        kernel_shape = w_shape[2:]  # infer from weight
    if not strides:
        strides = [1] * spatial_rank
    if not pads:
        pads = [0] * (2 * spatial_rank)
    if not dilations:
        dilations = [1] * spatial_rank

    # Output: [N, C_out, spatial...]
    result = [x_shape[0], w_shape[0]]  # N, num_filters

    for i in range(spatial_rank):
        d = x_shape[i + 2]
        k = kernel_shape[i] if i < len(kernel_shape) else 1
        s = strides[i] if i < len(strides) else 1
        dil = dilations[i] if i < len(dilations) else 1
        pad_begin = pads[i] if i < len(pads) else 0
        pad_end = pads[i + spatial_rank] if (i + spatial_rank) < len(pads) else 0
        result.append(
            _window_output_dim(d, k, s, dil, pad_begin, pad_end, auto_pad, False)
        )
    return result


def _builtin_convtranspose_shape(args: list[Any]) -> list[int | None]:
    """``convtranspose_shape(...)``."""
    (x_shape, w_shape, kernel_shape, strides, pads, dilations,
     group, auto_pad, output_padding, output_shape_attr) = args
    x_shape = _to_shape(x_shape)
    w_shape = _to_shape(w_shape)
    spatial_rank = len(x_shape) - 2

    if not kernel_shape:
        kernel_shape = w_shape[2:]
    if not strides:
        strides = [1] * spatial_rank
    if not pads:
        pads = [0] * (2 * spatial_rank)
    if not dilations:
        dilations = [1] * spatial_rank
    if not output_padding:
        output_padding = [0] * spatial_rank

    result = [x_shape[0], _dim_mul(w_shape[1], group)]  # N, C_out

    if output_shape_attr:
        # output_shape attribute overrides calculation
        for i in range(spatial_rank):
            result.append(output_shape_attr[i])
        return result

    for i in range(spatial_rank):
        d = x_shape[i + 2]
        k = kernel_shape[i] if i < len(kernel_shape) else 1
        s = strides[i] if i < len(strides) else 1
        dil = dilations[i] if i < len(dilations) else 1
        pad_begin = pads[i] if i < len(pads) else 0
        pad_end = pads[i + spatial_rank] if (i + spatial_rank) < len(pads) else 0
        opad = output_padding[i] if i < len(output_padding) else 0

        effective_k = _effective_kernel(k, dil)

        if isinstance(auto_pad, str) and auto_pad in ("SAME_UPPER", "SAME_LOWER"):
            out = _dim_mul(d, s)
        elif isinstance(auto_pad, str) and auto_pad == "VALID":
            overhang = _dim_sub(effective_k, s)
            if _is_known_int(overhang):
                out = _dim_add(_dim_mul(d, s), max(overhang, 0))
            else:
                out = None
        else:
            out = _dim_add(_dim_mul(_dim_sub(d, 1), s), effective_k)
            out = _dim_add(_dim_sub(_dim_sub(out, pad_begin), pad_end), opad)
        result.append(max(out, 0) if _is_known_int(out) else out)
    return result


def _builtin_depthtospace_shape(args: list[Any]) -> list[int | None]:
    """``depthtospace_shape(shape, blocksize)``."""
    shape, bs = args
    shape = _to_shape(shape)
    # [N, C, H, W] -> [N, C/(bs*bs), H*bs, W*bs]
    if len(shape) < 4:
        return shape
    n, c = shape[0], shape[1]
    result = [n, _dim_floordiv(c, bs * bs)]
    for d in shape[2:]:
        result.append(_dim_mul(d, bs))
    return result


def _builtin_spacetodepth_shape(args: list[Any]) -> list[int | None]:
    """``spacetodepth_shape(shape, blocksize)``."""
    shape, bs = args
    shape = _to_shape(shape)
    if len(shape) < 4:
        return shape
    n, c = shape[0], shape[1]
    result = [n, _dim_mul(c, bs * bs)]
    for d in shape[2:]:
        result.append(_dim_floordiv(d, bs))
    return result


def _builtin_topk_shape(args: list[Any]) -> list[int | None]:
    """``topk_shape(shape, axis, k_value)``."""
    shape, axis, k_value = args
    shape = _to_shape(shape)
    rank = len(shape)
    if axis < 0:
        axis += rank
    result = list(shape)
    if isinstance(k_value, list):
        k_value = k_value[0] if k_value else None
    result[axis] = k_value
    return result


def _builtin_onehot_shape(args: list[Any]) -> list[int | None]:
    """``onehot_shape(indices_shape, depth, axis)``."""
    indices_shape, depth, axis = args
    indices_shape = _to_shape(indices_shape)
    if isinstance(depth, list):
        depth = depth[0] if depth else None
    if isinstance(depth, float) and depth.is_integer():
        depth = int(depth)
    result = list(indices_shape)
    if axis < 0:
        axis += len(result) + 1
    result.insert(axis, depth)
    return result


def _builtin_gathernd_shape(args: list[Any]) -> list[int | None]:
    """``gathernd_shape(data_shape, indices_shape, batch_dims)``."""
    data_shape, indices_shape, batch_dims = args
    data_shape = _to_shape(data_shape)
    indices_shape = _to_shape(indices_shape)
    # Last dim of indices
    last_idx_dim = indices_shape[-1] if indices_shape else 0
    if last_idx_dim is None:
        return [None]
    # batch dims
    batch_shape = indices_shape[:batch_dims] if batch_dims else []
    # Result shape: batch_dims + indices[batch_dims:-1] + data[batch_dims + last_idx_dim:]
    result = list(batch_shape) + indices_shape[batch_dims:-1] + data_shape[batch_dims + last_idx_dim:]
    return result


def _builtin_nll_loss_shape(args: list[Any]) -> list[int | None]:
    """``nll_loss_shape(input_shape, target_shape, reduction)``."""
    input_shape, target_shape, reduction = args
    input_shape = _to_shape(input_shape)
    if reduction in ("mean", "sum"):
        return []  # scalar
    # "none": output shape = target_shape
    return _to_shape(target_shape)


def _builtin_resize_shape(args: list[Any]) -> list[int | None]:
    """``resize_shape(input_shape, scales, sizes[, policy, axes])``.

    *sizes* is the full output shape (already overlaid onto the input shape
    at *axes*).  With ``policy`` ``"not_larger"`` / ``"not_smaller"`` the
    sizes of the resized *axes* (all axes when empty) only bound the output:
    one common scale, the minimum / maximum of ``size / input`` over those
    axes, is applied and rounded half up.
    """
    input_shape, scales, sizes = args[:3]
    policy = args[3] if len(args) > 3 else "stretch"
    axes = list(args[4]) if len(args) > 4 else []
    if isinstance(policy, bytes):
        policy = policy.decode("utf-8")
    input_shape = _to_shape(input_shape)

    if isinstance(sizes, list) and sizes:
        sizes = list(sizes)
        if policy == "stretch":
            return sizes
        if policy not in ("not_larger", "not_smaller"):
            raise ValueError(f"unknown keep_aspect_ratio_policy {policy!r}")
        rank = len(input_shape)
        resized = sorted({int(a) + rank if int(a) < 0 else int(a) for a in axes}) or list(range(rank))
        known = all(
            _is_known_int(input_shape[i]) and input_shape[i] > 0 and _is_known_int(sizes[i])
            for i in resized
        )
        if not known:
            return [_UNKNOWN if i in resized else d for i, d in enumerate(sizes)]
        ratios = [sizes[i] / input_shape[i] for i in resized]
        scale = min(ratios) if policy == "not_larger" else max(ratios)
        return [
            int(scale * input_shape[i] + 0.5) if i in resized else d
            for i, d in enumerate(sizes)
        ]

    if isinstance(scales, list) and scales:
        result = []
        for i, d in enumerate(input_shape):
            s = scales[i] if i < len(scales) else None
            if _is_known_int(d) and s is not None:
                result.append(int(math.floor(d * s)))
            elif _is_known_number(s) and s >= 0 and float(s).is_integer():
                # A whole scale multiplies a symbolic size exactly.
                result.append(_dim_mul(d, int(s)))
            else:
                result.append(None)
        return result

    return input_shape


def _builtin_maxunpool_shape(args: list[Any]) -> list[int | None]:
    """``maxunpool_shape(x_shape, kernel_shape, strides, pads)``.

    Default MaxUnpool output shape (no ``output_shape`` input): every spatial
    dimension is ``(in - 1) * stride + kernel - pad_begin - pad_end``.
    """
    x_shape, kernel_shape, strides, pads = args
    x_shape = _to_shape(x_shape)
    spatial = len(x_shape) - 2
    kernel_shape = list(kernel_shape)
    if spatial < 1 or len(kernel_shape) != spatial:
        raise ValueError("maxunpool kernel_shape must match the spatial rank")
    strides = list(strides) or [1] * spatial
    pads = list(pads) or [0] * (2 * spatial)
    result = list(x_shape[:2])
    for i in range(spatial):
        span = _dim_add(_dim_mul(_dim_sub(x_shape[i + 2], 1), strides[i]), kernel_shape[i])
        result.append(_dim_sub(_dim_sub(span, pads[i]), pads[i + spatial]))
    return result


def _builtin_roialign_shape(args: list[Any]) -> list[int | None]:
    """``roialign_shape(X_shape, rois_shape, output_height, output_width)``."""
    x_shape, rois_shape, out_h, out_w = args
    x_shape = _to_shape(x_shape)
    rois_shape = _to_shape(rois_shape)
    num_rois = rois_shape[0] if rois_shape else None
    channels = x_shape[1] if len(x_shape) > 1 else None
    return [num_rois, channels, out_h, out_w]


def _builtin_gridsample_shape(args: list[Any]) -> list[int | None]:
    """``gridsample_shape(X_shape, grid_shape)``."""
    x_shape, grid_shape = args
    x_shape = _to_shape(x_shape)
    grid_shape = _to_shape(grid_shape)
    # X: [N, C, ...], grid: [N, D1, D2, ..., ndim]
    result = [x_shape[0], x_shape[1]]  # N, C
    for d in grid_shape[1:-1]:
        result.append(d)
    return result


def _builtin_einsum_shape(args: list[Any]) -> list[int | None]:
    """``einsum_shape(Xs, equation)`` - output shape of an einsum equation.

    Supports explicit (``->``) and implicit output, and ``...`` ellipsis
    dimensions, which broadcast across the inputs.  In implicit mode the
    output is the ellipsis dimensions followed by the labels that occur
    exactly once, in alphabetical order.
    """
    xs, equation = args
    if isinstance(equation, bytes):
        equation = equation.decode("utf-8")
    equation = equation.replace(" ", "")
    explicit = "->" in equation
    lhs, rhs = equation.split("->", 1) if explicit else (equation, "")
    terms = lhs.split(",")
    if len(terms) != len(xs):
        raise ValueError("einsum equation and input count differ")

    def labels(term: str) -> tuple[str, str]:
        if term.count("...") > 1:
            raise ValueError("einsum term has more than one ellipsis")
        head, _, tail = term.partition("...")
        return head, tail

    dim_map: dict[str, DimValue] = {}
    counts: dict[str, int] = {}
    ellipsis: list[DimValue] | None = None
    for term, x in zip(terms, xs):
        shape = _to_shape(x)
        head, tail = labels(term)
        has_ellipsis = "..." in term
        n_ell = len(shape) - len(head) - len(tail)
        if n_ell < 0 or (n_ell > 0 and not has_ellipsis):
            raise ValueError("einsum term does not match input rank")
        ell_dims = shape[len(head):len(head) + n_ell]
        if has_ellipsis:
            ellipsis = ell_dims if ellipsis is None else _broadcast_two(ellipsis, ell_dims)
        for label, d in zip(head + tail, shape[:len(head)] + shape[len(head) + n_ell:]):
            counts[label] = counts.get(label, 0) + 1
            if label not in dim_map:
                dim_map[label] = d
                continue
            prev = dim_map[label]
            if _is_known_int(prev) and _is_known_int(d):
                if prev != d and 1 not in (prev, d):
                    raise ValueError(f"einsum label {label!r} has sizes {prev} and {d}")
                dim_map[label] = max(prev, d) if 1 in (prev, d) else prev
            elif prev == 1 or (not _is_known_int(prev) and _is_known_int(d) and d != 1):
                # A size-1 label broadcasts; a known size beats an unknown one.
                dim_map[label] = d

    if explicit:
        head, tail = labels(rhs)
        out_labels = head + tail
        if "..." not in rhs and ellipsis:
            raise ValueError("einsum output drops ellipsis dimensions")
    else:
        head, tail = "", "".join(sorted(c for c, n in counts.items() if n == 1))
        out_labels = tail
    for label in out_labels:
        if label not in dim_map:
            raise ValueError(f"einsum output label {label!r} not in inputs")
    ell_out = list(ellipsis or []) if (not explicit or "..." in rhs) else []
    return [dim_map[c] for c in head] + ell_out + [dim_map[c] for c in tail]


def _builtin_affinegrid_shape(args: list[Any]) -> list[int | None]:
    """``affinegrid_shape(theta_shape, size)``."""
    theta_shape, size = args
    theta_shape = _to_shape(theta_shape)
    size = list(size)
    # theta: [N, spatial_dims, spatial_dims+1], size: [N, C, D1, D2, ...]
    n = theta_shape[0] if theta_shape else size[0] if size else None
    spatial = size[2:]  # spatial dimensions
    # grid: [N, D1, ..., Dn, ndim]
    result = [n] + spatial + [len(spatial)]
    return result


def _builtin_dft_shape(args: list[Any]) -> list[int | None]:
    """``dft_shape(input_shape, axis, onesided, inverse, dft_length)``.

    A negative *dft_length* means the input is absent.  The last input
    dimension holds the real (1) or complex (2) components.  The output is
    complex (last dimension 2) except for the inverse one-sided transform
    (IRFFT), which returns a real signal (last dimension 1).
    """
    input_shape, axis, onesided, inverse, dft_length = args
    result = list(_to_shape(input_shape))
    rank = len(result)
    if rank < 2:
        raise ValueError("DFT input needs a signal and a component dimension")
    if not _is_known_int(axis):
        return [_UNKNOWN] * (rank - 1) + [_UNKNOWN if inverse and onesided else 2]
    axis = int(axis)
    if axis < 0:
        axis += rank
    if not 0 <= axis < rank - 1:
        raise ValueError(f"DFT axis {axis} out of range for rank {rank}")
    signal = result[axis]
    irfft = bool(onesided) and bool(inverse)
    if _is_known_int(dft_length) and dft_length < 0:
        length = _dim_mul(_dim_sub(signal, 1), 2) if irfft else signal
    else:
        length = dft_length
    if onesided and not inverse:
        length = _dim_add(_dim_floordiv(length, 2), 1)
    result[axis] = length
    result[-1] = 1 if irfft else 2
    return result


def _builtin_col2im_shape(args: list[Any]) -> list[int | None]:
    """``col2im_shape(data_shape, image_shape, block_shape)``."""
    data_shape, image_shape, block_shape = args
    data_shape = _to_shape(data_shape)
    image_shape = list(image_shape)
    # data: [N, C*product(block_shape), L], output: [N, C, image_shape...]
    n = data_shape[0] if data_shape else None
    block_prod: Any = 1
    for b in list(block_shape):
        block_prod = _dim_mul(block_prod, b)
    c_times_block = data_shape[1] if len(data_shape) > 1 else None
    c = _dim_floordiv(c_times_block, block_prod)
    return [n, c] + image_shape


def _builtin_range_output_shape(args: list[Any]) -> list[int | None]:
    """``range_output_shape(start, limit, delta)``."""
    start_vals, limit_vals, delta_vals = args
    # start/limit/delta are scalar tensor values (or unknown).
    if (
        isinstance(start_vals, list) and len(start_vals) == 1
        and isinstance(limit_vals, list) and len(limit_vals) == 1
        and isinstance(delta_vals, list) and len(delta_vals) == 1
    ):
        start = start_vals[0]
        limit = limit_vals[0]
        delta = delta_vals[0]
        if not all(_is_known_number(v) for v in (start, limit, delta)):
            # A dimension name stands for a non-negative size n, and
            # Range(0, n, 1) has exactly n elements.
            if _is_dim_name(limit) and start == 0 and delta == 1:
                return [limit]
            return [_UNKNOWN]
        if delta != 0:
            return [max(0, math.ceil((limit - start) / delta))]
    return [_UNKNOWN]


def _value_mod(a: Any, b: Any) -> Any:
    """ONNX ``Mod`` with ``fmod=0``: the result takes the sign of the divisor."""
    if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
        return a - b * math.floor(a / b)
    return a % b


def _value_div(a: Any, b: Any) -> Any:
    """ONNX ``Div``: integer division truncates toward zero."""
    if isinstance(a, int) and isinstance(b, int):
        if b == 0:
            raise ZeroDivisionError("integer division by zero")
        q = abs(a) // abs(b)
        return q if (a < 0) == (b < 0) else -q
    return a / b


def _value_fmod(a: Any, b: Any) -> Any:
    """ONNX ``Mod`` with ``fmod=1``: the result takes the sign of the dividend."""
    if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
        return math.fmod(a, b)
    q = abs(int(a)) // abs(int(b))
    return int(a) - (q if (a < 0) == (b < 0) else -q) * int(b)


# Element functions of ``elementwise_values``, keyed by operation name.
_VALUE_OPS: dict[str, Any] = {
    "neg": operator.neg,
    "abs": abs,
    "not": lambda a: not a,
    "and": lambda a, b: bool(a) and bool(b),
    "or": lambda a, b: bool(a) or bool(b),
    "xor": lambda a, b: bool(a) != bool(b),
    "equal": lambda a, b: a == b,
    "less": lambda a, b: a < b,
    "less_or_equal": lambda a, b: a <= b,
    "greater": lambda a, b: a > b,
    "greater_or_equal": lambda a, b: a >= b,
    "mod": _value_mod,
    "fmod": _value_fmod,
    "where": lambda c, x, y: x if c else y,
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": lambda a, b: _value_div(a, b),
    "max": max,
    "min": min,
}


class _UnknownElement(ArithmeticError):
    """An element of an element-wise value operation is not decidable."""


def _equal_with_dim_names(a: Any, b: Any) -> bool:
    """``equal`` where an element may be a dimension name.

    A dimension name stands for a non-negative size: it equals itself and
    differs from every negative number; anything else is not decidable.
    """
    if _is_dim_name(a) or _is_dim_name(b):
        if a == b:
            return True
        other = b if _is_dim_name(a) else a
        if _is_known_number(other) and other < 0:
            return False
        raise _UnknownElement(f"cannot compare {a!r} with {b!r}")
    return a == b


# Value operations that accept dimension names (``str``) as elements, e.g.
# the contents of a ``Shape`` output: ``where`` only moves elements.
def _where_with_dim_names(c: Any, x: Any, y: Any) -> Any:
    """``where`` that moves dimension names; the condition must be known."""
    if _is_dim_name(c):
        raise _UnknownElement(f"condition {c!r} is not a boolean")
    return x if c else y


_DIM_NAME_VALUE_OPS: dict[str, Any] = {
    "equal": _equal_with_dim_names,
    "where": _where_with_dim_names,
    "add": lambda a, b: _dim_add(a, b),
    "sub": lambda a, b: _dim_sub(a, b),
    "mul": lambda a, b: _dim_mul(a, b),
}

# Value operations on dimensions: their elements may also be unknown
# (``None``), and the dimension arithmetic of section 8 applies.
_DIM_ARITHMETIC_VALUE_OPS = frozenset({"add", "sub", "mul"})


def _builtin_elementwise_values(args: list[Any]) -> list[Any] | None:
    """``elementwise_values(op, values, shapes)`` - element-wise tensor values.

    Applies operation *op* (a name from ``_VALUE_OPS``) to the flattened
    contents *values* of the operands, broadcast multidirectionally by their
    static *shapes*, and returns the flattened result in row-major order.

    Elements may be dimension names (from ``Shape``) for ``equal`` and
    ``where`` only (``_DIM_NAME_VALUE_OPS``).

    The result is unknown (``None``) - never an error - when an operand value
    is unknown, an element is not a concrete number (or an undecidable
    dimension name), a shape is not fully
    known, a value does not match its shape, the result would be larger than
    the propagation limit, or the operation fails on the elements (e.g. a
    division by zero).
    """
    op, values, shapes = args
    fn = _VALUE_OPS.get(op)
    if fn is None:
        raise ValueError(f"unknown elementwise value operation {op!r}")
    values, shapes = list(values), list(shapes)
    if len(values) != len(shapes):
        raise ValueError("elementwise_values needs one shape per value")
    try:
        if any(v is _UNKNOWN for v in values):
            return _UNKNOWN
        shapes = [_to_shape(s) for s in shapes]
        if not all(_is_known_int(d) for s in shapes for d in s):
            return _UNKNOWN
        # Plain Python scalars: numpy integers would wrap or warn instead of
        # raising (e.g. on a modulo by zero).
        flats = [[_python_scalar(e) for e in v] for v in values]
        dim_arithmetic = op in _DIM_ARITHMETIC_VALUE_OPS
        has_dims = any(
            _is_dim_name(e) or (dim_arithmetic and e is _UNKNOWN)
            for flat in flats
            for e in flat
        )
        if has_dims:
            fn = _DIM_NAME_VALUE_OPS.get(op)
            if fn is None:
                return _UNKNOWN
            if dim_arithmetic:
                # Dimensions are integers: no float elements.
                if not all(
                    e is _UNKNOWN or _is_dim_name(e) or isinstance(e, int)
                    for flat in flats
                    for e in flat
                ):
                    return _UNKNOWN
        if not all(
            _is_known_number(e)
            or _is_dim_name(e)
            or (has_dims and dim_arithmetic and e is _UNKNOWN)
            for flat in flats
            for e in flat
        ):
            return _UNKNOWN
        if any(len(flat) != math.prod(s) for flat, s in zip(flats, shapes)):
            return _UNKNOWN
        out_shape: list[DimValue] = []
        for s in shapes:
            out_shape = _broadcast_two(out_shape, s)
        if math.prod(out_shape) > _MAX_VALUE_ELEMENTS:
            return _UNKNOWN
        # Index of the source element of every output element, per operand.
        sources = [
            np.broadcast_to(np.arange(len(flat)).reshape(s), out_shape).reshape(-1).tolist()
            for flat, s in zip(flats, shapes)
        ]
        return [
            fn(*(flat[src[k]] for flat, src in zip(flats, sources)))
            for k in range(math.prod(out_shape))
        ]
    except (ArithmeticError, TypeError, ValueError):
        return _UNKNOWN


def _builtin_range_values(args: list[Any]) -> list[Any] | None:
    """``range_values(start, limit, delta)`` - contents of an ONNX ``Range``.

    Each argument is a flattened scalar value (or unknown).  The result is
    unknown when an argument is unknown or not a number, *delta* is 0, or
    the range is larger than the propagation limit.
    """
    scalars = []
    for value in args:
        if value is _UNKNOWN or len(value) != 1 or not _is_known_number(value[0]):
            return _UNKNOWN
        scalars.append(_python_scalar(value[0]))
    start, limit, delta = scalars
    if delta == 0:
        return _UNKNOWN
    count = max(0, math.ceil((limit - start) / delta))
    if count > _MAX_VALUE_ELEMENTS:
        return _UNKNOWN
    return [start + i * delta for i in range(count)]


def _known_layout(shape: Any) -> list[int] | None:
    """A fully known static shape as plain ints, else ``None``."""
    if shape is _UNKNOWN:
        return None
    dims = _to_shape(shape)
    if not all(_is_known_int(d) for d in dims):
        return None
    return [int(d) for d in dims]


def _value_matches(value: Any, shape: list[int]) -> bool:
    return value is not _UNKNOWN and len(value) == math.prod(shape)


def _value_element_index(value: Any) -> int | None:
    """An index element as a plain int, else ``None``."""
    value = _python_scalar(value)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


# Integer element types: (minimum, maximum) of the value range.
_INTEGER_TYPE_RANGES: dict[int, tuple[int, int]] = {
    TensorProto.UINT8: (0, 2**8 - 1),
    TensorProto.INT8: (-(2**7), 2**7 - 1),
    TensorProto.UINT16: (0, 2**16 - 1),
    TensorProto.INT16: (-(2**15), 2**15 - 1),
    TensorProto.INT32: (-(2**31), 2**31 - 1),
    TensorProto.INT64: (-(2**63), 2**63 - 1),
    TensorProto.UINT32: (0, 2**32 - 1),
    TensorProto.UINT64: (0, 2**64 - 1),
}


def _builtin_cast_values(args: list[Any]) -> list[Any] | None:
    """``cast_values(value, to)`` - contents converted to element type *to*.

    To an integer type numbers are truncated toward zero; dimension names
    and unknown elements stay as they are (a dimension is an integer).  To
    ``float`` or ``double`` numbers become floats and dimension names stay.
    To ``bool`` numbers become booleans.  The result is unknown for any
    other type, an element that does not fit the integer type, a non-finite
    float cast to an integer, or an element that is neither a number, a
    dimension name nor unknown.
    """
    value, to = args
    if value is _UNKNOWN:
        return _UNKNOWN
    to = _python_scalar(to)
    result: list[Any] = []
    for element in value:
        element = _python_scalar(element)
        if element is _UNKNOWN or _is_dim_name(element):
            if to in _INTEGER_TYPE_RANGES or to in (TensorProto.FLOAT, TensorProto.DOUBLE):
                result.append(element)
                continue
            if to == TensorProto.BOOL:
                result.append(_UNKNOWN)
                continue
            return _UNKNOWN
        if not _is_known_number(element):
            return _UNKNOWN
        if to in _INTEGER_TYPE_RANGES:
            if isinstance(element, float) and not math.isfinite(element):
                return _UNKNOWN
            converted = int(element)
            low, high = _INTEGER_TYPE_RANGES[to]
            if not low <= converted <= high:
                return _UNKNOWN
            result.append(converted)
        elif to in (TensorProto.FLOAT, TensorProto.DOUBLE):
            result.append(float(element))
        elif to == TensorProto.BOOL:
            result.append(bool(element))
        else:
            return _UNKNOWN
    return result


def _builtin_fill_values(args: list[Any]) -> list[Any] | None:
    """``fill_values(shape, element)`` - a tensor of *shape* filled with *element*.

    Unknown when *shape* is not fully known, has a negative dimension, or
    the result has more than 64 elements.
    """
    shape, element = args
    dims = _known_layout(shape)
    if dims is None or any(d < 0 for d in dims):
        return _UNKNOWN
    count = math.prod(dims)
    if count > _MAX_VALUE_ELEMENTS:
        return _UNKNOWN
    return [_python_scalar(element)] * count


def _builtin_gather_values(args: list[Any]) -> list[Any] | None:
    """``gather_values(value, shape, indices, axis)`` - contents of a ``Gather``.

    *value* holds the contents of a tensor of static *shape*; *indices* the
    flattened indices along *axis* (negative ones count from the end).
    Unknown when an operand or the shape is unknown, an index is not a known
    integer or out of range, *axis* is out of range, or the result has more
    than 64 elements.
    """
    value, shape, indices, axis = args
    dims = _known_layout(shape)
    if dims is None or not _value_matches(value, dims) or indices is _UNKNOWN:
        return _UNKNOWN
    axis = _value_element_index(axis)
    if axis is None or not -len(dims) <= axis < len(dims):
        return _UNKNOWN
    axis %= len(dims)
    size = dims[axis]
    positions: list[int] = []
    for raw in indices:
        index = _value_element_index(raw)
        if index is None or not -size <= index < size:
            return _UNKNOWN
        positions.append(index % size)
    outer = math.prod(dims[:axis])
    inner = math.prod(dims[axis + 1 :])
    if outer * len(positions) * inner > _MAX_VALUE_ELEMENTS:
        return _UNKNOWN
    result: list[Any] = []
    for o in range(outer):
        for index in positions:
            start = (o * size + index) * inner
            result.extend(value[start : start + inner])
    return result


def _builtin_slice_values(args: list[Any]) -> list[Any] | None:
    """``slice_values(value, shape, starts, ends, axes, steps)`` - contents of a ``Slice``.

    The parameters are those of ONNX ``Slice`` with *axes* and *steps*
    given explicitly; out-of-range starts and ends are clamped.  Unknown
    when an operand or the shape is unknown, a parameter is not a known
    integer, the parameter lengths differ, an axis is out of range or
    repeated, or a step is 0.
    """
    value, shape, starts, ends, axes, steps = args
    dims = _known_layout(shape)
    if dims is None or not _value_matches(value, dims):
        return _UNKNOWN
    params = []
    for param in (starts, ends, axes, steps):
        if param is _UNKNOWN:
            return _UNKNOWN
        ints = [_value_element_index(e) for e in param]
        if any(e is None for e in ints):
            return _UNKNOWN
        params.append(ints)
    starts, ends, axes, steps = params
    if not len(starts) == len(ends) == len(axes) == len(steps):
        return _UNKNOWN
    picks = [list(range(d)) for d in dims]
    seen: set[int] = set()
    for start, end, axis, step in zip(starts, ends, axes, steps):
        if not -len(dims) <= axis < len(dims) or step == 0:
            return _UNKNOWN
        axis %= len(dims)
        if axis in seen:
            return _UNKNOWN
        seen.add(axis)
        size = dims[axis]
        if start < 0:
            start += size
        if end < 0:
            end += size
        if step > 0:
            start = min(max(start, 0), size)
            end = min(max(end, 0), size)
        else:
            start = min(max(start, 0), size - 1)
            end = min(max(end, -1), size - 1)
        picks[axis] = list(range(start, end, step))
    if math.prod(len(p) for p in picks) > _MAX_VALUE_ELEMENTS:
        return _UNKNOWN
    strides = [math.prod(dims[k + 1 :]) for k in range(len(dims))]
    result: list[Any] = []
    for position in itertools.product(*picks):
        result.append(value[sum(i * st for i, st in zip(position, strides))])
    return result


def _builtin_concat_values(args: list[Any]) -> list[Any] | None:
    """``concat_values(values, shapes, axis)`` - contents of a ``Concat``.

    *values* holds the contents of the operands, *shapes* their static
    shapes.  Unknown when an operand or a shape is unknown, the shapes
    differ in rank or in a dimension other than *axis*, *axis* is out of
    range, or the result has more than 64 elements.
    """
    values, shapes, axis = args
    if values is _UNKNOWN or shapes is _UNKNOWN or len(values) != len(shapes) or not values:
        return _UNKNOWN
    layouts = [_known_layout(s) for s in shapes]
    if any(d is None for d in layouts):
        return _UNKNOWN
    rank = len(layouts[0])
    if any(len(d) != rank for d in layouts):
        return _UNKNOWN
    if not all(_value_matches(v, d) for v, d in zip(values, layouts)):
        return _UNKNOWN
    axis = _value_element_index(axis)
    if axis is None or not -rank <= axis < rank:
        return _UNKNOWN
    axis %= rank
    if any(d[:axis] + d[axis + 1 :] != layouts[0][:axis] + layouts[0][axis + 1 :] for d in layouts):
        return _UNKNOWN
    if sum(len(v) for v in values) > _MAX_VALUE_ELEMENTS:
        return _UNKNOWN
    outer = math.prod(layouts[0][:axis])
    chunks = [math.prod(d[axis:]) for d in layouts]
    result: list[Any] = []
    for o in range(outer):
        for v, chunk in zip(values, chunks):
            result.extend(v[o * chunk : (o + 1) * chunk])
    return result


def _builtin_sequence_type(args: list[Any]) -> TypeProto:
    """``sequence_type(shape, elem_type)`` - construct a sequence-of-tensor type."""
    shape, elem_type = args
    return _make_sequence_type_proto(_to_shape(shape), int(elem_type))


def _builtin_tensor_type(args: list[Any]) -> TypeProto:
    """``tensor_type(elem_type)`` - a tensor type without a shape."""
    (elem_type,) = args
    tp = TypeProto()
    tp.tensor_type.elem_type = int(elem_type)
    return tp


# Nested sequence, optional and map types a built-in gives at most: protobuf
# reads at most 100 nested messages, two for each level of a type plus those of
# the model around it.
_MAX_TYPE_NESTING = 16


def _check_type_nesting(inner: TypeProto) -> None:
    """``ValueError`` when a type around *inner* would nest more than 16 types."""
    depth = 1
    while (kind := inner.WhichOneof("value")) in ("sequence_type", "optional_type", "map_type"):
        inner = inner.map_type.value_type if kind == "map_type" else getattr(inner, kind).elem_type
        depth += 1
    if depth > _MAX_TYPE_NESTING:
        raise ValueError("the type nests too deeply")


def _wrap_sequence(elem: TypeProto) -> TypeProto:
    """The type of a sequence of *elem* values.

    ``ValueError`` when it nests more than 16 sequence, optional and map types.
    """
    _check_type_nesting(elem)
    tp = TypeProto()
    tp.sequence_type.elem_type.CopyFrom(elem)
    return tp


def _builtin_wrap_sequence_type(args: list[Any]) -> TypeProto | None:
    """``wrap_sequence_type(t)`` - the type of a sequence of *t* values.

    Unknown (``None``) when *t* is unknown; ``ValueError`` when the result
    nests more than 16 sequence, optional and map types.
    """
    (elem,) = args
    return _wrap_sequence(elem) if isinstance(elem, TypeProto) else None


def _sequence_elem_type(seq: TypeProto) -> TypeProto:
    """The type every element of sequence type *seq* has.

    A generated name (``unk__N``) in the element type stands for a dimension
    in which the elements may differ, so it becomes unknown: as a name it
    would make two elements equal.
    """
    elem = seq.sequence_type.elem_type
    keep = {n for n in _dim_names(elem) if _UNKNOWN_PLACEHOLDER.fullmatch(n) is None}
    return _forget_dim_names(elem, keep)


def _builtin_wrap_optional_type(args: list[Any]) -> TypeProto | None:
    """``wrap_optional_type(t)`` - the type of an optional of a *t* value.

    Unknown (``None``) when *t* is unknown; nesting is limited as in
    ``wrap_sequence_type``.
    """
    (elem,) = args
    if not isinstance(elem, TypeProto):
        return None
    _check_type_nesting(elem)
    tp = TypeProto()
    tp.optional_type.elem_type.CopyFrom(elem)
    return tp


def _builtin_map_type(args: list[Any]) -> TypeProto:
    """``map_type(key_type, value_type)`` - a map from keys to scalar tensors.

    Both arguments are element types.
    """
    key_type, value_type = args
    tp = TypeProto()
    tp.map_type.key_type = int(key_type)
    tp.map_type.value_type.tensor_type.elem_type = int(value_type)
    tp.map_type.value_type.tensor_type.shape.SetInParent()
    return tp


def _builtin_unwrap_sequence_type(args: list[Any]) -> TypeProto | None:
    """``unwrap_sequence_type(t)`` - the element type of sequence type *t*.

    Unknown (``None``) when *t* is unknown or not a sequence type.
    """
    (seq,) = args
    if not isinstance(seq, TypeProto) or not seq.HasField("sequence_type"):
        return None
    return _sequence_elem_type(seq)


def _builtin_union_type(args: list[Any]) -> TypeProto | None:
    """``union_type(a, b)`` - a type holding values of type *a* and of type *b*.

    Dimensions both types agree on are kept, any other dimension (or the
    rank) becomes unknown. Unknown (``None``) when either type is unknown.

    ``union_type(types)`` is the union of a list of types, such as the
    ``full_type`` of a variadic input. An unknown type in it only makes the
    shape unknown, since the others still tell the element type.
    """
    if len(args) == 1:
        types = [TypeProto() if tp is None else tp for tp in args[0]]
        if not types:
            return None
        result = types[0]
        for tp in types[1:]:
            result = _union_type_protos(result, tp)
        return result
    left, right = args
    if not isinstance(left, TypeProto) or not isinstance(right, TypeProto):
        return None
    return _union_type_protos(left, right)


def _builtin_maximum(args: list[Any]) -> DimValue:
    """``maximum(values)`` - the largest element of a non-empty list of dimensions.

    The elements are compared with the dimension algebra in effect, so a
    name or expression is the maximum when the algebra decides that it is
    not smaller than every other element (``maximum([P, P + S])`` is
    ``P + S`` in the sympy engine).  Unknown (``None``) when an element is
    unknown or neither of two elements is decided to be the larger.
    """
    (values,) = args
    return _extreme(">=", list(values))


def _builtin_minimum(args: list[Any]) -> DimValue:
    """``minimum(values)`` - the smallest element, the counterpart of ``maximum``."""
    (values,) = args
    return _extreme("<=", list(values))


def _extreme(op: str, values: list[Any]) -> DimValue:
    """The element of *values* for which *op* (``>=`` or ``<=``) holds
    against every other one; ``None`` when that is not decided."""
    if not values:
        raise ValueError("maximum or minimum of an empty list")
    result = values[0]
    for value in values[1:]:
        if _dim_decide(op, value, result):
            result = value
        elif not _dim_decide(op, result, value):
            return None
    return int(result) if _is_known_int(result) else result


_BUILTINS: dict[str, Any] = {
    "shape": _builtin_shape,
    "dim": _builtin_dim,
    "rank": _builtin_rank,
    "prefix": _builtin_prefix,
    "suffix": _builtin_suffix,
    "broadcast": _builtin_broadcast,
    "broadcast_all": _builtin_broadcast_all,
    "concat": _builtin_concat,
    "concat_shape": _builtin_concat_shape,
    "permute": _builtin_permute,
    "normalize_axis": _builtin_normalize_axis,
    "reverse_perm": _builtin_reverse_perm,
    "ones": _builtin_ones,
    "iota": _builtin_iota,
    "repeat": _builtin_repeat,
    "length": _builtin_length,
    "overlay": _builtin_overlay,
    "floordiv": _builtin_floordiv,
    "shape_value": lambda args: list(args[0]),  # identity; value already resolved
    "elementwise_values": _builtin_elementwise_values,
    "range_values": _builtin_range_values,
    "cast_values": _builtin_cast_values,
    "fill_values": _builtin_fill_values,
    "gather_values": _builtin_gather_values,
    "slice_values": _builtin_slice_values,
    "concat_values": _builtin_concat_values,
    "resolve_reshape": _builtin_resolve_reshape,
    "squeeze_shape": _builtin_squeeze_shape,
    "unsqueeze_shape": _builtin_unsqueeze_shape,
    "prod": _builtin_prod,
    "sum": _builtin_sum,
    "subshape": _builtin_subshape,
    "unknown_nonnegative": _builtin_unknown_nonnegative,
    "dim_known": lambda args: _is_known_int(args[0]),
    # --- new built-ins ---
    "reduce_shape": _builtin_reduce_shape,
    "tile_shape": _builtin_tile_shape,
    "slice_shape": _builtin_slice_shape,
    "pad_shape": _builtin_pad_shape,
    "split_shape": _builtin_split_shape,
    "split_shapes": _builtin_split_shapes,
    "pool_shape": _builtin_pool_shape,
    "global_pool_shape": _builtin_global_pool_shape,
    "conv_shape": _builtin_conv_shape,
    "convtranspose_shape": _builtin_convtranspose_shape,
    "depthtospace_shape": _builtin_depthtospace_shape,
    "spacetodepth_shape": _builtin_spacetodepth_shape,
    "topk_shape": _builtin_topk_shape,
    "onehot_shape": _builtin_onehot_shape,
    "gathernd_shape": _builtin_gathernd_shape,
    "nll_loss_shape": _builtin_nll_loss_shape,
    "resize_shape": _builtin_resize_shape,
    "maxunpool_shape": _builtin_maxunpool_shape,
    "roialign_shape": _builtin_roialign_shape,
    "gridsample_shape": _builtin_gridsample_shape,
    "einsum_shape": _builtin_einsum_shape,
    "affinegrid_shape": _builtin_affinegrid_shape,
    "dft_shape": _builtin_dft_shape,
    "col2im_shape": _builtin_col2im_shape,
    "range_output_shape": _builtin_range_output_shape,
    "sequence_type": _builtin_sequence_type,
    "tensor_type": _builtin_tensor_type,
    "wrap_sequence_type": _builtin_wrap_sequence_type,
    "wrap_optional_type": _builtin_wrap_optional_type,
    "map_type": _builtin_map_type,
    "unwrap_sequence_type": _builtin_unwrap_sequence_type,
    "union_type": _builtin_union_type,
    "maximum": _builtin_maximum,
    "minimum": _builtin_minimum,
}


# ---------------------------------------------------------------------------
# Type name constants  (bare identifiers such as ``int64`` or ``bool``)
# ---------------------------------------------------------------------------

_TYPE_NAME_CONSTANTS: dict[str, int] = {
    "undefined": TensorProto.UNDEFINED,
    "float": TensorProto.FLOAT,
    "float16": TensorProto.FLOAT16,
    "double": TensorProto.DOUBLE,
    "int64": TensorProto.INT64,
    "int32": TensorProto.INT32,
    "int16": TensorProto.INT16,
    "int8": TensorProto.INT8,
    "uint8": TensorProto.UINT8,
    "uint16": TensorProto.UINT16,
    "uint32": TensorProto.UINT32,
    "uint64": TensorProto.UINT64,
    "bool": TensorProto.BOOL,
    "bfloat16": TensorProto.BFLOAT16,
    "complex64": TensorProto.COMPLEX64,
    "complex128": TensorProto.COMPLEX128,
    "string": TensorProto.STRING,
}


# ---------------------------------------------------------------------------
# AST expression evaluator
# ---------------------------------------------------------------------------


class UnknownDimNamer:
    """Generator for fresh symbolic dimension names (``unk__0``, ``unk__1``, ...).

    One instance must be shared across all nodes of a model so that two
    independent ``?`` dimensions never receive the same name (which would make
    downstream operators treat them as equal).  Names already used as
    ``dim_param`` in the model are reserved and skipped, mirroring ONNX's own
    shape inference.

    Names handed out while evaluating a node whose spec then fails can be
    returned with :meth:`checkpoint` / :meth:`rollback`, so that failed
    evaluations do not shift the numbering of later nodes.
    """

    def __init__(self, reserved: set[str] | None = None) -> None:
        self._reserved: set[str] = set(reserved or ())
        self._issued: list[str] = []
        self._next_index = 0
        self._pinned: tuple[int, int] = (0, 0)

    def __call__(self) -> str:
        while True:
            name = f"unk__{self._next_index}"
            self._next_index += 1
            if name not in self._reserved:
                self._reserved.add(name)
                self._issued.append(name)
                return name

    def checkpoint(self) -> tuple[int, int]:
        """Return an opaque marker of the current naming state."""
        return self._next_index, len(self._issued)

    def pin(self) -> None:
        """Keep every name issued so far, even across a later rollback.

        Used once inferred types holding the names have been written into a
        graph (a committed control-flow body).
        """
        self._pinned = (self._next_index, len(self._issued))

    def rollback(self, checkpoint: tuple[int, int]) -> None:
        """Release every name issued since *checkpoint* and not pinned."""
        next_index, issued_count = checkpoint
        if self._pinned[1] > issued_count:
            next_index, issued_count = self._pinned
        for name in self._issued[issued_count:]:
            self._reserved.discard(name)
        del self._issued[issued_count:]
        self._next_index = next_index


def _present_spec_inputs(spec: ShapeSpec, node: Any) -> set[str] | None:
    """Return the spec inputs that *node* actually provides.

    Spec inputs map positionally onto ``node.input``; an optional input is
    absent when the node has fewer inputs or an empty name at that position.
    Variadic families are not tracked (``None``).
    """
    if spec.inputs and spec.inputs[0].variadic:
        return None
    return {
        decl.name
        for i, decl in enumerate(spec.inputs)
        if i < len(node.input) and node.input[i]
    }


def _present_spec_outputs(spec: ShapeSpec, node: Any) -> set[str] | None:
    """Return the spec outputs that *node* actually produces.

    Spec outputs map positionally onto ``node.output``; an optional output is
    absent when the node has fewer outputs or an empty name at that position.
    Single-output specs may describe a variadic output list and are always
    considered present (``None``).
    """
    if len(spec.outputs) <= 1:
        return None
    return {
        name
        for j, name in enumerate(spec.outputs)
        if j < len(node.output) and node.output[j]
    }


def _collect_dim_params(graph: onnx.GraphProto) -> set[str]:
    """Return every dimension name used in *graph* and, recursively, its subgraphs.

    These are the ``dim_param`` strings and the names the dimension algebra in
    effect reads from them (e.g. ``N`` in the sympy expression ``N + 1``).
    Subgraphs (``If`` branches, ``Loop`` / ``Scan`` bodies, ...) matter because
    their output types are copied into the outer graph by helpers such as
    ``if_output_types``, and types in attributes because ``attribute`` reads
    them.
    """
    names: set[str] = set()
    algebra = current_algebra()

    def visit(tp: TypeProto) -> None:
        which = tp.WhichOneof("value")
        if which == "tensor_type" or which == "sparse_tensor_type":
            inner = getattr(tp, which)
            if inner.HasField("shape"):
                for d in inner.shape.dim:
                    if d.dim_param:
                        names.update(algebra.names_in(d.dim_param))
        elif which == "sequence_type":
            visit(tp.sequence_type.elem_type)
        elif which == "optional_type":
            visit(tp.optional_type.elem_type)
        elif which == "map_type":
            visit(tp.map_type.value_type)

    pending = [graph]
    while pending:
        current = pending.pop()
        for vi in (*current.input, *current.output, *current.value_info):
            visit(vi.type)
        for node in current.node:
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    pending.append(attr.g)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    pending.extend(attr.graphs)
                elif attr.type == onnx.AttributeProto.TYPE_PROTO:
                    visit(attr.tp)
                elif attr.type == onnx.AttributeProto.TYPE_PROTOS:
                    for tp in attr.type_protos:
                        visit(tp)
    return names


# ``infer_subgraph(graph, input_types, commit)`` infers a control-flow body
# whose graph inputs have the given types (``None``: as declared) in the scope
# of the node, and returns the types of its graph outputs. With ``commit`` the
# results are written into *graph*; otherwise a copy is inferred and the
# fresh ``unk__N`` names it used are released again.
SubgraphInferrer = Callable[[onnx.GraphProto, list, bool], list]


class _EvalEnv:
    """Evaluation environment for OTSL expressions."""

    def __init__(
        self,
        shapes: dict[str, list[int | None]],
        attributes: dict[str, Any],
        tensor_values: dict[str, list[int]] | None = None,
        elem_types: dict[str, Any] | None = None,
        attribute_protos: dict[str, Any] | None = None,
        full_types: dict[str, Any] | None = None,
        node_input_types: list[Any] | None = None,
        node_output_types: list[Any] | None = None,
        unknown_namer: UnknownDimNamer | None = None,
        present_inputs: set[str] | None = None,
        infer_subgraph: SubgraphInferrer | None = None,
    ) -> None:
        self.shapes = dict(shapes)
        # Model-level inference of a control-flow body (``None`` when a spec
        # runs on its own: the declared body types are used instead).
        self.infer_subgraph = infer_subgraph
        # Without explicit information an input counts as present when
        # anything about it is known.
        self.present_inputs: set[str] = (
            set(present_inputs)
            if present_inputs is not None
            else set(shapes) | set(tensor_values or {}) | set(full_types or {})
        )
        self.attributes = dict(attributes)
        self.tensor_values = dict(tensor_values or {})
        self.elem_types: dict[str, Any] = dict(elem_types or {})
        self.attribute_protos: dict[str, Any] = dict(attribute_protos or {})
        self.full_types: dict[str, Any] = dict(full_types or {})
        self.node_input_types: list[Any] = list(node_input_types or [])
        self.node_output_types: list[Any] = list(node_output_types or [])
        self.variables: dict[str, Any] = {}
        # Type name constants (resolve bare identifiers like ``int64``)
        self.variables.update(_TYPE_NAME_CONSTANTS)
        # Pre-populate variables with shapes (so identifiers resolve to shapes)
        self.variables.update(self.shapes)
        # Attributes are also accessible as variables
        self.variables.update(self.attributes)
        self._unknown_namer = unknown_namer or UnknownDimNamer()

    def lookup(self, name: str) -> Any:
        if name in self.variables:
            value = self.variables[name]
            if isinstance(value, _FailedLet):
                raise value.error
            return value
        raise NameError(f"Undefined variable: {name!r}")

    def fresh_unknown(self) -> Any:
        return current_algebra().name(self._unknown_namer())


def _eval_expr(expr: Expr, env: _EvalEnv) -> Any:
    """Evaluate an OTSL expression tree in the given environment."""

    if isinstance(expr, NumberLit):
        return expr.value

    if isinstance(expr, UnknownDim):
        return env.fresh_unknown()

    if isinstance(expr, Identifier):
        return env.lookup(expr.name)

    if isinstance(expr, StringLit):
        return expr.value

    if isinstance(expr, ShapeLiteral):
        return [_eval_expr(d, env) for d in expr.dims]

    if isinstance(expr, IndexExpr):
        obj = _eval_expr(expr.obj, env)
        idx = _eval_expr(expr.index, env)
        return obj[idx]

    if isinstance(expr, BinOp):
        left = _eval_expr(expr.left, env)
        right = _eval_expr(expr.right, env)
        return _eval_binop(expr.op, left, right)

    if isinstance(expr, FuncCall):
        return _eval_func(expr, env)

    if isinstance(expr, IfExpr):
        cond = _eval_expr(expr.condition, env)
        if current_algebra().truth(cond):
            return _eval_expr(expr.then_expr, env)
        return _eval_expr(expr.else_expr, env)

    raise TypeError(f"Unknown expression type: {type(expr).__name__}")


def _eval_binop(op: str, left: Any, right: Any) -> Any:
    """Evaluate a binary operation."""
    fn = _BINOP_DISPATCH.get(op)
    if fn is None:
        raise ValueError(f"Unsupported binary operator: {op!r}")
    return fn(left, right)


# Hoisted dispatch table for binary operations (avoids per-call dict creation).
_BINOP_DISPATCH: dict[str, Any] = {
    "+": _dim_add,
    "-": _dim_sub,
    "*": _dim_mul,
    "==": lambda a, b: current_algebra().compare("==", a, b),
    "!=": lambda a, b: current_algebra().compare("!=", a, b),
    "<": lambda a, b: current_algebra().compare("<", a, b),
    ">": lambda a, b: current_algebra().compare(">", a, b),
    "<=": lambda a, b: current_algebra().compare("<=", a, b),
    ">=": lambda a, b: current_algebra().compare(">=", a, b),
    # Python's ``a and b`` / ``a or b``, with the algebra's notion of truth.
    "and": lambda a, b: b if current_algebra().truth(a) else a,
    "or": lambda a, b: a if current_algebra().truth(a) else b,
}


def _eval_type_func(arg: Expr, env: _EvalEnv) -> int:
    """Evaluate ``type(expr)`` by looking up the element type of the tensor."""
    if isinstance(arg, Identifier):
        et = env.elem_types.get(arg.name)
        if et is not None:
            return et
    elif isinstance(arg, IndexExpr) and isinstance(arg.obj, Identifier):
        et = env.elem_types.get(arg.obj.name)
        if isinstance(et, list):
            idx = _eval_expr(arg.index, env)
            if 0 <= idx < len(et):
                return et[idx]
    return TensorProto.UNDEFINED


def _eval_full_type(call: FuncCall, env: _EvalEnv) -> TypeProto | list[TypeProto | None] | None:
    """Evaluate ``full_type(x)``; for a variadic input, the list of its types."""
    arg = call.args[0]
    if isinstance(arg, Identifier) and isinstance(env.full_types.get(arg.name), list):
        return copy.deepcopy(env.full_types[arg.name])
    return _eval_full_type_func(arg, env)


def _eval_full_type_func(arg: Expr, env: _EvalEnv) -> TypeProto | None:
    """The full ONNX type of the single input *arg* names, if known."""
    if isinstance(arg, Identifier):
        tp = env.full_types.get(arg.name)
        if isinstance(tp, TypeProto):
            return copy.deepcopy(tp)
    return None


def _eval_unwrap_optional_type_func(call: FuncCall, env: _EvalEnv) -> TypeProto | None:
    """Evaluate ``unwrap_optional_type(x)`` by stripping one optional layer."""
    tp = _eval_full_type_func(call.args[0], env)
    if tp is None:
        return None
    if tp.HasField("optional_type"):
        return copy.deepcopy(tp.optional_type.elem_type)
    return copy.deepcopy(tp)


def _unwrap_optional_type_proto(tp: TypeProto) -> TypeProto:
    """Strip one optional wrapper from a TypeProto if present."""
    if tp.HasField("optional_type"):
        return copy.deepcopy(tp.optional_type.elem_type)
    return copy.deepcopy(tp)


def _body_output_types(
    env: _EvalEnv,
    body: onnx.GraphProto,
    input_types: list[TypeProto | None],
    commit: bool = True,
) -> list[TypeProto]:
    """Output types of control-flow body *body* whose inputs have *input_types*.

    The body is inferred when the environment can (model-level inference);
    otherwise its declared output types are used.
    """
    if env.infer_subgraph is None:
        return [copy.deepcopy(out.type) for out in body.output]
    return env.infer_subgraph(body, input_types, commit)


def _strip_shapes(tp: TypeProto) -> TypeProto:
    """Copy of *tp* without any tensor shape (element types are kept)."""
    result = copy.deepcopy(tp)
    inner = result
    while True:
        if inner.HasField("sequence_type"):
            inner = inner.sequence_type.elem_type
        elif inner.HasField("optional_type"):
            inner = inner.optional_type.elem_type
        else:
            break
    if inner.HasField("tensor_type"):
        inner.tensor_type.ClearField("shape")
    return result


def _union_type_protos(left: TypeProto, right: TypeProto) -> TypeProto:
    """A type that holds a value of type *left* as well as one of *right*.

    Dimensions both sides agree on are kept; any difference (a dimension,
    the rank, or a side without a shape) makes that part unknown. A side
    without any type contributes nothing known about the shape.
    """
    lkind, rkind = left.WhichOneof("value"), right.WhichOneof("value")
    if lkind is None or rkind is None:
        return _strip_shapes(right if lkind is None else left)
    if lkind != rkind:
        return _merge_type_protos(left, right)
    if lkind == "tensor_type":
        lt, rt = left.tensor_type, right.tensor_type
        if lt.elem_type == rt.elem_type or not rt.elem_type:
            elem_type = lt.elem_type
        elif not lt.elem_type:
            elem_type = rt.elem_type
        else:
            elem_type = TensorProto.UNDEFINED
        lshape, rshape = _get_shape_from_type(left), _get_shape_from_type(right)
        result = TypeProto()
        result.tensor_type.elem_type = elem_type
        if lshape is not None and rshape is not None and len(lshape) == len(rshape):
            dims = [l if l == r else None for l, r in zip(lshape, rshape)]
            result.tensor_type.shape.SetInParent()
            for d in dims:
                _set_dim_proto(
                    result.tensor_type.shape.dim.add(),
                    int(d) if _is_known_int(d) else d,
                    0,
                )
        return result
    if lkind == "sequence_type":
        result = TypeProto()
        result.sequence_type.elem_type.CopyFrom(
            _union_type_protos(left.sequence_type.elem_type, right.sequence_type.elem_type)
        )
        return result
    if lkind == "optional_type":
        result = TypeProto()
        result.optional_type.elem_type.CopyFrom(
            _union_type_protos(left.optional_type.elem_type, right.optional_type.elem_type)
        )
        return result
    return _merge_type_protos(left, right)


def _drop_dims(tp: TypeProto | None, axes: list[int]) -> TypeProto | None:
    """Copy of tensor type *tp* without the dimensions at *axes*.

    Negative axes count from the end. A type without a known rank stays as
    it is (only its element type is known).
    """
    if tp is None or not tp.HasField("tensor_type"):
        return copy.deepcopy(tp)
    shape = _get_shape_from_type(tp)
    if shape is None:
        return copy.deepcopy(tp)
    drop = set()
    for axis in axes:
        normalized = axis + len(shape) if axis < 0 else axis
        if not 0 <= normalized < len(shape):
            raise ValueError(f"axis {axis} out of range for rank {len(shape)}")
        drop.add(normalized)
    kept = [d for i, d in enumerate(shape) if i not in drop]
    return _make_type_proto(
        [int(d) if _is_known_int(d) else d for d in kept], tp.tensor_type.elem_type
    )


def _eval_if_output_types_func(env: _EvalEnv) -> list[TypeProto]:
    """``if_output_types()`` - the union of the two branch output types.

    Each branch is inferred in the scope of the node (it has no inputs);
    dimensions the branches disagree on become unknown.
    """
    then_branch = env.attribute_protos.get("then_branch")
    else_branch = env.attribute_protos.get("else_branch")
    if then_branch is None or else_branch is None:
        return []
    then_types = _body_output_types(env, then_branch.g, [])
    else_types = _body_output_types(env, else_branch.g, [])
    return [_union_type_protos(t, e) for t, e in zip(then_types, else_types)]


# Bound on the body inference passes that widen the Loop-carried shapes.
_MAX_LOOP_WIDENING = 16


def _eval_loop_output_types_func(call: FuncCall, env: _EvalEnv) -> list[TypeProto]:
    """``loop_output_types([iterations])`` - Loop output types.

    Loop-carried outputs take the body output type merged with the carried
    input type. Scan outputs stack one body output per iteration, so their
    tensor shape is the body output shape with the iteration count
    *iterations* (a dimension value) prepended. Without *iterations*, the
    count is one fresh ``unk__N`` name shared by all scan outputs, issued only
    when a scan output has a known rank.
    """
    if call.args:
        iterations: DimValue = _eval_expr(call.args[0], env)
    else:
        fresh: list[str] = []

        def iterations_dim() -> str:
            if not fresh:
                fresh.append(env.fresh_unknown())
            return fresh[0]
    body_attr = env.attribute_protos.get("body")
    if body_attr is None:
        return []
    body = body_attr.g
    result: list[TypeProto] = []
    carried_input_types = env.node_input_types[2:]
    body_types, widened = _loop_body_output_types(env, body, carried_input_types)
    output_count = max(0, len(body.output) - 1)
    for index in range(output_count):
        body_index = index + 1
        output_tp = (
            copy.deepcopy(body_types[body_index])
            if body_index < len(body_types)
            else TypeProto()
        )
        if index in widened:
            # Zero or more iterations: the widened carried type holds both.
            result.append(_union_type_protos(widened[index], output_tp))
            continue
        existing_output_tp = (
            env.node_output_types[index]
            if index < len(env.node_output_types)
            else None
        )
        if index < len(carried_input_types) and carried_input_types[index] is not None:
            carried_input_tp = carried_input_types[index]
            if (
                carried_input_tp.HasField("optional_type")
                and existing_output_tp is not None
                and existing_output_tp.HasField("sequence_type")
                and existing_output_tp.sequence_type.elem_type.HasField("tensor_type")
                and not existing_output_tp.sequence_type.elem_type.tensor_type.HasField("shape")
            ):
                output_tp = copy.deepcopy(existing_output_tp)
            elif not (
                carried_input_tp.HasField("optional_type")
                and output_tp.HasField("sequence_type")
                and output_tp.sequence_type.elem_type.HasField("tensor_type")
                and not output_tp.sequence_type.elem_type.tensor_type.HasField("shape")
            ):
                carried_tp = _unwrap_optional_type_proto(carried_input_tp)
                output_tp = _merge_type_protos(output_tp, carried_tp)
        elif index >= len(carried_input_types):
            _prepend_scan_dim(
                output_tp, iterations if call.args else iterations_dim
            )
        result.append(output_tp)
    return result


def _forget_dim_names(tp: TypeProto, keep: set[str]) -> TypeProto:
    """Copy of *tp* whose dimension names not in *keep* are unknown."""
    result = copy.deepcopy(tp)
    pending = [result]
    while pending:
        inner = pending.pop()
        kind = inner.WhichOneof("value")
        if kind == "sequence_type":
            pending.append(inner.sequence_type.elem_type)
        elif kind == "optional_type":
            pending.append(inner.optional_type.elem_type)
        elif kind == "tensor_type" and inner.tensor_type.HasField("shape"):
            for dim in inner.tensor_type.shape.dim:
                if dim.HasField("dim_param") and dim.dim_param not in keep:
                    dim.ClearField("dim_param")
    return result


def _dim_names(tp: TypeProto) -> set[str]:
    """All dimension names that occur in *tp*."""
    names: set[str] = set()
    pending = [tp]
    while pending:
        inner = pending.pop()
        kind = inner.WhichOneof("value")
        if kind == "sequence_type":
            pending.append(inner.sequence_type.elem_type)
        elif kind == "optional_type":
            pending.append(inner.optional_type.elem_type)
        elif kind == "tensor_type" and inner.tensor_type.HasField("shape"):
            names.update(
                d.dim_param for d in inner.tensor_type.shape.dim if d.HasField("dim_param")
            )
    return names


def _eval_sequence_map_output_types_func(
    call: FuncCall, env: _EvalEnv
) -> list[TypeProto]:
    """``sequence_map_output_types()`` - SequenceMap output types.

    The body is inferred once with the element type of every sequence input
    and the type of every tensor input. Each output is a sequence of the
    corresponding body output type. A dimension name the body introduces
    becomes unknown, since it may differ from element to element; names of
    the inputs are kept, because every element of a sequence has them.
    """
    body_attr = env.attribute_protos.get("body")
    if body_attr is None:
        return []
    body = body_attr.g
    input_types: list[TypeProto | None] = []
    for tp in env.node_input_types:
        if tp is not None and tp.HasField("sequence_type"):
            input_types.append(_sequence_elem_type(tp))
        else:
            input_types.append(tp)
    keep: set[str] = set()
    for tp in input_types:
        if tp is not None:
            keep |= _dim_names(tp)
    body_types = _body_output_types(env, body, input_types)
    return [_wrap_sequence(_forget_dim_names(out_tp, keep)) for out_tp in body_types]


def _eval_scan_output_types_func(call: FuncCall, env: _EvalEnv) -> list[TypeProto]:
    """``scan_output_types()`` - Scan output types.

    The node inputs are the initial state values followed by the
    ``num_scan_inputs`` scan inputs; Scan-8 has an extra leading
    ``sequence_lens`` input and a leading batch axis on every input and
    output. The layout is recognized from the input count: one input more than
    the body has inputs means Scan-8.

    State outputs take the body output type merged with the initial state
    type. Scan outputs insert the sequence length at ``scan_output_axes[k]``
    (default 0) of the body output shape; the sequence length is the dimension
    ``scan_input_axes[j]`` (default 0) of the scan inputs, a known integer
    from any of them winning; different known lengths are an error. Scan-8 uses axis 1 and prepends the batch
    dimension. A body output without a known rank stays unshaped.
    """
    body_attr = env.attribute_protos.get("body")
    if body_attr is None:
        return []
    body = body_attr.g
    num_scan_inputs = env.attributes.get("num_scan_inputs")
    if not _is_known_int(num_scan_inputs):
        raise ValueError("Scan requires the num_scan_inputs attribute")
    input_types = list(env.node_input_types)
    batched = len(input_types) == len(body.input) + 1
    if batched:
        input_types = input_types[1:]
    if len(input_types) != len(body.input) or not 0 <= num_scan_inputs <= len(
        input_types
    ):
        raise ValueError("Scan inputs do not match the body inputs")
    state_count = len(input_types) - num_scan_inputs
    if len(body.output) < state_count:
        raise ValueError("Scan body has fewer outputs than state variables")

    def shape_of(tp: TypeProto | None) -> list[DimValue] | None:
        return None if tp is None else _get_shape_from_type(tp)

    def pick(current: DimValue, candidate: DimValue) -> DimValue:
        # The first known dimension wins; a known integer beats a name.
        # Two different known integers make the Scan invalid.
        if _is_known_int(current) and _is_known_int(candidate) and current != candidate:
            raise ValueError(f"Scan dimension mismatch: {current} vs {candidate}")
        if current is None or (
            not _is_known_int(current) and _is_known_int(candidate)
        ):
            return candidate
        return current

    input_axes = list(env.attributes.get("scan_input_axes") or [])
    sequence_length: DimValue = None
    batch: DimValue = None
    for j, tp in enumerate(input_types):
        shape = shape_of(tp)
        if shape is None:
            continue
        if batched and shape:
            batch = pick(batch, shape[0])
        if j < state_count:
            continue
        if batched:
            axis = 1
        else:
            axis = input_axes[j - state_count] if j - state_count < len(input_axes) else 0
            if axis < 0:
                axis += len(shape)
        if not 0 <= axis < len(shape):
            raise ValueError(f"scan axis {axis} out of range for rank {len(shape)}")
        sequence_length = pick(sequence_length, shape[axis])

    # The body sees one slice per step: states without the batch axis
    # (Scan-8), scan inputs without their scan axis.
    body_input_types: list[TypeProto | None] = []
    for j, tp in enumerate(input_types):
        if j < state_count:
            axes = [0] if batched else []
        elif batched:
            axes = [0, 1]
        else:
            k = j - state_count
            axes = [input_axes[k] if k < len(input_axes) else 0]
        body_input_types.append(_drop_dims(tp, axes))
    body_types = _body_output_types(env, body, body_input_types)

    output_axes = list(env.attributes.get("scan_output_axes") or [])
    result: list[TypeProto] = []
    for index, body_tp in enumerate(body_types):
        output_tp = copy.deepcopy(body_tp)
        if index < state_count:
            state_tp = input_types[index]
            if batched:
                _insert_dim(output_tp, 0, batch)
            if state_tp is not None:
                output_tp = _merge_type_protos(output_tp, state_tp)
        else:
            k = index - state_count
            if batched:
                _insert_dim(output_tp, 0, sequence_length)
                _insert_dim(output_tp, 0, batch)
            else:
                axis = output_axes[k] if k < len(output_axes) else 0
                _insert_dim(output_tp, axis, sequence_length)
        result.append(output_tp)
    return result


def _insert_dim(tp: TypeProto, axis: int, value: DimValue) -> None:
    """Insert dimension *value* at *axis* (negative: counted from the end of
    the result rank) into a tensor type with a known rank; other types stay."""
    if not (tp.HasField("tensor_type") and tp.tensor_type.HasField("shape")):
        return
    dims = list(tp.tensor_type.shape.dim)
    if axis < 0:
        axis += len(dims) + 1
    if not 0 <= axis <= len(dims):
        raise ValueError(f"scan output axis {axis} out of range")
    new_dim = onnx.TensorShapeProto.Dimension()
    _set_dim_proto(new_dim, int(value) if _is_known_int(value) else value, 0)
    tp.tensor_type.shape.ClearField("dim")
    tp.tensor_type.shape.dim.extend(dims[:axis] + [new_dim] + dims[axis:])


def _loop_body_output_types(
    env: _EvalEnv,
    body: onnx.GraphProto,
    carried_input_types: list[TypeProto | None],
) -> tuple[list[TypeProto], dict[int, TypeProto]]:
    """Infer a Loop body; return its output types and the widened carried types.

    A carried tensor may change its shape from one iteration to the next, so
    the body is first inferred with the initial carried types and every
    carried dimension that the body changes is made unknown, until the
    carried types are stable (a fixed point). The returned mapping holds the
    stable type of each carried tensor with a known rank.
    """
    if env.infer_subgraph is None:
        return [copy.deepcopy(out.type) for out in body.output], {}
    state = [copy.deepcopy(tp) for tp in carried_input_types]
    widened_indices = [
        k
        for k, tp in enumerate(state)
        if tp is not None
        and tp.HasField("tensor_type")
        and tp.tensor_type.HasField("shape")
    ]
    iteration_types = [
        _make_type_proto([], TensorProto.INT64),
        _make_type_proto([], TensorProto.BOOL),
    ]
    for _ in range(_MAX_LOOP_WIDENING):
        outputs = env.infer_subgraph(body, iteration_types + state, False)
        changed = False
        for k in widened_indices:
            out = outputs[1 + k] if 1 + k < len(outputs) else TypeProto()
            new = _union_type_protos(state[k], out)
            if not _typeproto_equal(new, state[k]):
                state[k] = new
                changed = True
        if not changed:
            break
    else:
        for k in widened_indices:
            state[k] = _strip_shapes(state[k])
    body_types = env.infer_subgraph(body, iteration_types + state, True)
    return body_types, {k: state[k] for k in widened_indices}


def _prepend_scan_dim(
    tp: TypeProto, iterations: DimValue | Callable[[], DimValue]
) -> None:
    """Prepend the stacking dimension *iterations* to a scan output tensor type.

    *iterations* may be a callable that produces the dimension; it is only
    called for a type with a known rank. A type without one stays as it is.
    """
    if not (tp.HasField("tensor_type") and tp.tensor_type.HasField("shape")):
        return
    if callable(iterations):
        iterations = iterations()
    dims = list(tp.tensor_type.shape.dim)
    tp.tensor_type.shape.ClearField("dim")
    if _is_known_int(iterations):
        iterations = int(iterations)
    _set_dim_proto(tp.tensor_type.shape.dim.add(), iterations, 0)
    tp.tensor_type.shape.dim.extend(dims)


def _typeproto_equal(left: TypeProto, right: TypeProto) -> bool:
    """Return ``True`` when two ONNX type protos are byte-for-byte equal."""
    return left.SerializeToString(deterministic=True) == right.SerializeToString(
        deterministic=True
    )


def _input_arg_name(call: FuncCall) -> str:
    arg = call.args[0] if call.args else None
    if not isinstance(arg, Identifier):
        raise TypeError(f"{call.name}() expects an input name")
    return arg.name


def _eval_input_present_func(call: FuncCall, env: _EvalEnv) -> bool:
    """``input_present(x)`` - whether the node provides optional input *x*."""
    return _input_arg_name(call) in env.present_inputs


def _eval_value_known_func(call: FuncCall, env: _EvalEnv) -> bool:
    """``value_known(x)`` - whether the contents of input *x* are known.

    ``False`` for an absent input, so specs can tell an absent optional
    input from a provided one whose value is not available.
    """
    return _input_arg_name(call) in env.tensor_values


def _eval_known_value_func(call: FuncCall, env: _EvalEnv) -> list[Any]:
    """``known_value(x)`` - the contents of input *x*.

    Unlike ``shape_value``, an unknown or absent value is not replaced by
    ``[]``: the call fails (``ValueError``), so the node is left uninferred
    instead of being inferred from a wrong value.
    """
    name = _input_arg_name(call)
    if name not in env.tensor_values:
        raise ValueError(f"value of input {name!r} is not known")
    return list(env.tensor_values[name])


def _eval_tensor_value_func(call: FuncCall, env: _EvalEnv) -> list[Any] | None:
    """``tensor_value(x)`` - the contents of input *x*, or unknown (``None``).

    Meant for ``result <out>.value`` rules: value built-ins pass the unknown
    through, and a value result that evaluates to unknown records no value.
    """
    name = _input_arg_name(call)
    if name not in env.tensor_values:
        return _UNKNOWN
    return list(env.tensor_values[name])


# Most elements a propagated tensor value may have (as for initializers).
_MAX_VALUE_ELEMENTS = 64


def _unknown_tensor_value(name: str, env: _EvalEnv) -> list[Any]:
    """``shape_value`` of a provided input whose contents are not known.

    The element count follows from the input's static shape, so the result
    keeps the length of the value with every element unknown.  Without a
    fully known (and small) static shape the length is unknown as well and a
    ``ValueError`` leaves the node uninferred.
    """
    shape = env.shapes.get(name)
    if shape is None or not all(_is_known_int(d) for d in shape):
        raise ValueError(f"value and element count of input {name!r} are unknown")
    count = math.prod(int(d) for d in shape)
    if count > _MAX_VALUE_ELEMENTS:
        raise ValueError(f"input {name!r} is too large to be a shape tensor")
    return [_UNKNOWN] * count


def _eval_attribute_func(call: FuncCall, env: _EvalEnv) -> Any:
    """Evaluate ``attribute(name, default)`` against runtime attributes."""
    name = _eval_expr(call.args[0], env)
    default = _eval_expr(call.args[1], env) if len(call.args) > 1 else None
    return env.attributes.get(name, default)


def _eval_input_type_func(call: FuncCall, env: _EvalEnv) -> int:
    """Evaluate ``input_type(name, default)`` against runtime input types."""
    name = _eval_expr(call.args[0], env)
    default = _eval_expr(call.args[1], env) if len(call.args) > 1 else TensorProto.UNDEFINED
    return env.elem_types.get(name, default)


def _eval_tensor_attribute_type_func(call: FuncCall, env: _EvalEnv) -> int:
    """Evaluate ``tensor_attribute_type(name, default)`` generically."""
    name = _eval_expr(call.args[0], env)
    default = _eval_expr(call.args[1], env) if len(call.args) > 1 else TensorProto.UNDEFINED
    attr = env.attribute_protos.get(name)
    if attr is None or attr.type != onnx.AttributeProto.TENSOR:
        return default
    return attr.t.data_type


def _eval_tensor_attribute_shape_func(call: FuncCall, env: _EvalEnv) -> list[int | None]:
    """Evaluate ``tensor_attribute_shape(name, default)`` generically."""
    name = _eval_expr(call.args[0], env)
    default = _eval_expr(call.args[1], env) if len(call.args) > 1 else []
    attr = env.attribute_protos.get(name)
    if attr is None or attr.type != onnx.AttributeProto.TENSOR:
        return _to_shape(default)
    return list(attr.t.dims)


def _eval_tensor_attribute_values_func(call: FuncCall, env: _EvalEnv) -> list[Any]:
    """Evaluate ``tensor_attribute_values(name, default)`` generically."""
    name = _eval_expr(call.args[0], env)
    default = _eval_expr(call.args[1], env) if len(call.args) > 1 else []
    attr = env.attribute_protos.get(name)
    if attr is None or attr.type != onnx.AttributeProto.TENSOR:
        return list(default) if isinstance(default, (list, tuple)) else [default]
    values = _get_tensor_values(attr.t)
    if values is None:
        return list(default) if isinstance(default, (list, tuple)) else [default]
    return list(values)


def _eval_attribute_value_type_func(call: FuncCall, env: _EvalEnv) -> int:
    """Evaluate ``attribute_value_type(name, default)`` generically."""
    name = _eval_expr(call.args[0], env)
    default = _eval_expr(call.args[1], env) if len(call.args) > 1 else TensorProto.UNDEFINED
    attr = env.attribute_protos.get(name)
    if attr is None:
        return default
    return _get_attribute_value_type(attr)


def _eval_attribute_value_shape_func(call: FuncCall, env: _EvalEnv) -> list[int | None]:
    """Evaluate ``attribute_value_shape(name, default)`` generically."""
    name = _eval_expr(call.args[0], env)
    default = _eval_expr(call.args[1], env) if len(call.args) > 1 else []
    attr = env.attribute_protos.get(name)
    if attr is None:
        return _to_shape(default)
    shape = _get_attribute_value_shape(attr)
    if shape is None:
        return _to_shape(default)
    return shape


def _eval_attribute_values_func(call: FuncCall, env: _EvalEnv) -> list[Any]:
    """Evaluate ``attribute_values(name, default)`` generically."""
    name = _eval_expr(call.args[0], env)
    default = _eval_expr(call.args[1], env) if len(call.args) > 1 else []
    attr = env.attribute_protos.get(name)
    if attr is None:
        return list(default) if isinstance(default, (list, tuple)) else [default]
    values = _get_attribute_values(attr)
    if values is None:
        return list(default) if isinstance(default, (list, tuple)) else [default]
    return list(values)


def _eval_sequence_elem_shape_func(call: FuncCall, env: _EvalEnv) -> list[DimValue]:
    """Evaluate ``sequence_elem_shape(x)`` from a known sequence type.

    Fails (``ValueError``) when the element shape is not known, not even its
    rank: returning a scalar shape would be a wrong claim.
    """
    arg = call.args[0]
    tp = _eval_full_type_func(arg, env)
    shape = None
    if tp is not None and tp.HasField("sequence_type"):
        shape = _get_shape_from_type(_sequence_elem_type(tp))
    if shape is None:
        raise ValueError("sequence element shape is unknown")
    return shape


def _eval_sequence_elem_type_func(call: FuncCall, env: _EvalEnv) -> int:
    """Evaluate ``sequence_elem_type(x, default)`` from a known sequence type."""
    arg = call.args[0]
    default = _eval_expr(call.args[1], env) if len(call.args) > 1 else TensorProto.UNDEFINED
    tp = _eval_full_type_func(arg, env)
    if tp is None or not tp.HasField("sequence_type"):
        return int(default)
    elem_tp = tp.sequence_type.elem_type
    elem_type = _get_elem_type(elem_tp)
    return elem_type if elem_type != TensorProto.UNDEFINED else int(default)


def _eval_map_value_type_func(call: FuncCall, env: _EvalEnv) -> int:
    """Evaluate ``map_value_type(x, default)`` from a known map type."""
    default = _eval_expr(call.args[1], env) if len(call.args) > 1 else TensorProto.UNDEFINED
    tp = _eval_full_type_func(call.args[0], env)
    if tp is None or not tp.HasField("map_type"):
        return int(default)
    elem_type = _get_elem_type(tp.map_type.value_type)
    return elem_type if elem_type != TensorProto.UNDEFINED else int(default)


def _eval_func(call: FuncCall, env: _EvalEnv) -> Any:
    """Evaluate a function call."""
    name = call.name

    # Env-dependent special dispatch (these access env directly, not just args)
    special = _SPECIAL_FUNC_DISPATCH.get(name)
    if special is not None:
        return special(call, env)

    # shape_value needs special handling: resolve tensor values, not shape
    if name == "shape_value":
        arg_name = call.args[0]
        if isinstance(arg_name, Identifier) and arg_name.name in env.tensor_values:
            return list(env.tensor_values[arg_name.name])
        if isinstance(arg_name, Identifier) and arg_name.name in env.present_inputs:
            return _unknown_tensor_value(arg_name.name, env)
        if isinstance(arg_name, Identifier) and arg_name.name not in env.variables:
            return []
        # Fall back to evaluating normally
        args = [_eval_expr(a, env) for a in call.args]
        return _BUILTINS[name](args)

    # resolve_reshape: inject allowzero attribute from environment
    if name == "resolve_reshape":
        args = [_eval_expr(a, env) for a in call.args]
        if len(args) < 3:
            args.append(env.attributes.get("allowzero", 0))
        return _BUILTINS[name](args)

    # Regular built-in dispatch
    if name in _BUILTINS:
        args = [_eval_expr(a, env) for a in call.args]
        return _BUILTINS[name](args)

    raise NameError(f"Unknown function: {name!r}")


# Dispatch table for env-dependent special functions (avoids long if-chain).
_SPECIAL_FUNC_DISPATCH: dict[str, Any] = {
    "type": lambda call, env: _eval_type_func(call.args[0], env),
    "full_type": _eval_full_type,
    "unwrap_optional_type": _eval_unwrap_optional_type_func,
    "if_output_types": lambda call, env: _eval_if_output_types_func(env),
    "loop_output_types": _eval_loop_output_types_func,
    "scan_output_types": _eval_scan_output_types_func,
    "sequence_map_output_types": _eval_sequence_map_output_types_func,
    "output_count": lambda call, env: _eval_output_count_func(env),
    "attribute": _eval_attribute_func,
    "input_present": _eval_input_present_func,
    "value_known": _eval_value_known_func,
    "known_value": _eval_known_value_func,
    "tensor_value": _eval_tensor_value_func,
    "input_type": _eval_input_type_func,
    "tensor_attribute_type": _eval_tensor_attribute_type_func,
    "tensor_attribute_shape": _eval_tensor_attribute_shape_func,
    "tensor_attribute_values": _eval_tensor_attribute_values_func,
    "attribute_value_type": _eval_attribute_value_type_func,
    "attribute_value_shape": _eval_attribute_value_shape_func,
    "attribute_values": _eval_attribute_values_func,
    "sequence_elem_shape": _eval_sequence_elem_shape_func,
    "sequence_elem_type": _eval_sequence_elem_type_func,
    "map_value_type": _eval_map_value_type_func,
}



# ---------------------------------------------------------------------------
# Spec execution
# ---------------------------------------------------------------------------


class ConstraintViolation(Exception):
    """Raised when a ``require`` constraint fails."""


# Errors that make a spec execution fail on a node without aborting model-level
# inference (RFC sections 17, 18).
_NODE_LOCAL_ERRORS: tuple[type[Exception], ...] = (
    ConstraintViolation,
    ValueError,
    TypeError,
    IndexError,
    KeyError,
    NameError,
    ZeroDivisionError,
    AttributeError,
)


@dataclass(frozen=True)
class _FailedLet:
    """Binding of a ``let`` whose expression failed with partial results.

    Using the name raises the original error again, so only the statements
    that depend on it fail.
    """

    error: Exception


def _store_variadic_result(
    stmt: ResultStmt,
    val: Any,
    shape_results: dict[str, Any],
    type_results: dict[str, Any],
    output_count: int | None,
) -> None:
    """Record a ``result`` of a variadic output (``outputs Ys[];``).

    ``shape`` takes a list with one shape per node output, ``None`` marking an
    unknown shape; ``type`` takes one element type for all node outputs or a
    list with one per output. Other fields are not supported. When the node
    is known (*output_count*), a list must have one entry per node output;
    otherwise the node is invalid (``ConstraintViolation``).
    """
    if stmt.field == "shape":
        if not isinstance(val, (list, tuple)):
            raise TypeError(f"{stmt.target}.shape needs a list of shapes")
        new_value: Any = [None if item is None else _to_shape(item) for item in val]
        results = shape_results
    elif stmt.field == "type":
        if isinstance(val, (list, tuple)):
            new_value = [_to_elem_type(item) for item in val]
        else:
            new_value = _to_elem_type(val)
        results = type_results
    else:
        raise TypeError(
            f"{stmt.target}.{stmt.field} is not supported for a variadic output"
        )
    if (
        isinstance(new_value, list)
        and output_count is not None
        and len(new_value) != output_count
    ):
        raise ConstraintViolation(
            f"{stmt.target}.{stmt.field} has {len(new_value)} entries for "
            f"{output_count} node outputs"
        )
    if stmt.target in results and results[stmt.target] != new_value:
        raise ConstraintViolation(
            f"Conflicting assignments for {stmt.target}.{stmt.field}"
        )
    results[stmt.target] = new_value


def _execute_spec(
    spec: ShapeSpec,
    shapes: dict[str, list[int | None]],
    attributes: dict[str, Any],
    tensor_values: dict[str, list[int]] | None = None,
    elem_types: dict[str, Any] | None = None,
    attribute_protos: dict[str, Any] | None = None,
    full_types: dict[str, Any] | None = None,
    node_input_types: list[Any] | None = None,
    node_output_types: list[Any] | None = None,
    unknown_namer: UnknownDimNamer | None = None,
    present_outputs: set[str] | None = None,
    present_inputs: set[str] | None = None,
    infer_subgraph: SubgraphInferrer | None = None,
    partial_results: bool = False,
) -> tuple[dict[str, list[int | None]], dict[str, int], dict[str, list[Any]], dict[str, Any]]:
    """Execute an OTSL spec and return the output shapes and element types.

    Parameters
    ----------
    spec:
        Parsed OTSL shape specification.
    shapes:
        Mapping from input name (as declared in the spec) to its concrete shape.
    attributes:
        Mapping from attribute name to its value.
    tensor_values:
        Optional mapping from input name to its concrete integer values
        (needed for shape-tensor inputs like Reshape's ``shape`` input).
    elem_types:
        Optional mapping from input name to its ONNX element type
        (``TensorProto`` enum value).  For variadic inputs the value is a
        ``list[int]``.
    unknown_namer:
        Generator for the names of fresh ``?`` dimensions.  Model-level
        inference passes one shared instance for all nodes so that names are
        unique across the model; a private generator is used when omitted.
    present_outputs:
        Spec output names the node actually produces.  ``result`` statements
        for other outputs (absent optional outputs) are skipped, so they
        neither fail nor consume fresh ``?`` names.  ``None`` means all.
    partial_results:
        Isolate statement failures (model-level inference): a statement that
        raises one of the node-local errors other than ``ConstraintViolation``
        fails on its own. A ``require`` is then skipped, a ``result`` is not
        recorded, and a ``let`` fails every later use of its name. A falsy
        ``require`` and conflicting results still fail the whole execution.
        Without it the first error propagates.

    Returns
    -------
    tuple
        ``(shape_results, type_results, value_results, onnx_type_results)`` where *shape_results*
        maps output names to inferred shapes, *type_results* maps output names
        to inferred element types, *value_results* maps output names to
        flattened tensor values for shape-relevant outputs, and
        *onnx_type_results* maps output names to full ONNX type protos.
    """
    env = _EvalEnv(
        shapes,
        attributes,
        tensor_values,
        elem_types,
        attribute_protos,
        full_types,
        node_input_types,
        node_output_types,
        unknown_namer,
        present_inputs,
        infer_subgraph,
    )
    shape_results: dict[str, list[int | None]] = {}
    type_results: dict[str, int] = {}
    value_results: dict[str, list[Any]] = {}
    onnx_type_results: dict[str, Any] = {}

    def run_statement(stmt: Any) -> None:
        if isinstance(stmt, LetStmt):
            env.variables[stmt.name] = _eval_expr(stmt.expr, env)

        elif isinstance(stmt, RequireStmt):
            val = _eval_expr(stmt.expr, env)
            if not current_algebra().truth(val):
                raise ConstraintViolation(f"Constraint violated: {stmt.expr}")

        elif isinstance(stmt, ResultStmt):
            if present_outputs is not None and stmt.target not in present_outputs:
                return
            if spec.variadic_output:
                _store_variadic_result(
                    stmt,
                    _eval_expr(stmt.expr, env),
                    shape_results,
                    type_results,
                    None if node_output_types is None else len(node_output_types),
                )
                return
            if stmt.field == "shape":
                val = _eval_expr(stmt.expr, env)
                new_value = _to_shape(val)
                if (
                    stmt.target in shape_results
                    and shape_results[stmt.target] != new_value
                ):
                    raise ConstraintViolation(
                        f"Conflicting assignments for {stmt.target}.shape"
                    )
                shape_results[stmt.target] = new_value
            elif stmt.field == "type":
                val = _eval_expr(stmt.expr, env)
                new_value = _to_elem_type(val)
                if (
                    stmt.target in type_results
                    and type_results[stmt.target] != new_value
                ):
                    raise ConstraintViolation(
                        f"Conflicting assignments for {stmt.target}.type"
                    )
                type_results[stmt.target] = new_value
            elif stmt.field == "value":
                val = _eval_expr(stmt.expr, env)
                if val is _UNKNOWN:
                    # The value is not known: record none.
                    return
                new_value = list(val) if isinstance(val, (list, tuple)) else [val]
                if (
                    stmt.target in value_results
                    and value_results[stmt.target] != new_value
                ):
                    raise ConstraintViolation(
                        f"Conflicting assignments for {stmt.target}.value"
                    )
                value_results[stmt.target] = new_value
            elif stmt.field == "onnx_type":
                val = _eval_expr(stmt.expr, env)
                if isinstance(val, TypeProto):
                    new_value = copy.deepcopy(val)
                    existing = onnx_type_results.get(stmt.target)
                    if isinstance(existing, TypeProto) and not _typeproto_equal(
                        existing, new_value
                    ):
                        raise ConstraintViolation(
                            f"Conflicting assignments for {stmt.target}.onnx_type"
                        )
                    onnx_type_results[stmt.target] = new_value
                elif (
                    isinstance(val, list)
                    and val
                    and all(isinstance(item, TypeProto) for item in val)
                ):
                    new_value = list(val)
                    existing = onnx_type_results.get(stmt.target)
                    if isinstance(existing, list) and len(existing) == len(new_value):
                        if any(
                            not _typeproto_equal(left, right)
                            for left, right in zip(existing, new_value)
                        ):
                            raise ConstraintViolation(
                                f"Conflicting assignments for {stmt.target}.onnx_type"
                            )
                    elif existing is not None:
                        raise ConstraintViolation(
                            f"Conflicting assignments for {stmt.target}.onnx_type"
                        )
                    onnx_type_results[stmt.target] = new_value  # type: ignore[assignment]


    namer = env._unknown_namer
    for stmt in spec.statements:
        if not partial_results:
            run_statement(stmt)
            continue
        checkpoint = namer.checkpoint()
        try:
            run_statement(stmt)
        except ConstraintViolation:
            raise
        except _NODE_LOCAL_ERRORS as error:
            # Only this statement fails: a ``require`` that cannot be decided
            # is skipped, a ``result`` is not recorded, and a ``let`` makes
            # every later statement that uses its name fail.
            namer.rollback(checkpoint)
            if isinstance(stmt, LetStmt):
                env.variables[stmt.name] = _FailedLet(error)

    return shape_results, type_results, value_results, onnx_type_results


# ---------------------------------------------------------------------------
# ONNX helper utilities
# ---------------------------------------------------------------------------


def _get_shape_from_type(tp: TypeProto) -> list[DimValue] | None:
    """Extract a shape from an ONNX TypeProto."""
    if tp.HasField("optional_type"):
        return _get_shape_from_type(tp.optional_type.elem_type)
    if not tp.HasField("tensor_type"):
        return None
    tt = tp.tensor_type
    if not tt.HasField("shape"):
        return None
    dims: list[DimValue] = []
    for d in tt.shape.dim:
        if d.HasField("dim_value"):
            dims.append(current_algebra().known(d.dim_value))
        elif d.dim_param:
            dims.append(current_algebra().name(d.dim_param))
        else:
            dims.append(None)
    return dims


def _get_elem_type(tp: TypeProto) -> int:
    """Extract element type from ONNX TypeProto."""
    if tp.HasField("optional_type"):
        return _get_elem_type(tp.optional_type.elem_type)
    if tp.HasField("tensor_type"):
        return tp.tensor_type.elem_type
    return TensorProto.UNDEFINED


def _set_dim_proto(
    dim: onnx.TensorShapeProto.Dimension,
    value: DimValue,
    unknown_index: int,
) -> int:
    """Populate one ONNX dimension proto from a symbolic shape value."""
    onnx_value = current_algebra().to_onnx(value)
    if isinstance(onnx_value, int):
        dim.dim_value = onnx_value
    elif isinstance(onnx_value, str):
        dim.dim_param = onnx_value
    return unknown_index


def _make_type_proto(
    shape: list[DimValue], elem_type: int = TensorProto.FLOAT
) -> TypeProto:
    """Create an ONNX TypeProto from a shape list."""
    tp = TypeProto()
    tensor_tp = tp.tensor_type
    tensor_tp.elem_type = elem_type
    shape_pb = tensor_tp.shape
    shape_pb.SetInParent()  # force creation even for 0-D scalars
    unknown_index = 0
    for d in shape:
        dim = shape_pb.dim.add()
        unknown_index = _set_dim_proto(dim, d, unknown_index)
    return tp


def _make_sequence_type_proto(
    shape: list[DimValue] | None,
    elem_type: int = TensorProto.FLOAT,
) -> TypeProto:
    """Create a sequence-of-tensor ONNX TypeProto."""
    tp = TypeProto()
    elem_tp = tp.sequence_type.elem_type.tensor_type
    elem_tp.elem_type = elem_type
    if shape is not None:
        shape_pb = elem_tp.shape
        shape_pb.SetInParent()
        unknown_index = 0
        for dim_value in shape:
            dim = shape_pb.dim.add()
            unknown_index = _set_dim_proto(dim, dim_value, unknown_index)
    return tp


_UNKNOWN_PLACEHOLDER = re.compile(r"unk__\d+")


def _is_unknown_placeholder(value: Any) -> bool:
    """Return whether *value* is a bare ``unk__N`` name (as ``?`` issues them).

    An expression that contains such a name (``unk__0 + 1``) is not one.
    """
    return _is_dim_name(value) and _UNKNOWN_PLACEHOLDER.fullmatch(str(value)) is not None


def _merge_tensor_shapes(
    left: list[DimValue] | None,
    right: list[DimValue] | None,
) -> list[DimValue] | None:
    """Merge two tensor shapes conservatively."""
    if left is None:
        return right
    if right is None:
        return left
    if len(left) != len(right):
        return None
    merged: list[int | None] = []
    for l, r in zip(left, right):
        l_unknown = l is None or _is_unknown_placeholder(l)
        r_unknown = r is None or _is_unknown_placeholder(r)
        if l == r:
            merged.append(l)
        elif l_unknown:
            merged.append(r)
        elif r_unknown:
            merged.append(l)
        else:
            merged.append(None)
    return merged


def _merge_type_protos(left: TypeProto, right: TypeProto) -> TypeProto:
    """Merge two ONNX TypeProto instances conservatively."""
    # An empty type (e.g. a graph output declared without a type) carries no
    # information, so the other side wins.
    if left.WhichOneof("value") is None:
        return copy.deepcopy(right)
    if right.WhichOneof("value") is None:
        return copy.deepcopy(left)
    if left.HasField("tensor_type") and right.HasField("tensor_type"):
        left_shape = _get_shape_from_type(left)
        right_shape = _get_shape_from_type(right)
        merged_shape = _merge_tensor_shapes(left_shape, right_shape)
        elem_type = left.tensor_type.elem_type or right.tensor_type.elem_type
        if merged_shape is None:
            # No shape survives (neither side has one, or the ranks differ);
            # a known element type is still kept.
            merged = copy.deepcopy(left)
            merged.tensor_type.elem_type = elem_type
            return merged
        return _make_type_proto(merged_shape, elem_type)

    if left.HasField("sequence_type") and right.HasField("sequence_type"):
        left_elem = left.sequence_type.elem_type
        right_elem = right.sequence_type.elem_type
        if left_elem.HasField("tensor_type") and right_elem.HasField("tensor_type"):
            merged_shape = _merge_tensor_shapes(
                _get_shape_from_type(left_elem),
                _get_shape_from_type(right_elem),
            )
            elem_type = (
                left_elem.tensor_type.elem_type or right_elem.tensor_type.elem_type
            )
            if merged_shape is None:
                merged = copy.deepcopy(left)
                merged.sequence_type.elem_type.tensor_type.elem_type = elem_type
                return merged
            return _make_sequence_type_proto(merged_shape, elem_type)

    return copy.deepcopy(left)


def _merge_or_set_shape(
    known_shapes: dict[str, list[int | None]],
    name: str,
    shape: list[int | None],
) -> None:
    """Preserve existing concrete shape information when new data is weaker."""
    if name in known_shapes:
        merged = _merge_tensor_shapes(known_shapes[name], shape)
        known_shapes[name] = shape if merged is None else merged
    else:
        known_shapes[name] = shape


def _merge_or_set_type(
    known_types: dict[str, TypeProto],
    name: str,
    tp: TypeProto,
) -> None:
    """Preserve existing concrete type information when new data is weaker."""
    if name in known_types:
        known_types[name] = _merge_type_protos(known_types[name], tp)
    else:
        known_types[name] = copy.deepcopy(tp)


def _get_initializer_values(initializer: TensorProto) -> list[int]:
    """Extract integer values from an ONNX initializer."""
    arr = numpy_helper.to_array(initializer)
    return arr.flatten().astype(int).tolist()


def _get_tensor_values(initializer: TensorProto) -> list[Any] | None:
    """Extract flattened tensor values when they are small and shape-relevant."""
    arr = numpy_helper.to_array(initializer)
    flat = arr.flatten()
    if flat.size > 64:
        return None
    values = flat.tolist()
    if isinstance(values, list):
        return values
    return [values]


def _get_attribute_value(attr: onnx.AttributeProto) -> Any:
    """Extract a Python value from an ONNX AttributeProto."""
    _atype = attr.type
    if _atype == onnx.AttributeProto.INT:
        return attr.i
    if _atype == onnx.AttributeProto.INTS:
        return list(attr.ints)
    if _atype == onnx.AttributeProto.FLOAT:
        return attr.f
    if _atype == onnx.AttributeProto.FLOATS:
        return list(attr.floats)
    if _atype == onnx.AttributeProto.STRING:
        return attr.s.decode("utf-8")
    if _atype == onnx.AttributeProto.STRINGS:
        return [s.decode("utf-8") for s in attr.strings]
    if _atype == onnx.AttributeProto.TYPE_PROTO:
        return copy.deepcopy(attr.tp)
    return None


def _get_attribute_value_shape(attr: onnx.AttributeProto) -> list[int | None] | None:
    """Return the tensor-like shape of an ONNX attribute value."""
    _atype = attr.type
    if _atype == onnx.AttributeProto.TENSOR:
        return list(attr.t.dims)
    if _atype in (onnx.AttributeProto.INT, onnx.AttributeProto.FLOAT, onnx.AttributeProto.STRING):
        return []
    if _atype == onnx.AttributeProto.INTS:
        return [len(attr.ints)]
    if _atype == onnx.AttributeProto.FLOATS:
        return [len(attr.floats)]
    if _atype == onnx.AttributeProto.STRINGS:
        return [len(attr.strings)]
    return None


def _get_attribute_value_type(attr: onnx.AttributeProto) -> int:
    """Return the tensor element type represented by an ONNX attribute value."""
    _atype = attr.type
    if _atype == onnx.AttributeProto.TENSOR:
        return attr.t.data_type
    if _atype in (onnx.AttributeProto.INT, onnx.AttributeProto.INTS):
        return TensorProto.INT64
    if _atype in (onnx.AttributeProto.FLOAT, onnx.AttributeProto.FLOATS):
        return TensorProto.FLOAT
    if _atype in (onnx.AttributeProto.STRING, onnx.AttributeProto.STRINGS):
        return TensorProto.STRING
    return TensorProto.UNDEFINED


def _get_attribute_values(attr: onnx.AttributeProto) -> list[Any] | None:
    """Return flattened tensor-like values from an ONNX attribute."""
    if attr.type == onnx.AttributeProto.TENSOR:
        return _get_tensor_values(attr.t)
    value = _get_attribute_value(attr)
    if value is None or isinstance(value, TypeProto):
        return None
    if isinstance(value, list):
        return list(value)
    return [value]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@dataclass
class _GraphScope:
    """What is known about the values of the graphs enclosing a subgraph."""

    shapes: dict[str, list[Any]]
    elem_types: dict[str, int]
    types: dict[str, TypeProto]
    values: dict[str, list[Any]]


@dataclass(frozen=True)
class _ModelSpecs:
    """The specs for the nodes of one model."""

    # Bundled rule blocks by domain, then lowercase op_type.
    bundled: dict[str, dict[str, Any]]
    # Rule blocks the model embeds (otsl.embedding); they take the place of
    # bundled ones.
    embedded: dict[str, dict[str, list[ShapeSpec]]]
    # Opset version the model imports per (normalized) domain.
    opsets: dict[str, int]

    def spec_for(self, node: onnx.NodeProto) -> ShapeSpec | None:
        """The rule block for *node*, or ``None`` when it has none."""
        domain = normalize_domain(node.domain)
        op = node.op_type.lower()
        blocks = self.embedded.get(domain, {}).get(op)
        if blocks is None:
            blocks = self.bundled.get(domain, {}).get(op)
        return select_spec(blocks, self.opsets.get(domain))


class OtslNumericalShapeInferenceEngine:
    """Numerical shape inference engine backed by OTSL operator specifications.

    Usage::

        engine = OtslNumericalShapeInferenceEngine()
        inferred_model = engine.infer_shapes(model)
    """

    def __init__(self) -> None:
        # Rule blocks by operator domain ("" is the ONNX domain), then
        # lowercase op_type (a single ShapeSpec stands for itself).
        self._specs: dict[str, dict[str, Any]] = {
            domain: load_all_spec_blocks(domain) for domain in spec_domains()
        }

    def infer_shapes(self, model: ModelProto) -> ModelProto:
        """Infer shapes for all nodes in *model*.

        The interface mirrors ``onnx.shape_inference.infer_shapes``:
        returns a *new* ``ModelProto`` with inferred shapes populated in
        ``graph.value_info`` and ``graph.output``.
        """
        model = copy.deepcopy(model)
        graph = model.graph
        specs = _ModelSpecs(
            self._specs,
            # Specs the model embeds for its custom operators; an invalid
            # one is skipped with a warning.
            embedded_specs(model, strict=False),
            # Opset version the model imports per (normalized) domain.
            {normalize_domain(o.domain): o.version for o in model.opset_import},
        )
        with use_algebra(self.dim_algebra):
            unknown_namer = UnknownDimNamer(_collect_dim_params(graph))
            self._infer_graph(graph, unknown_namer, specs)
        return model

    #: Dimension algebra the engine evaluates with (``otsl.dim_algebra``).
    dim_algebra: DimAlgebra = NUMERICAL_ALGEBRA

    def _infer_graph(
        self,
        graph: onnx.GraphProto,
        unknown_namer: UnknownDimNamer,
        specs: _ModelSpecs,
        scope: _GraphScope | None = None,
    ) -> None:
        """Infer shapes for the nodes of *graph* in place.

        *specs* gives the spec of each node of the model.

        *scope* holds what is known about the values of enclosing graphs when
        *graph* is a subgraph (a control-flow body). Nodes of a subgraph
        without a spec are skipped instead of failing the whole model.
        """
        # Collect known shapes -------------------------------------------------
        known_shapes: dict[str, list[int | None]] = {}
        known_elem_types: dict[str, int] = {}
        known_types: dict[str, TypeProto] = {}
        known_tensor_values: dict[str, list[Any]] = {}
        if scope is not None:
            known_shapes.update(scope.shapes)
            known_elem_types.update(scope.elem_types)
            known_types.update(scope.types)
            known_tensor_values.update(scope.values)
            # Names declared in the subgraph shadow the enclosing ones.
            for name in [vi.name for vi in graph.input] + [
                init.name for init in graph.initializer
            ]:
                for known in (
                    known_shapes, known_elem_types, known_types, known_tensor_values
                ):
                    known.pop(name, None)

        for inp in graph.input:
            s = _get_shape_from_type(inp.type)
            if s is not None:
                known_shapes[inp.name] = s
            known_elem_types[inp.name] = _get_elem_type(inp.type)
            known_types[inp.name] = copy.deepcopy(inp.type)

        # Values from existing value_info
        for vi in graph.value_info:
            s = _get_shape_from_type(vi.type)
            if s is not None:
                known_shapes[vi.name] = s
            known_elem_types[vi.name] = _get_elem_type(vi.type)
            known_types[vi.name] = copy.deepcopy(vi.type)

        # Initialiser shapes and values ----------------------------------------
        initializer_values: dict[str, list[int | float]] = {}
        for init in graph.initializer:
            arr = numpy_helper.to_array(init)
            known_shapes[init.name] = list(arr.shape)
            known_elem_types.setdefault(init.name, init.data_type)
            known_types.setdefault(init.name, _make_type_proto(list(arr.shape), init.data_type))
            # Keep integer values for shape-tensor resolution
            if init.data_type in (
                TensorProto.INT32,
                TensorProto.INT64,
                TensorProto.INT16,
                TensorProto.INT8,
            ):
                initializer_values[init.name] = arr.flatten().astype(int).tolist()
            # Also extract float values for operators that need them
            # (e.g. Resize/Upsample scales, Range start/limit/delta).
            elif init.data_type in (
                TensorProto.FLOAT,
                TensorProto.DOUBLE,
                TensorProto.FLOAT16,
            ):
                flat = arr.flatten().tolist()
                # Skip tensors containing NaN / Inf values.
                if any(math.isnan(v) or math.isinf(v) for v in flat):
                    continue
                # Store integer-valued floats as int for compatibility
                initializer_values[init.name] = [
                    int(v) if v == int(v) else v for v in flat
                ]
            tensor_values = _get_tensor_values(init)
            if tensor_values is not None:
                known_tensor_values[init.name] = tensor_values

        # After the initializers, which may be outputs themselves.
        for out in graph.output:
            known_types.setdefault(out.name, copy.deepcopy(out.type))

        # Forward pass: infer shapes node by node -----------------------------
        value_info_names = {vi.name for vi in graph.value_info}

        def infer_subgraph(
            body: onnx.GraphProto, input_types: list, commit: bool
        ) -> list[TypeProto]:
            target = body if commit else copy.deepcopy(body)
            for vi, tp in zip(target.input, input_types):
                if tp is not None:
                    vi.type.CopyFrom(_merge_type_protos(vi.type, tp))
            checkpoint = unknown_namer.checkpoint()
            self._infer_graph(
                target,
                unknown_namer,
                specs,
                _GraphScope(
                    known_shapes, known_elem_types, known_types, known_tensor_values
                ),
            )
            if commit:
                # The body now holds the fresh names: they stay reserved even
                # if the node or one of its statements fails.
                unknown_namer.pin()
            else:
                unknown_namer.rollback(checkpoint)
            return [copy.deepcopy(out.type) for out in target.output]

        for node in graph.node:
            spec = specs.spec_for(node)
            if spec is None:
                # No spec for this (domain, op_type) or none of its rule blocks
                # applies to the imported opset, e.g. a custom or model-local
                # function operator: like onnx, skip the node.
                # Its outputs keep what the model's value_info declares.
                continue

            # Map ONNX node inputs -> OTSL spec input names
            input_shapes: dict[str, list[int | None]] = {}
            input_elem_types: dict[str, Any] = {}
            input_full_types: dict[str, Any] = {}
            tensor_vals: dict[str, list[int]] = {}

            if spec.inputs and spec.inputs[0].variadic:
                # Variadic: all node inputs map to the variadic name
                var_name = spec.inputs[0].name
                var_shapes = []
                var_types: list[int] = []
                for onnx_in in node.input:
                    # ``None`` marks an unknown shape; shape built-ins reject
                    # it instead of mistaking it for a scalar.
                    var_shapes.append(
                        known_shapes[onnx_in]
                        if onnx_in and onnx_in in known_shapes
                        else None
                    )
                    if onnx_in in known_elem_types:
                        var_types.append(known_elem_types[onnx_in])
                    elif onnx_in in known_types:
                        var_types.append(_get_elem_type(known_types[onnx_in]))
                    else:
                        var_types.append(TensorProto.UNDEFINED)
                input_shapes[var_name] = var_shapes  # type: ignore[assignment]
                input_elem_types[var_name] = var_types
                input_full_types[var_name] = [
                    known_types.get(onnx_in) if onnx_in else None for onnx_in in node.input
                ]
                # The contents of every member, unknown where not known.
                tensor_vals[var_name] = [  # type: ignore[assignment]
                    list(known_tensor_values[onnx_in])
                    if onnx_in and onnx_in in known_tensor_values
                    else _UNKNOWN
                    for onnx_in in node.input
                ]
            else:
                for i, inp_decl in enumerate(spec.inputs):
                    if i < len(node.input) and node.input[i]:
                        onnx_name = node.input[i]
                        if onnx_name in known_shapes:
                            input_shapes[inp_decl.name] = known_shapes[onnx_name]
                        elif onnx_name in known_types:
                            shape = _get_shape_from_type(known_types[onnx_name])
                            if shape is not None:
                                input_shapes[inp_decl.name] = shape
                        if onnx_name in known_elem_types:
                            input_elem_types[inp_decl.name] = known_elem_types[onnx_name]
                        elif onnx_name in known_types:
                            elem_type = _get_elem_type(known_types[onnx_name])
                            if elem_type != TensorProto.UNDEFINED:
                                input_elem_types[inp_decl.name] = elem_type
                        if onnx_name in known_types:
                            input_full_types[inp_decl.name] = copy.deepcopy(
                                known_types[onnx_name]
                            )
                        if onnx_name in known_tensor_values:
                            tensor_vals[inp_decl.name] = list(known_tensor_values[onnx_name])

            # Map node attributes -> OTSL attribute names
            attrs: dict[str, Any] = {}
            node_attr_map = {a.name: a for a in node.attribute}
            for attr_name, attr in node_attr_map.items():
                attrs[attr_name] = _get_attribute_value(attr)
            for attr_name in spec.attributes:
                if attr_name in node_attr_map:
                    attrs[attr_name] = _get_attribute_value(node_attr_map[attr_name])
            # Execute the spec --------------------------------------------------
            namer_checkpoint = unknown_namer.checkpoint()
            try:
                node_input_types = [
                    copy.deepcopy(known_types[name]) if name in known_types else None
                    for name in node.input
                ]
                node_output_types = [
                    copy.deepcopy(known_types[name]) if name in known_types else None
                    for name in node.output
                ]
                output_shapes, output_types, output_values, output_onnx_types = _execute_spec(
                    spec, input_shapes, attrs, tensor_vals,
                    elem_types=input_elem_types,
                    attribute_protos=node_attr_map,
                    full_types=input_full_types,
                    node_input_types=node_input_types,
                    node_output_types=node_output_types,
                    unknown_namer=unknown_namer,
                    present_outputs=_present_spec_outputs(spec, node),
                    present_inputs=_present_spec_inputs(spec, node),
                    infer_subgraph=infer_subgraph,
                    partial_results=True,
                )
            except _NODE_LOCAL_ERRORS:
                unknown_namer.rollback(namer_checkpoint)
                continue  # graceful degradation for unsupported edge cases

            # Store results back ------------------------------------------------
            if spec.variadic_output:
                out_name = spec.outputs[0]
                variadic_shapes = output_shapes.get(out_name)
                variadic_types = output_types.get(out_name, TensorProto.UNDEFINED)
                for j, onnx_out in enumerate(node.output):
                    if not onnx_out:
                        continue
                    out_shape = (
                        variadic_shapes[j]
                        if variadic_shapes is not None and j < len(variadic_shapes)
                        else None
                    )
                    if isinstance(variadic_types, list):
                        et = (
                            variadic_types[j]
                            if j < len(variadic_types)
                            else TensorProto.UNDEFINED
                        )
                    else:
                        et = variadic_types
                    if out_shape is None:
                        if et == TensorProto.UNDEFINED:
                            continue
                        tp = TypeProto()
                        tp.tensor_type.elem_type = et
                    else:
                        _merge_or_set_shape(known_shapes, onnx_out, out_shape)
                        tp = _make_type_proto(out_shape, et)
                    if et != TensorProto.UNDEFINED:
                        known_elem_types[onnx_out] = et
                    _merge_or_set_type(known_types, onnx_out, tp)
                    if onnx_out not in value_info_names:
                        vi = graph.value_info.add()
                        vi.name = onnx_out
                        vi.type.CopyFrom(tp)
                        value_info_names.add(onnx_out)
                continue

            typed_outputs = {
                stmt.target
                for stmt in spec.statements
                if isinstance(stmt, ResultStmt) and stmt.field == "type"
            }
            if len(spec.outputs) == 1:
                out_name = spec.outputs[0]
                inferred_onnx_many = output_onnx_types.get(out_name)
                if (
                    isinstance(inferred_onnx_many, list)
                    and inferred_onnx_many
                    and all(isinstance(tp, TypeProto) for tp in inferred_onnx_many)
                ):
                    for onnx_out, output_tp in zip(node.output, inferred_onnx_many):
                        if not onnx_out:
                            continue
                        tp = copy.deepcopy(output_tp)
                        _merge_or_set_type(known_types, onnx_out, tp)
                        shape = _get_shape_from_type(tp)
                        if shape is not None:
                            _merge_or_set_shape(known_shapes, onnx_out, shape)
                        elem_type = _get_elem_type(tp)
                        if elem_type != TensorProto.UNDEFINED:
                            known_elem_types[onnx_out] = elem_type
                        if onnx_out not in value_info_names:
                            vi = graph.value_info.add()
                            vi.name = onnx_out
                            vi.type.CopyFrom(tp)
                            value_info_names.add(onnx_out)
                    continue

            if len(spec.outputs) == 1:
                out_name = spec.outputs[0]
                inferred_many = output_shapes.get(out_name)
                if (
                    isinstance(inferred_many, list)
                    and inferred_many
                    and all(isinstance(shape, (list, tuple)) for shape in inferred_many)
                ):
                    et = output_types.get(out_name, TensorProto.UNDEFINED)
                    if out_name not in typed_outputs and node.input:
                        et = known_elem_types.get(
                            node.input[0], TensorProto.UNDEFINED
                        )
                    for onnx_out, inferred in zip(node.output, inferred_many):
                        if not onnx_out:
                            continue
                        shape = _to_shape(inferred)
                        _merge_or_set_shape(known_shapes, onnx_out, shape)
                        # An open type keeps the one the model declares.
                        if et != TensorProto.UNDEFINED:
                            known_elem_types[onnx_out] = et
                        tp = _make_type_proto(shape, et)
                        _merge_or_set_type(known_types, onnx_out, tp)
                        if onnx_out not in value_info_names:
                            vi = graph.value_info.add()
                            vi.name = onnx_out
                            vi.type.CopyFrom(tp)
                            value_info_names.add(onnx_out)
                    continue

            for j, out_name in enumerate(spec.outputs):
                if j < len(node.output) and node.output[j]:
                    onnx_out = node.output[j]
                    # A list holds one type per node output; it only applies
                    # to a spec with a single output (above).
                    if isinstance(output_onnx_types.get(out_name), TypeProto):
                        output_tp = copy.deepcopy(output_onnx_types[out_name])
                        _merge_or_set_type(known_types, onnx_out, output_tp)
                        shape = _get_shape_from_type(output_tp)
                        if shape is not None:
                            _merge_or_set_shape(known_shapes, onnx_out, shape)
                        elem_type = _get_elem_type(output_tp)
                        if elem_type != TensorProto.UNDEFINED:
                            known_elem_types[onnx_out] = elem_type
                        if onnx_out not in value_info_names:
                            vi = graph.value_info.add()
                            vi.name = onnx_out
                            vi.type.CopyFrom(output_tp)
                            value_info_names.add(onnx_out)

                    inferred = output_shapes.get(out_name)
                    if inferred is not None:
                        _merge_or_set_shape(known_shapes, onnx_out, inferred)

                        # Element type from the spec; that of the first input
                        # if the spec has no type result for the output.
                        et = output_types.get(out_name, TensorProto.UNDEFINED)
                        if out_name not in typed_outputs and node.input:
                            et = known_elem_types.get(
                                node.input[0], TensorProto.UNDEFINED
                            )
                        # An open type keeps the one the model declares.
                        if et != TensorProto.UNDEFINED:
                            known_elem_types[onnx_out] = et

                        # Update value_info or output
                        tp = _make_type_proto(inferred, et)
                        _merge_or_set_type(known_types, onnx_out, tp)
                        if onnx_out not in value_info_names:
                            vi = graph.value_info.add()
                            vi.name = onnx_out
                            vi.type.CopyFrom(tp)
                            value_info_names.add(onnx_out)
                    elif (
                        output_types.get(out_name, TensorProto.UNDEFINED)
                        != TensorProto.UNDEFINED
                    ):
                        # The shape is not known, but the element type is.
                        et = output_types[out_name]
                        known_elem_types[onnx_out] = et
                        tp = TypeProto()
                        tp.tensor_type.elem_type = et
                        _merge_or_set_type(known_types, onnx_out, tp)
                        if onnx_out not in value_info_names:
                            vi = graph.value_info.add()
                            vi.name = onnx_out
                            vi.type.CopyFrom(known_types[onnx_out])
                            value_info_names.add(onnx_out)
                    if out_name in output_values:
                        known_tensor_values[onnx_out] = list(output_values[out_name])


        # Patch graph outputs with inferred shapes ----------------------------
        for out in graph.output:
            if out.name in known_types:
                out.type.CopyFrom(_merge_type_protos(out.type, known_types[out.name]))
                continue
            if out.name in known_shapes:
                inferred = known_shapes[out.name]
                et = known_elem_types.get(out.name, _get_elem_type(out.type))
                out.type.CopyFrom(_merge_type_protos(out.type, _make_type_proto(inferred, et)))

    # -----------------------------------------------------------------------
    # Special-case helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def _handle_constant(
        node: Any, node_attr_map: dict[str, Any],
    ) -> tuple[list[int | None] | None, int]:
        """Infer shape and element type of a Constant node from its attribute."""
        if "value" in node_attr_map:
            attr = node_attr_map["value"]
            if attr.type == onnx.AttributeProto.TENSOR:
                t = attr.t
                shape = list(t.dims) if t.dims else []
                return shape, t.data_type
        if "value_int" in node_attr_map:
            return [], TensorProto.INT64
        if "value_float" in node_attr_map:
            return [], TensorProto.FLOAT
        if "value_ints" in node_attr_map:
            attr = node_attr_map["value_ints"]
            return [len(attr.ints)], TensorProto.INT64
        if "value_floats" in node_attr_map:
            attr = node_attr_map["value_floats"]
            return [len(attr.floats)], TensorProto.FLOAT
        if "value_string" in node_attr_map:
            return [], TensorProto.STRING
        if "value_strings" in node_attr_map:
            attr = node_attr_map["value_strings"]
            return [len(attr.strings)], TensorProto.STRING
        return None, TensorProto.UNDEFINED

    @staticmethod
    def _handle_split(
        node: Any,
        spec: ShapeSpec,
        input_shapes: dict[str, list[int | None]],
        attrs: dict[str, Any],
        tensor_vals: dict[str, list[int]],
        node_attr_map: dict[str, Any],
        known_shapes: dict[str, list[int | None]],
    ) -> dict[str, list[int | None]] | None:
        """Compute shapes for all Split outputs."""
        first_in = node.input[0] if node.input else ""
        if first_in not in known_shapes:
            return None
        in_shape = known_shapes[first_in]
        axis = attrs.get("axis", 0)
        rank = len(in_shape)
        if axis < 0:
            axis += rank

        # Get split sizes
        split_sizes: list[int] | None = None
        if "split" in node_attr_map:
            split_sizes = list(_get_attribute_value(node_attr_map["split"]))
        elif "split_sizes" in tensor_vals:
            split_sizes = tensor_vals["split_sizes"]
        elif len(node.input) >= 2 and node.input[1]:
            split_name = node.input[1]
            if split_name in tensor_vals:
                split_sizes = tensor_vals.get(split_name)

        num_outputs = len(node.output)
        if split_sizes is None:
            # Equal split
            dim = in_shape[axis]
            if dim is not None and num_outputs > 0:
                base = dim // num_outputs
                remainder = dim % num_outputs
                split_sizes = [base + (1 if i < remainder else 0) for i in range(num_outputs)]
            else:
                return None

        result: dict[str, list[int | None]] = {}
        for i, onnx_out in enumerate(node.output):
            if onnx_out and i < len(split_sizes):
                out_shape = list(in_shape)
                out_shape[axis] = split_sizes[i]
                result[onnx_out] = out_shape
        return result

    @staticmethod
    def _handle_resize_inputs(
        node: Any,
        input_shapes: dict[str, list[int | None]],
        tensor_vals: dict[str, list[int]],
        known_shapes: dict[str, list[int | None]],
        known_tensor_values: dict[str, list[Any]],
    ) -> None:
        """Prepare Resize inputs (scales or sizes) for spec evaluation."""
        # Resize inputs: X, roi, scales, sizes
        input_name = node.input[0] if node.input else ""
        input_shape = known_shapes.get(input_name, [])
        axes_attr = next(
            (_get_attribute_value(attr) for attr in node.attribute if attr.name == "axes"),
            None,
        )
        if len(node.input) >= 3 and node.input[2]:
            scales_name = node.input[2]
            if scales_name in known_tensor_values:
                scales = list(known_tensor_values[scales_name])
                if axes_attr and input_shape and len(scales) != len(input_shape):
                    expanded = [1] * len(input_shape)
                    for axis, scale in zip(axes_attr, scales):
                        expanded[int(axis)] = scale
                    scales = expanded
                tensor_vals["scales"] = scales
        if len(node.input) >= 4 and node.input[3]:
            sizes_name = node.input[3]
            if sizes_name in known_tensor_values:
                sizes = [int(v) for v in known_tensor_values[sizes_name]]
                if axes_attr and input_shape and len(sizes) != len(input_shape):
                    expanded = list(input_shape)
                    for axis, size in zip(axes_attr, sizes):
                        expanded[int(axis)] = size
                    sizes = expanded
                tensor_vals["sizes"] = sizes
        # Ensure both keys exist
        tensor_vals.setdefault("scales", [])
        tensor_vals.setdefault("sizes", [])

    @staticmethod
    def _handle_upsample_inputs(
        node: Any,
        tensor_vals: dict[str, list[int]],
        known_shapes: dict[str, list[int | None]],
        known_tensor_values: dict[str, list[Any]],
    ) -> None:
        """Prepare Upsample inputs for spec evaluation."""
        if len(node.input) >= 2 and node.input[1]:
            scales_name = node.input[1]
            if scales_name in known_tensor_values:
                tensor_vals["scales"] = list(known_tensor_values[scales_name])
        tensor_vals.setdefault("scales", [])
        tensor_vals.setdefault("sizes", [])


# Module-level convenience function matching ``onnx.shape_inference.infer_shapes``.
_DEFAULT_ENGINE = None


def infer_shapes(model: ModelProto) -> ModelProto:
    """Infer shapes for *model* using OTSL specifications.

    Drop-in replacement for ``onnx.shape_inference.infer_shapes``.
    """
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = OtslNumericalShapeInferenceEngine()
    return _DEFAULT_ENGINE.infer_shapes(model)
