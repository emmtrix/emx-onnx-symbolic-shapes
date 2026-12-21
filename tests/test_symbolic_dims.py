"""Regression tests for symbolic (``dim_param``) and unknown dimensions.

These cases are not covered by the official ONNX backend suite, which only
uses concrete shapes.  Every test runs against both engines and, when
``OTSL_CPP_INFER`` names its binary, the C++ interpreter.  Where the sympy
engine keeps a dimension expression the numerical engine leaves
unknown, the expectation is written with :func:`_expr`.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pytest
from onnx import ModelProto, TensorProto, TypeProto, helper, numpy_helper

from otsl.embedding import embed_spec
from otsl.numerical_engine import (
    ConstraintViolation,
    OtslNumericalShapeInferenceEngine,
    UnknownDimNamer,
    _builtin_cast_values,
    _builtin_concat_values,
    _builtin_elementwise_values,
    _builtin_fill_values,
    _builtin_gather_values,
    _builtin_range_output_shape,
    _builtin_range_values,
    _builtin_slice_shape,
    _builtin_slice_values,
    _collect_dim_params,
    _execute_spec,
)
from otsl.numerical_engine import infer_shapes as numerical_infer_shapes
from otsl.parser import parse
from otsl.sympy_engine import OtslSympyShapeInferenceEngine
from otsl.sympy_engine import infer_shapes as sympy_infer_shapes
from tests.cpp_interpreter import BINARY_ENV, cpp_binary
from tests.cpp_interpreter import infer_shapes as cpp_infer_shapes

ENGINES = pytest.mark.parametrize(
    "infer_shapes",
    [
        pytest.param(numerical_infer_shapes, id="numerical"),
        pytest.param(sympy_infer_shapes, id="sympy"),
        pytest.param(
            cpp_infer_shapes,
            id="cpp",
            marks=pytest.mark.skipif(cpp_binary() is None, reason=f"{BINARY_ENV} is not set"),
        ),
    ],
)


def _model(
    nodes: list[Any],
    inputs: list[tuple[str, int, list[int | str] | None]],
    outputs: list[tuple[str, int]],
    opset: int = 21,
    initializers: dict[str, int | list[int]] | None = None,
) -> ModelProto:
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info(n, t, s) for n, t, s in inputs],
        [helper.make_tensor_value_info(n, t, None) for n, t in outputs],
        initializer=[
            numpy_helper.from_array(np.array(v, dtype=np.int64), name=n)
            for n, v in (initializers or {}).items()
        ],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])


def _output_shapes(model: ModelProto) -> dict[str, list[int | str] | None]:
    result: dict[str, list[int | str] | None] = {}
    for out in model.graph.output:
        tensor_type = out.type.tensor_type
        if not tensor_type.HasField("shape"):
            result[out.name] = None
            continue
        result[out.name] = [
            int(d.dim_value) if d.HasField("dim_value")
            else d.dim_param if d.HasField("dim_param")
            else "?"
            for d in tensor_type.shape.dim
        ]
    return result


F = TensorProto.FLOAT


def _expr(infer_shapes: Callable, text: str) -> str:
    """The dimension *text* for the sympy engine, unknown (``?``) otherwise."""
    return text if infer_shapes is sympy_infer_shapes else "?"


# ---------------------------------------------------------------------------
# Arithmetic on symbolic dimensions must never operate on Python strings
# ---------------------------------------------------------------------------


@ENGINES
def test_flatten_symbolic_dims_are_not_string_repeated(infer_shapes: Callable) -> None:
    model = _model(
        [helper.make_node("Flatten", ["x"], ["y"], axis=1)],
        [("x", F, ["N", 3, "H", 4])],
        [("y", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {"y": ["N", _expr(infer_shapes, "12*H")]}


@ENGINES
def test_flatten_keeps_single_symbolic_factor(infer_shapes: Callable) -> None:
    model = _model(
        [helper.make_node("Flatten", ["x"], ["y"], axis=1)],
        [("x", F, ["N", 1, "H", 1])],
        [("y", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {"y": ["N", "H"]}


@ENGINES
def test_flatten_zero_dim_dominates_symbolic(infer_shapes: Callable) -> None:
    model = _model(
        [helper.make_node("Flatten", ["x"], ["y"], axis=2)],
        [("x", F, ["N", 0, "H", 4])],
        [("y", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {"y": [0, _expr(infer_shapes, "4*H")]}


@ENGINES
def test_space_to_depth_symbolic_channels(infer_shapes: Callable) -> None:
    model = _model(
        [helper.make_node("SpaceToDepth", ["x"], ["y"], blocksize=2)],
        [("x", F, ["N", "C", 4, 6])],
        [("y", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {
        "y": ["N", _expr(infer_shapes, "4*C"), 2, 3]
    }


@ENGINES
def test_depth_to_space_symbolic_spatial(infer_shapes: Callable) -> None:
    model = _model(
        [helper.make_node("DepthToSpace", ["x"], ["y"], blocksize=2)],
        [("x", F, [1, 8, "H", 3])],
        [("y", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {
        "y": [1, 2, _expr(infer_shapes, "2*H"), 6]
    }


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("dim(X, 0) + 0", "N"),
        ("0 + dim(X, 0)", "N"),
        ("dim(X, 0) + 1", None),
        ("dim(X, 0) - 0", "N"),
        ("dim(X, 0) - dim(X, 0)", 0),
        ("dim(X, 0) * 1", "N"),
        ("dim(X, 0) * 0", 0),
        ("dim(X, 0) * 2", None),
        ("dim(X, 0) * dim(X, 1)", None),
        ("floordiv(dim(X, 0), 1)", "N"),
        ("floordiv(dim(X, 0), 2)", None),
        ("dim(X, 1) * 3", None),
        ("dim(X, 2) * 3", 12),
    ],
)
def test_symbolic_dim_arithmetic(expr: str, expected: Any) -> None:
    spec = parse(f"rules {{ inputs X; outputs Y; result Y.shape = [{expr}]; }}")
    shapes, _, _, _ = _execute_spec(spec, {"X": ["N", None, 4]}, {})
    assert shapes == {"Y": [expected]}


# ---------------------------------------------------------------------------
# Fresh ``?`` dimensions must be unique across the whole model
# ---------------------------------------------------------------------------


@ENGINES
def test_fresh_unknown_names_are_unique_across_nodes(infer_shapes: Callable) -> None:
    S = TensorProto.STRING
    model = _model(
        [
            helper.make_node("StringSplit", ["a"], ["s", "sn"]),
            helper.make_node("StringSplit", ["b"], ["t", "tn"]),
        ],
        [("a", S, [2]), ("b", S, [3])],
        [("s", S), ("t", S)],
    )
    assert _output_shapes(infer_shapes(model)) == {
        "s": [2, "unk__0"],
        "t": [3, "unk__1"],
    }


@ENGINES
def test_fresh_unknown_names_skip_existing_dim_params(infer_shapes: Callable) -> None:
    S = TensorProto.STRING
    model = _model(
        [helper.make_node("StringSplit", ["a"], ["s", "sn"])],
        [("a", S, ["unk__0"])],
        [("s", S)],
    )
    assert _output_shapes(infer_shapes(model)) == {"s": ["unk__0", "unk__1"]}


# ---------------------------------------------------------------------------
# Attention: optional head-count attributes
# ---------------------------------------------------------------------------


@ENGINES
def test_attention_4d_without_head_attributes(infer_shapes: Callable) -> None:
    model = _model(
        [helper.make_node("Attention", ["q", "k", "v"], ["y"])],
        [("q", F, [2, 4, 8, 16]), ("k", F, [2, 4, 6, 16]), ("v", F, [2, 4, 6, 32])],
        [("y", F)],
        opset=23,
    )
    assert _output_shapes(infer_shapes(model)) == {"y": [2, 4, 8, 32]}


@ENGINES
def test_attention_3d_uses_head_attributes(infer_shapes: Callable) -> None:
    model = _model(
        [helper.make_node("Attention", ["q", "k", "v"], ["y"], q_num_heads=4, kv_num_heads=2)],
        [("q", F, [2, 8, 64]), ("k", F, [2, 6, 64]), ("v", F, [2, 6, 96])],
        [("y", F)],
        opset=23,
    )
    assert _output_shapes(infer_shapes(model)) == {"y": [2, 8, 192]}


# ---------------------------------------------------------------------------
# Built-ins that compute dimensions from symbolic inputs
# ---------------------------------------------------------------------------


@ENGINES
@pytest.mark.parametrize(
    ("repeats", "expected"),
    [([2, 1], ["2*N", 3]), ([1, 2], ["N", 6]), ([0, 1], [0, 3])],
)
def test_tile_symbolic_dim(
    infer_shapes: Callable, repeats: list[int], expected: list[int | str]
) -> None:
    model = _model(
        [helper.make_node("Tile", ["x", "r"], ["y"])],
        [("x", F, ["N", 3])],
        [("y", F)],
        initializers={"r": repeats},
    )
    if expected[0] == "2*N":
        expected = [_expr(infer_shapes, "2*N"), 3]
    assert _output_shapes(infer_shapes(model)) == {"y": expected}


@ENGINES
def test_conv_symbolic_spatial_keeps_rank(infer_shapes: Callable) -> None:
    model = _model(
        [helper.make_node("Conv", ["x", "w"], ["y"], kernel_shape=[3, 3])],
        [("x", F, ["N", 3, "H", 32]), ("w", F, [8, 3, 3, 3])],
        [("y", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {
        "y": ["N", 8, _expr(infer_shapes, "H - 2"), 30]
    }


@ENGINES
def test_conv_symbolic_kernel_from_weight(infer_shapes: Callable) -> None:
    model = _model(
        [helper.make_node("Conv", ["x", "w"], ["y"])],
        [("x", F, [1, 3, 16, 16]), ("w", F, [8, 3, "K", 3])],
        [("y", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {
        "y": [1, 8, _expr(infer_shapes, "17 - K"), 14]
    }


@ENGINES
def test_max_pool_symbolic_spatial_keeps_rank(infer_shapes: Callable) -> None:
    model = _model(
        [helper.make_node("MaxPool", ["x"], ["y"], kernel_shape=[2, 2], strides=[2, 2])],
        [("x", F, ["N", 3, "H", 8])],
        [("y", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {
        "y": ["N", 3, _expr(infer_shapes, "floor(H/2)"), 4]
    }


@ENGINES
@pytest.mark.parametrize(("group", "c_out"), [(1, "C"), (2, "?")])
def test_conv_transpose_symbolic_dims(
    infer_shapes: Callable, group: int, c_out: str
) -> None:
    model = _model(
        [helper.make_node("ConvTranspose", ["x", "w"], ["y"], group=group)],
        [("x", F, [1, 4, "H", 5]), ("w", F, [4, "C", 3, 3])],
        [("y", F)],
    )
    if c_out == "?":
        c_out = _expr(infer_shapes, "2*C")
    assert _output_shapes(infer_shapes(model)) == {
        "y": [1, c_out, _expr(infer_shapes, "H + 2"), 7]
    }


@ENGINES
@pytest.mark.parametrize(
    ("in_shape", "target", "expected", "sympy_expected"),
    [
        (["N", 3], [0, 3], ["N", 3], None),
        (["N", 3, 4], [0, 12], ["N", 12], None),
        (["N", 3, 4], [0, -1], ["N", "?"], ["N", 12]),
        (["N", 3, 4], [-1, 4], ["?", 4], ["3*N", 4]),
        (["N", 1], [-1], ["N"], None),
        (["N", 0], [-1, 3], [0, 3], None),
    ],
)
def test_reshape_symbolic_input(
    infer_shapes: Callable,
    in_shape: list[int | str],
    target: list[int],
    expected: list[int | str],
    sympy_expected: list[int | str] | None,
) -> None:
    model = _model(
        [helper.make_node("Reshape", ["x", "s"], ["y"])],
        [("x", F, in_shape)],
        [("y", F)],
        initializers={"s": target},
    )
    if infer_shapes is sympy_infer_shapes and sympy_expected is not None:
        expected = sympy_expected
    assert _output_shapes(infer_shapes(model)) == {"y": expected}


@ENGINES
def test_concat_adds_symbolic_axis_sizes(infer_shapes: Callable) -> None:
    model = _model(
        [
            helper.make_node("Concat", ["a", "b"], ["y"], axis=1),
            helper.make_node("Concat", ["a"], ["z"], axis=1),
        ],
        [("a", F, ["N", "K"]), ("b", F, ["N", 3])],
        [("y", F), ("z", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {
        "y": ["N", _expr(infer_shapes, "K + 3")],
        "z": ["N", "K"],
    }


@ENGINES
@pytest.mark.parametrize(
    ("shapes", "expected"),
    [
        # The other axes have the same size in every input, so a known size
        # wins over a name, whichever input carries it.
        ([["N", 4], [3, 4]], [3, 8]),
        ([[3, 4], ["N", 4]], [3, 8]),
        ([["N", 4], ["M", 4], [3, 4]], [3, 12]),
        ([[None, 4], [3, 4]], [3, 8]),
        # An unknown dimension or a placeholder takes the name of a later
        # input.
        ([[None, 4], ["N", 4]], ["N", 8]),
        ([["unk__0", 4], ["N", 4]], ["N", 8]),
        ([["N", 4], ["unk__0", 4]], ["N", 8]),
        # Two names stay the first one.
        ([["N", 4], ["M", 4]], ["N", 8]),
    ],
)
def test_concat_takes_the_known_size_of_the_other_axes(
    infer_shapes: Callable,
    shapes: list[list[int | str | None]],
    expected: list[int | str],
) -> None:
    names = [f"x{i}" for i in range(len(shapes))]
    model = _model(
        [helper.make_node("Concat", names, ["y"], axis=1)],
        [(n, F, s) for n, s in zip(names, shapes)],
        [("y", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {"y": expected}


@ENGINES
def test_concat_rejects_different_known_sizes_after_a_name(
    infer_shapes: Callable,
) -> None:
    # 3 and 5 are compared even though the first input has a name there.
    model = _model(
        [helper.make_node("Concat", ["a", "b", "c"], ["y"], axis=1)],
        [("a", F, ["N", 4]), ("b", F, [3, 4]), ("c", F, [5, 4])],
        [("y", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {"y": None}


@ENGINES
@pytest.mark.parametrize(
    ("attrs", "expected", "sympy_expected"),
    [
        # SAME with stride 1 keeps the size, even without expressions.
        ({"auto_pad": "SAME_UPPER"}, "H", "H"),
        ({"auto_pad": "SAME_UPPER", "strides": [2, 2]}, "?", "floor(H/2 + 1/2)"),
        ({"auto_pad": "VALID", "strides": [2, 2]}, "?", "floor(H/2 - 1/2)"),
        ({"pads": [1, 1, 1, 1], "dilations": [2, 2]}, "?", "H - 2"),
    ],
)
def test_conv_symbolic_spatial_attributes(
    infer_shapes: Callable, attrs: dict, expected: str, sympy_expected: str
) -> None:
    model = _model(
        [helper.make_node("Conv", ["x", "w"], ["y"], kernel_shape=[3, 3], **attrs)],
        [("x", F, [1, 3, "H", "H"]), ("w", F, [8, 3, 3, 3])],
        [("y", F)],
    )
    if infer_shapes is sympy_infer_shapes:
        expected = sympy_expected
    assert _output_shapes(infer_shapes(model)) == {"y": [1, 8, expected, expected]}


@ENGINES
def test_max_pool_ceil_mode_with_a_symbolic_size(infer_shapes: Callable) -> None:
    # Whether the last window starts in the padding depends on H.
    model = _model(
        [helper.make_node(
            "MaxPool", ["x"], ["y"], kernel_shape=[3], strides=[2], ceil_mode=1,
        )],
        [("x", F, [1, 3, "H"])],
        [("y", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {"y": [1, 3, "?"]}


@ENGINES
@pytest.mark.parametrize(
    ("auto_pad", "expected"), [("SAME_UPPER", "2*H"), ("VALID", "2*H + 1")]
)
def test_conv_transpose_auto_pad_with_a_symbolic_size(
    infer_shapes: Callable, auto_pad: str, expected: str
) -> None:
    model = _model(
        [helper.make_node(
            "ConvTranspose", ["x", "w"], ["y"], auto_pad=auto_pad, strides=[2],
        )],
        [("x", F, [1, 4, "H"]), ("w", F, [4, 2, 3])],
        [("y", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {
        "y": [1, 2, _expr(infer_shapes, expected)]
    }


@ENGINES
def test_max_pool_ceil_mode_decided_for_a_symbolic_size(infer_shapes: Callable) -> None:
    # The last of the H windows starts at H - 1, never in the padding.
    model = _model(
        [helper.make_node(
            "MaxPool", ["x"], ["y"], kernel_shape=[1], strides=[1], ceil_mode=1,
        )],
        [("x", F, [1, 3, "H"])],
        [("y", F)],
    )
    expected = "H" if infer_shapes is sympy_infer_shapes else "?"
    assert _output_shapes(infer_shapes(model)) == {"y": [1, 3, expected]}


# ---------------------------------------------------------------------------
# Naming of fresh ``?`` dimensions: subgraphs and failed evaluations
# ---------------------------------------------------------------------------


def test_collect_dim_params_includes_subgraphs() -> None:
    branch = helper.make_graph(
        [helper.make_node("Identity", ["a"], ["o"])],
        "branch",
        [],
        [helper.make_tensor_value_info("o", F, ["unk__0"])],
    )
    model = _model(
        [helper.make_node("If", ["c"], ["r"], then_branch=branch, else_branch=branch)],
        [("c", TensorProto.BOOL, []), ("a", F, ["B"])],
        [("r", F)],
    )
    assert _collect_dim_params(model.graph) == {"B", "unk__0"}


def test_unknown_dim_namer_rollback_releases_names() -> None:
    namer = UnknownDimNamer({"unk__1"})
    assert namer() == "unk__0"
    mark = namer.checkpoint()
    assert namer() == "unk__2"
    namer.rollback(mark)
    assert namer() == "unk__2"
    assert namer() == "unk__3"


@pytest.mark.parametrize(
    "engine_cls",
    [
        OtslNumericalShapeInferenceEngine,
        OtslSympyShapeInferenceEngine,
    ],
    ids=["numerical", "sympy"],
)
def test_failed_spec_does_not_consume_unknown_names(engine_cls: type) -> None:
    engine = engine_cls()
    # A spec that draws a fresh ``?`` and then fails its constraint.
    engine._specs[""]["relu"] = parse(
        "rules { inputs X; outputs Y; let u = [?]; require 0 == 1; result Y.shape = u; }"
    )
    S = TensorProto.STRING
    model = _model(
        [
            helper.make_node("Relu", ["x"], ["xr"]),
            helper.make_node("StringSplit", ["a"], ["s", "sn"]),
        ],
        [("x", F, [2]), ("a", S, [2])],
        [("s", S)],
    )
    assert _output_shapes(engine.infer_shapes(model)) == {"s": [2, "unk__0"]}


@ENGINES
@pytest.mark.parametrize("op_type", ["Conv", "ConvInteger"])
def test_conv_family_without_optional_attributes(
    infer_shapes: Callable, op_type: str
) -> None:
    elem = F if op_type == "Conv" else TensorProto.UINT8
    model = _model(
        [helper.make_node(op_type, ["x", "w"], ["y"])],
        [("x", elem, [1, 3, 10, 12]), ("w", elem, [8, 3, 3, 5])],
        [("y", F if op_type == "Conv" else TensorProto.INT32)],
    )
    assert _output_shapes(infer_shapes(model)) == {"y": [1, 8, 8, 8]}


# ---------------------------------------------------------------------------
# Absent optional outputs and operators added with onnx 1.23
# ---------------------------------------------------------------------------


@ENGINES
def test_absent_optional_outputs_do_not_consume_unknown_names(
    infer_shapes: Callable,
) -> None:
    S = TensorProto.STRING
    model = _model(
        [
            helper.make_node("Unique", ["x"], ["u"]),
            helper.make_node("StringSplit", ["a"], ["s", "sn"]),
        ],
        [("x", F, [6]), ("a", S, [2])],
        [("u", F), ("s", S)],
    )
    assert _output_shapes(infer_shapes(model)) == {
        "u": ["unk__0"],
        "s": [2, "unk__1"],
    }


@ENGINES
def test_unique_with_axis_keeps_other_dims(infer_shapes: Callable) -> None:
    model = _model(
        [helper.make_node("Unique", ["x"], ["u", "i", "inv", "c"], axis=-1)],
        [("x", F, ["N", 3])],
        [("u", F), ("i", TensorProto.INT64), ("inv", TensorProto.INT64), ("c", TensorProto.INT64)],
    )
    # The unique count is one name shared by u, i and c; inv has one entry
    # per slice along the axis.
    assert _output_shapes(infer_shapes(model)) == {
        "u": ["N", "unk__0"],
        "i": ["unk__0"],
        "inv": [3],
        "c": ["unk__0"],
    }


@ENGINES
@pytest.mark.parametrize(
    ("x_shape", "inverse"),
    [([2, 3], [6]), (["N", 1], ["N"]), (["N", 3], ["?"]), (None, None)],
)
def test_unique_without_axis_flattens_x(
    infer_shapes: Callable, x_shape: list | None, inverse: list | None
) -> None:
    model = _model(
        [helper.make_node("Unique", ["x"], ["u", "i", "inv", "c"])],
        [("x", F, x_shape)],
        [("u", F), ("i", TensorProto.INT64), ("inv", TensorProto.INT64), ("c", TensorProto.INT64)],
    )
    if inverse == ["?"]:
        inverse = [_expr(infer_shapes, "3*N")]
    assert _output_shapes(infer_shapes(model)) == {
        "u": ["unk__0"],
        "i": ["unk__0"],
        "inv": inverse,
        "c": ["unk__0"],
    }


@ENGINES
def test_flex_attention_does_not_need_key_shape(infer_shapes: Callable) -> None:
    model = _model(
        [helper.make_node("FlexAttention", ["q", "k", "v"], ["y"], domain="ai.onnx.preview")],
        [("q", F, ["B", 4, 8, 16]), ("k", F, None), ("v", F, ["B", 4, 6, 32])],
        [("y", F)],
    )
    model.opset_import.append(helper.make_opsetid("ai.onnx.preview", 1))
    assert _output_shapes(infer_shapes(model)) == {"y": ["B", 4, 8, 32]}


@ENGINES
def test_linear_attention_symbolic_batch(infer_shapes: Callable) -> None:
    model = _model(
        [helper.make_node("LinearAttention", ["q", "k", "v"], ["o", "st"], q_num_heads=8, kv_num_heads=2)],
        [("q", F, ["B", "T", 64]), ("k", F, ["B", "T", 32]), ("v", F, ["B", "T", 16])],
        [("o", F), ("st", F)],
        opset=27,
    )
    assert _output_shapes(infer_shapes(model)) == {
        "o": ["B", "T", 64],
        "st": ["B", 2, 16, 8],
    }


@ENGINES
def test_causal_conv_with_state_symbolic_length(infer_shapes: Callable) -> None:
    model = _model(
        [helper.make_node("CausalConvWithState", ["x", "w"], ["y", "st"])],
        [("x", F, ["B", 4, "L"]), ("w", F, [4, 1, 3])],
        [("y", F), ("st", F)],
        opset=27,
    )
    assert _output_shapes(infer_shapes(model)) == {
        "y": ["B", 4, "L"],
        "st": ["B", 4, 2],
    }


@ENGINES
def test_linear_attention_rejects_ungrouped_heads(infer_shapes: Callable) -> None:
    model = _model(
        [helper.make_node("LinearAttention", ["q", "k", "v"], ["o", "st"], q_num_heads=6, kv_num_heads=4)],
        [("q", F, [2, 4, 48]), ("k", F, [2, 4, 32]), ("v", F, [2, 4, 32])],
        [("o", F), ("st", F)],
        opset=27,
    )
    assert _output_shapes(infer_shapes(model)) == {"o": None, "st": None}


@ENGINES
def test_untyped_graph_output_receives_inferred_type(infer_shapes: Callable) -> None:
    model = _model(
        [helper.make_node("Relu", ["x"], ["y"])],
        [("x", F, ["N", 3])],
        [],
    )
    model.graph.output.add().name = "y"
    out = infer_shapes(model).graph.output[0]
    assert out.type.tensor_type.elem_type == F
    assert _output_shapes(infer_shapes(model)) == {"y": ["N", 3]}


@ENGINES
def test_huge_whole_float_initializer_does_not_overflow(infer_shapes: Callable) -> None:
    model = _model(
        [helper.make_node("Add", ["x", "c"], ["y"])],
        [("x", TensorProto.DOUBLE, [2])],
        [("y", TensorProto.DOUBLE)],
    )
    model.graph.initializer.append(
        numpy_helper.from_array(np.array([1e30, 2.0]), name="c")
    )
    assert _output_shapes(infer_shapes(model)) == {"y": [2]}


# ---------------------------------------------------------------------------
# Operator rules corrected against the shape references
# ---------------------------------------------------------------------------


@ENGINES
def test_squeeze_without_axes_removes_unit_dims(infer_shapes: Callable) -> None:
    model = _model(
        [
            helper.make_node("Squeeze", ["x"], ["y"]),
            helper.make_node("Squeeze", ["s"], ["z"]),
        ],
        [("x", F, [1, 3, 1]), ("s", F, ["N", 1])],
        [("y", F), ("z", F)],
    )
    # A symbolic dim may be 1, so the rank of ``z`` is unknown.
    assert _output_shapes(infer_shapes(model)) == {"y": [3], "z": None}


@ENGINES
def test_squeeze_unsqueeze_axes_attribute_before_opset_13(infer_shapes: Callable) -> None:
    model = _model(
        [
            helper.make_node("Squeeze", ["x"], ["y"], axes=[1]),
            helper.make_node("Unsqueeze", ["x"], ["z"], axes=[0]),
        ],
        [("x", F, ["N", 1, 3])],
        [("y", F), ("z", F)],
        opset=11,
    )
    assert _output_shapes(infer_shapes(model)) == {"y": ["N", 3], "z": [1, "N", 1, 3]}


@ENGINES
@pytest.mark.parametrize("op_type", ["Sum", "Max", "Min", "Mean"])
def test_variadic_elementwise_broadcasts_all_inputs(
    infer_shapes: Callable, op_type: str
) -> None:
    model = _model(
        [helper.make_node(op_type, ["a", "b", "c"], ["y"])],
        [("a", F, ["N", 1]), ("b", F, [1, 4]), ("c", F, [4])],
        [("y", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {"y": ["N", 4]}


@ENGINES
def test_compress_with_axis_keeps_other_dims(infer_shapes: Callable) -> None:
    model = _model(
        [
            helper.make_node("Compress", ["x", "c"], ["y"], axis=-1),
            helper.make_node("Compress", ["x", "c"], ["z"]),
        ],
        [("x", F, ["N", 3]), ("c", TensorProto.BOOL, [3])],
        [("y", F), ("z", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {"y": ["N", "?"], "z": ["?"]}


@ENGINES
@pytest.mark.parametrize(
    ("equation", "shapes", "expected"),
    [
        ("i,i", [["N"], ["N"]], []),
        ("ij,jk", [["N", 3], [3, "M"]], ["N", "M"]),
        ("...ii->...i", [["B", 5, 5]], ["B", 5]),
        ("...ij,jk->...ik", [["B", 2, 3], [3, 4]], ["B", 2, 4]),
        ("...ij,...jk", [["B", 1, 2, 3], [7, 3, 4]], ["B", 7, 2, 4]),
    ],
)
def test_einsum_implicit_output_and_ellipsis(
    infer_shapes: Callable, equation: str, shapes: list, expected: list
) -> None:
    names = [f"x{i}" for i in range(len(shapes))]
    model = _model(
        [helper.make_node("Einsum", names, ["y"], equation=equation)],
        [(n, F, s) for n, s in zip(names, shapes)],
        [("y", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {"y": expected}


@ENGINES
def test_maxunpool_default_output_shape(infer_shapes: Callable) -> None:
    model = _model(
        [helper.make_node("MaxUnpool", ["x", "i"], ["y"], kernel_shape=[2, 2], strides=[2, 2], pads=[0, 1, 0, 1])],
        [("x", F, ["N", 1, 2, 3]), ("i", TensorProto.INT64, ["N", 1, 2, 3])],
        [("y", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {"y": ["N", 1, 4, 4]}


@ENGINES
@pytest.mark.parametrize(
    ("policy", "expected"),
    [("stretch", ["N", 3, 3, 3]), ("not_larger", ["N", 3, 2, 3]), ("not_smaller", ["N", 3, 3, 6])],
)
def test_resize_keep_aspect_ratio_policy(
    infer_shapes: Callable, policy: str, expected: list
) -> None:
    model = _model(
        [
            helper.make_node(
                "Resize", ["x", "", "", "sizes"], ["y"],
                axes=[2, 3], keep_aspect_ratio_policy=policy,
            )
        ],
        [("x", F, ["N", 3, 2, 4])],
        [("y", F)],
        initializers={"sizes": [3, 3]},
    )
    assert _output_shapes(infer_shapes(model)) == {"y": expected}


@ENGINES
@pytest.mark.parametrize(
    ("attrs", "extra", "x_shape", "expected"),
    [
        ({"inverse": 1, "onesided": 1}, {"axis": 1}, ["B", 6, 10, 2], ["B", 10, 10, 1]),
        ({"onesided": 1}, {"len": 8, "axis": -2}, ["B", 6, 10, 1], ["B", 6, 5, 2]),
        ({}, {"axis": 2}, ["B", 6, 10, 1], ["B", 6, 10, 2]),
    ],
)
def test_dft_axis_input_length_and_irfft(
    infer_shapes: Callable, attrs: dict, extra: dict, x_shape: list, expected: list
) -> None:
    inputs = ["x", "len" if "len" in extra else "", "axis"]
    model = _model(
        [helper.make_node("DFT", inputs, ["y"], **attrs)],
        [("x", F, x_shape)],
        [("y", F)],
        opset=20,
        initializers=extra,
    )
    assert _output_shapes(infer_shapes(model)) == {"y": expected}


@ENGINES
@pytest.mark.parametrize(
    ("node_inputs", "attrs", "inputs", "initializers", "expected"),
    [
        # The frame length comes from the frame_length input ...
        (["x", "step", "", "len"], {}, [], {"len": 16}, ["B", 15, 9, 2]),
        (["x", "step", "", "len"], {"onesided": 0}, [], {"len": 16}, ["B", 15, 16, 2]),
        # ... or from the window; a window length that is a name is not
        # compared with frame_length.
        (["x", "step", "w"], {}, [("w", F, [16])], {}, ["B", 15, 9, 2]),
        (["x", "step", "w", "len"], {}, [("w", F, ["W"])], {"len": 16}, ["B", 15, 9, 2]),
        # Without a frame length or frame step, the frames are unknown.
        (["x", "step"], {}, [], {}, ["B", "?", "?", 2]),
        (["x", "s", "", "len"], {}, [("s", TensorProto.INT64, [])], {"len": 16}, ["B", "?", 9, 2]),
        # Window and frame_length disagree, the frame length is not
        # positive, or a frame does not fit.
        (["x", "step", "w", "len"], {}, [("w", F, [10])], {"len": 16}, None),
        (["x", "step", "", "len"], {}, [], {"len": 0}, None),
        (["x", "step", "", "len"], {}, [], {"len": 256}, None),
    ],
)
def test_stft_frame_length_input_and_window(
    infer_shapes: Callable,
    node_inputs: list[str],
    attrs: dict,
    inputs: list,
    initializers: dict,
    expected: list | None,
) -> None:
    model = _model(
        [helper.make_node("STFT", node_inputs, ["y"], **attrs)],
        [("x", F, ["B", 128, 1]), *inputs],
        [("y", F)],
        opset=17,
        initializers={"step": 8, **initializers},
    )
    assert _output_shapes(infer_shapes(model)) == {"y": expected}


@ENGINES
def test_stft_named_frame_length_is_not_compared_with_the_window(
    infer_shapes: Callable,
) -> None:
    # frame_length holds the dimension name N, which may equal 16.
    model = _model(
        [
            helper.make_node("Shape", ["t"], ["len"]),
            helper.make_node("STFT", ["x", "step", "w", "len"], ["y"]),
        ],
        [("x", F, ["B", 128, 1]), ("w", F, [16]), ("t", F, ["N"])],
        [("y", F)],
        opset=17,
        initializers={"step": 8},
    )
    # floor((128 - N) / 8) + 1 frames, floor(N / 2) + 1 bins.
    assert _output_shapes(infer_shapes(model)) == {
        "y": [
            "B",
            _expr(infer_shapes, "floor(-N/8) + 17"),
            _expr(infer_shapes, "floor(N/2) + 1"),
            2,
        ]
    }


@ENGINES
def test_provided_inputs_with_unknown_values_are_not_treated_as_absent(
    infer_shapes: Callable,
) -> None:
    # ``ax`` is computed at runtime: its contents are unknown to inference.
    model = _model(
        [
            helper.make_node("Shape", ["x"], ["s"]),
            helper.make_node("Slice", ["s", "st", "en"], ["ax"]),
            helper.make_node("Squeeze", ["x", "ax"], ["sq"]),
            helper.make_node("Unsqueeze", ["x", "ax"], ["usq"]),
            helper.make_node("MaxUnpool", ["p", "pi", "ax"], ["up"], kernel_shape=[2, 2]),
            helper.make_node("DFT", ["d", "", "ax"], ["dft"]),
        ],
        [
            ("x", F, [1, 3, 1, 4]),
            ("st", TensorProto.INT64, [1]),
            ("en", TensorProto.INT64, [1]),
            ("p", F, [1, 3, 1, 4]),
            ("pi", TensorProto.INT64, [1, 3, 1, 4]),
            ("d", F, ["B", 8, 2]),
        ],
        [("sq", F), ("usq", F), ("up", F), ("dft", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {
        "sq": None,
        "usq": None,
        "up": None,
        "dft": ["?", "?", 2],
    }


@ENGINES
def test_variadic_input_with_unknown_shape_is_not_a_scalar(infer_shapes: Callable) -> None:
    model = _model(
        [helper.make_node("Sum", ["a", "b"], ["y"])],
        [("a", F, [1, 3]), ("b", F, None)],
        [("y", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {"y": None}


@ENGINES
def test_einsum_rejects_conflicting_label_sizes(infer_shapes: Callable) -> None:
    model = _model(
        [
            helper.make_node("Einsum", ["a", "b"], ["y"], equation="ij,jk->ik"),
            helper.make_node("Einsum", ["c", "b"], ["z"], equation="ij,jk->ik"),
        ],
        [("a", F, [2, 3]), ("b", F, [5, 4]), ("c", F, [2, 1])],
        [("y", F), ("z", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {"y": None, "z": [2, 4]}


@ENGINES
def test_resize_scales_keep_symbolic_dims_with_unit_scale(infer_shapes: Callable) -> None:
    model = _model(
        [helper.make_node("Resize", ["x", "", "scales"], ["y"])],
        [("x", F, ["N", 3, 4, 4])],
        [("y", F)],
    )
    model.graph.initializer.append(
        numpy_helper.from_array(np.array([1.0, 1.0, 2.0, 0.5], dtype=np.float32), name="scales")
    )
    assert _output_shapes(infer_shapes(model)) == {"y": ["N", 3, 8, 2]}


@ENGINES
def test_resize_whole_scale_multiplies_a_symbolic_dim(infer_shapes: Callable) -> None:
    model = _model(
        [helper.make_node("Resize", ["x", "", "scales"], ["y"])],
        [("x", F, ["N", 3, "H", "W"])],
        [("y", F)],
    )
    model.graph.initializer.append(
        numpy_helper.from_array(np.array([1.0, 1.0, 2.0, 0.5], dtype=np.float32), name="scales")
    )
    assert _output_shapes(infer_shapes(model)) == {
        "y": ["N", 3, _expr(infer_shapes, "2*H"), "?"]
    }


# ---------------------------------------------------------------------------
# Provided shape-carrying inputs with unknown contents and value propagation
# ---------------------------------------------------------------------------


@ENGINES
def test_unknown_shape_input_contents_keep_their_length(infer_shapes: Callable) -> None:
    # ``t``, ``a``, ``p``, ``k`` and ``lim`` are graph inputs: their static
    # shapes are known, their contents are not.
    model = _model(
        [
            helper.make_node("Expand", ["x", "t"], ["ex"]),
            helper.make_node("ConstantOfShape", ["t"], ["cs"]),
            helper.make_node("Reshape", ["y", "t"], ["rs"]),
            helper.make_node("Tile", ["x", "t"], ["tl"]),
            helper.make_node("Slice", ["x", "a", "a", "one"], ["sl"]),
            helper.make_node("Slice", ["x", "a", "a"], ["sl0"]),
            helper.make_node("ReduceSum", ["x", "a"], ["rk"], keepdims=1),
            helper.make_node("ReduceSum", ["x", "a"], ["rd"], keepdims=0),
            helper.make_node("Pad", ["x", "p"], ["pd"]),
            helper.make_node("TopK", ["x", "k"], ["tv", "ti"]),
            helper.make_node("Range", ["zero", "lim", "one_s"], ["rg"]),
            helper.make_node("Reshape", ["y", "u"], ["ru"]),
        ],
        [
            ("x", F, [2, 1, 4]),
            ("y", F, [24]),
            ("t", TensorProto.INT64, [3]),
            ("a", TensorProto.INT64, [1]),
            ("p", TensorProto.INT64, [6]),
            ("k", TensorProto.INT64, [1]),
            ("lim", TensorProto.INT64, []),
            ("u", TensorProto.INT64, None),
        ],
        [
            ("ex", F), ("cs", F), ("rs", F), ("tl", F), ("sl", F), ("sl0", F),
            ("rk", F), ("rd", F), ("pd", F), ("tv", F), ("rg", TensorProto.INT64),
            ("ru", F),
        ],
        initializers={"one": [1], "zero": 0, "one_s": 1},
    )
    assert _output_shapes(infer_shapes(model)) == {
        # A known dimension other than 1 wins the broadcast.
        "ex": [2, "?", 4],
        "cs": ["?", "?", "?"],
        "rs": ["?", "?", "?"],
        "tl": ["?", "?", "?"],
        "sl": [2, "?", 4],
        # Without ``axes`` only the first ``len(starts)`` axes are sliced.
        "sl0": ["?", 1, 4],
        # Unknown axes: dimensions of size 1 stay 1 under keepdims ...
        "rk": ["?", 1, "?"],
        # ... and without keepdims the rank is unknown.
        "rd": None,
        "pd": ["?", "?", "?"],
        "tv": [2, 1, "?"],
        "rg": ["?"],
        # Unknown static shape: not even the target rank is known.
        "ru": None,
    }


@ENGINES
def test_values_propagate_through_logic_and_comparison_ops(infer_shapes: Callable) -> None:
    # The grouped-query attention pattern: a shape computed from Shape, Mod,
    # Equal, Not and Where feeds Expand.
    model = _model(
        [
            helper.make_node("Shape", ["x"], ["s"]),
            helper.make_node("Mod", ["s", "four"], ["m"]),
            helper.make_node("Equal", ["m", "two"], ["e"]),
            helper.make_node("Not", ["e"], ["n"]),
            helper.make_node("Where", ["n", "one", "s"], ["w"]),
            helper.make_node("Expand", ["z", "w"], ["out"]),
            helper.make_node("Neg", ["minus2"], ["neg"]),
            helper.make_node("ConstantOfShape", ["neg"], ["cs"]),
        ],
        [("x", F, [2, 6]), ("z", F, [1])],
        [("out", F), ("cs", F)],
        initializers={"four": [4], "two": [2], "one": [1], "minus2": [-2]},
    )
    assert _output_shapes(infer_shapes(model)) == {"out": [2, 6], "cs": [2]}


@ENGINES
def test_range_values_drive_reduce_axes(infer_shapes: Callable) -> None:
    # The RMSNormalization pattern: reduce over Range(axis, rank, 1).
    model = _model(
        [
            helper.make_node("Shape", ["x"], ["s"]),
            helper.make_node("Size", ["s"], ["rank"]),
            helper.make_node("Range", ["one", "rank", "one"], ["axes"]),
            helper.make_node("ReduceMean", ["x", "axes"], ["y"]),
        ],
        [("x", F, [2, 3, 4, 5])],
        [("y", F)],
        initializers={"one": 1},
    )
    assert _output_shapes(infer_shapes(model)) == {"y": [2, 1, 1, 1]}


@ENGINES
def test_shape_value_arithmetic_keeps_symbolic_dims_intact(infer_shapes: Callable) -> None:
    # ``Shape(x) * 2`` must not turn the symbolic ``N`` into ``"NN"``.
    model = _model(
        [
            helper.make_node("Shape", ["x"], ["s"]),
            helper.make_node("Mul", ["s", "two"], ["m"]),
            helper.make_node("Reshape", ["y", "m"], ["r"]),
        ],
        [("x", F, ["N", 3]), ("y", F, ["M"])],
        [("r", F)],
        initializers={"two": [2]},
    )
    assert _output_shapes(infer_shapes(model)) == {"r": [_expr(infer_shapes, "2*N"), 6]}


@ENGINES
def test_broadcast_known_dim_wins_against_symbolic(infer_shapes: Callable) -> None:
    model = _model(
        [helper.make_node("Add", ["a", "b"], ["c"])],
        [("a", F, ["N", 3, "K"]), ("b", F, [4, 1, 1])],
        [("c", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {"c": [4, 3, "K"]}


@pytest.mark.parametrize(
    ("op", "values", "shapes", "expected"),
    [
        ("mod", [[-7, 7], [3]], [[2], [1]], [2, 1]),
        ("fmod", [[-7, 7], [3]], [[2], [1]], [-1, 1]),
        ("mod", [[-7.5], [2.0]], [[], []], [0.5]),
        # Broadcast by shape, not by flat length: [2, 1] x [1, 2] -> [2, 2].
        ("where", [[1, 0], [10, 20], [0]], [[2, 1], [1, 2], []], [10, 20, 0, 0]),
        ("equal", [[np.int64(3)], [3]], [[1], [1]], [True]),
        ("and", [[True, False], [True]], [[2], [1]], [True, False]),
        ("neg", [[np.int64(-2)]], [[1]], [2]),
        # Unknown cases never raise.
        ("neg", [None], [[1]], None),
        ("neg", [["N"]], [[1]], None),
        ("neg", [[None]], [[1]], None),
        ("neg", [[1]], [["N"]], None),
        ("neg", [[1, 2]], [[3]], None),
        ("mod", [[1], [0]], [[1], [1]], None),
        ("mod", [[np.int64(1)], [np.int64(0)]], [[1], [1]], None),
        ("neg", [list(range(65))], [[65]], None),
        ("equal", [[1, 2], [1, 2, 3]], [[2], [3]], None),
        # Arithmetic; integer div truncates toward zero.
        ("add", [[1, 2], [10]], [[2], [1]], [11, 12]),
        ("sub", [[1, 2], [10]], [[2], [1]], [-9, -8]),
        ("mul", [[3], [2.5]], [[1], [1]], [7.5]),
        ("div", [[-7, 7], [2]], [[2], [1]], [-3, 3]),
        ("div", [[7.0], [2]], [[1], [1]], [3.5]),
        ("div", [[1], [0]], [[1], [1]], None),
        ("max", [[1, 5], [3], [4, 0]], [[2], [1], [2]], [4, 5]),
        ("min", [[1, 5], [3]], [[2], [1]], [1, 3]),
        # Dimension arithmetic on names and unknown elements.
        ("add", [["N", None, 2], [0]], [[3], [1]], ["N", None, 2]),
        ("sub", [["N"], ["N"]], [[1], [1]], [0]),
        ("mul", [["N", 3], [1]], [[2], [1]], ["N", 3]),
        ("add", [["N"], [1.5]], [[1], [1]], None),
        ("max", [["N"], [1]], [[1], [1]], None),
        ("div", [[None], [1]], [[1], [1]], None),
    ],
)
def test_elementwise_values_builtin(
    op: str, values: list, shapes: list, expected: list | None
) -> None:
    assert _builtin_elementwise_values([op, values, shapes]) == expected


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([[0], [5], [2]], [0, 2, 4]),
        ([[np.int64(3)], [0], [-1]], [3, 2, 1]),
        ([[0], [5], [0]], None),
        ([None, [5], [1]], None),
        ([[0], ["N"], [1]], None),
        ([[0], [65], [1]], None),
    ],
)
def test_range_values_builtin(args: list, expected: list | None) -> None:
    assert _builtin_range_values(args) == expected


@pytest.mark.parametrize(
    ("value", "to", "expected"),
    [
        ([1.9, -1.9, True], TensorProto.INT64, [1, -1, 1]),
        ([300], TensorProto.UINT8, None),
        ([-1], TensorProto.UINT32, None),
        ([2, "N", None], TensorProto.INT32, [2, "N", None]),
        ([2, "N"], TensorProto.FLOAT, [2.0, "N"]),
        ([0, 2.5, "N"], TensorProto.BOOL, [False, True, None]),
        ([float("inf")], TensorProto.INT64, None),
        ([1], TensorProto.FLOAT16, None),
        ([1], TensorProto.STRING, None),
        (None, TensorProto.INT64, None),
    ],
)
def test_cast_values_builtin(value: list | None, to: int, expected: list | None) -> None:
    assert _builtin_cast_values([value, to]) == expected


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([[2, 3], 7], [7] * 6),
        ([[], 0], [0]),
        ([[0, 4], 1], []),
        ([[2, "N"], 0], None),
        ([[65], 0], None),
        ([[-1], 0], None),
    ],
)
def test_fill_values_builtin(args: list, expected: list | None) -> None:
    assert _builtin_fill_values(args) == expected


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        # A shape value: pick dimensions, names move along.
        ([["N", 3, 4], [3], [0, -1], 0], ["N", 4]),
        ([[1, 2, 3, 4, 5, 6], [2, 3], [2, 0], 1], [3, 1, 6, 4]),
        ([[1, 2, 3, 4, 5, 6], [2, 3], [1], -2], [4, 5, 6]),
        ([[1, 2, 3], [3], [3], 0], None),
        ([[1, 2, 3], [3], ["N"], 0], None),
        ([[1, 2, 3], [3], [0], 1], None),
        ([[1, 2, 3], ["K"], [0], 0], None),
        ([None, [3], [0], 0], None),
    ],
)
def test_gather_values_builtin(args: list, expected: list | None) -> None:
    assert _builtin_gather_values(args) == expected


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([["N", 3, 4], [3], [1], [2**63 - 1], [0], [1]], [3, 4]),
        ([[1, 2, 3, 4], [4], [-1], [-5], [0], [-1]], [4, 3, 2, 1]),
        ([[1, 2, 3, 4, 5, 6], [2, 3], [0, 1], [1, 3], [0, 1], [1, 1]], [2, 3]),
        ([[1, 2, 3, 4, 5, 6], [2, 3], [0], [3], [-1], [2]], [1, 3, 4, 6]),
        ([[1, 2, 3], [3], [0], [3], [0], [0]], None),
        ([[1, 2, 3], [3], [0, 0], [3, 3], [0, 0], [1, 1]], None),
        ([[1, 2, 3], [3], [None], [3], [0], [1]], None),
        ([[1, 2, 3], [3], [0], [3], [1], [1]], None),
    ],
)
def test_slice_values_builtin(args: list, expected: list | None) -> None:
    assert _builtin_slice_values(args) == expected


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([[["N"], [3, 4]], [[1], [2]], 0], ["N", 3, 4]),
        ([[[1, 2], [3]], [[2, 1], [1, 1]], 0], [1, 2, 3]),
        ([[[1, 2], [3]], [[1, 2], [1, 1]], -1], [1, 2, 3]),
        ([[[1, 2, 3, 4], [5, 6]], [[2, 2], [2, 1]], 1], [1, 2, 5, 3, 4, 6]),
        ([[[1], None], [[1], [1]], 0], None),
        ([[[1], [2]], [[1], [1]], 1], None),
        ([[[1], [2]], [[1], [1, 1]], 0], None),
        # The dimensions other than the axis must agree.
        ([[[1, 2], [3]], [[2, 1], [1, 1]], 1], None),
    ],
)
def test_concat_values_builtin(args: list, expected: list | None) -> None:
    assert _builtin_concat_values(args) == expected


@ENGINES
def test_value_operators_drive_reshape(infer_shapes: Callable) -> None:
    # Shape arithmetic through Gather, Cast, Max, Concat, Slice and
    # ConstantOfShape decides the target shape of a Reshape.
    model = _model(
        [
            helper.make_node("Shape", ["x"], ["s"]),
            helper.make_node("Gather", ["s", "zero"], ["n"], axis=0),
            helper.make_node("Cast", ["n"], ["n32"], to=TensorProto.INT32),
            helper.make_node("Cast", ["n32"], ["n64"], to=TensorProto.INT64),
            helper.make_node("Slice", ["s", "one", "big"], ["tail"]),
            helper.make_node("Max", ["tail", "three", "two"], ["m"]),
            helper.make_node("Concat", ["n64", "m"], ["target"], axis=0),
            helper.make_node("Reshape", ["y", "target"], ["r"]),
            helper.make_node("ConstantOfShape", ["m"], ["c"], value=numpy_helper.from_array(np.array([1], np.int64))),
            helper.make_node("Shape", ["c"], ["cs"]),
            helper.make_node("Reshape", ["z", "cs"], ["r2"]),
        ],
        [("x", F, ["N", 2, 5]), ("y", F, ["N", 15]), ("z", F, [15])],
        [("r", F), ("r2", F)],
        initializers={"zero": [0], "one": [1], "big": [2**62], "three": [3], "two": [2]},
    )
    assert _output_shapes(infer_shapes(model)) == {"r": ["N", 3, 5], "r2": [3, 5]}


@ENGINES
@pytest.mark.parametrize(
    ("op", "attrs", "a", "b", "expected"),
    [
        ("Abs", {}, [-3], None, [3]),
        ("Or", {}, [0], [1], None),
        ("Xor", {}, [1], [1], None),
        ("Less", {}, [2], [3], None),
        ("LessOrEqual", {}, [3], [3], None),
        ("Greater", {}, [3], [2], None),
        ("GreaterOrEqual", {}, [2], [3], None),
        ("Mod", {}, [-7], [3], [2]),
        ("Mod", {"fmod": 1}, [-7], [3], [1]),
        ("Div", {}, [-7], [2], [3]),
    ],
)
def test_value_rules_feed_shape_inputs(
    infer_shapes: Callable, op: str, attrs: dict, a: list, b: list | None, expected: list | None
) -> None:
    # The value of ``op`` becomes the target shape of ConstantOfShape.  Logic
    # and comparison results (booleans) select a target through Where.
    inputs = ["a"] if b is None else ["a", "b"]
    nodes = [helper.make_node(op, inputs, ["v"], **attrs)]
    if expected is None:
        nodes.append(helper.make_node("Where", ["v", "t", "f"], ["w"]))
        target = "w"
    else:
        nodes.append(helper.make_node("Abs", ["v"], ["w"]))
        target = "w"
    nodes.append(helper.make_node("ConstantOfShape", [target], ["out"]))
    model = _model(
        nodes,
        [],
        [("out", F)],
        initializers={"a": a, "b": b or [0], "t": [5], "f": [7]},
    )
    if expected is None:
        truth = {
            "Or": True, "Xor": False, "Less": True, "LessOrEqual": True,
            "Greater": True, "GreaterOrEqual": False,
        }[op]
        expected_shape = [5] if truth else [7]
    else:
        expected_shape = [abs(v) for v in expected]
    assert _output_shapes(infer_shapes(model)) == {"out": expected_shape}


# ---------------------------------------------------------------------------
# Loop scan outputs stack one body output per iteration
# ---------------------------------------------------------------------------


def _loop_model(
    trip_count: int | None,
    cond: bool | None,
    cond_present: bool = True,
    scan_shape: list[int | str] | None = None,
) -> ModelProto:
    """Loop with one carried value ``y`` (``[N]``) and two scan outputs.

    *trip_count* / *cond*: an initializer value, or ``None`` for a graph input
    whose value is unknown. ``cond_present=False`` omits the cond input.
    """
    b = TensorProto.BOOL
    body = helper.make_graph(
        [
            helper.make_node("Identity", ["cond_in"], ["cond_out"]),
            helper.make_node("Identity", ["y_in"], ["y_out"]),
            helper.make_node("Identity", ["s_in"], ["scan_a"]),
            helper.make_node("Identity", ["s_in"], ["scan_b"]),
        ],
        "body",
        [
            helper.make_tensor_value_info("i", TensorProto.INT64, []),
            helper.make_tensor_value_info("cond_in", b, []),
            helper.make_tensor_value_info("y_in", F, ["N"]),
        ],
        [
            helper.make_tensor_value_info("cond_out", b, []),
            helper.make_tensor_value_info("y_out", F, ["N"]),
            helper.make_tensor_value_info("scan_a", F, scan_shape),
            helper.make_tensor_value_info("scan_b", F, scan_shape),
        ],
    )
    # ``s_in`` is an outer-scope value the body reads.
    inputs = [
        helper.make_tensor_value_info("y", F, ["N"]),
        helper.make_tensor_value_info("s_in", F, scan_shape),
    ]
    initializers = []
    if trip_count is None:
        inputs.append(helper.make_tensor_value_info("M", TensorProto.INT64, []))
    else:
        initializers.append(numpy_helper.from_array(np.array(trip_count, np.int64), "M"))
    if cond_present and cond is None:
        inputs.append(helper.make_tensor_value_info("c", b, []))
    elif cond_present:
        initializers.append(numpy_helper.from_array(np.array(cond), "c"))
    loop = helper.make_node(
        "Loop", ["M", "c" if cond_present else "", "y"], ["y_final", "a", "b"], body=body
    )
    graph = helper.make_graph(
        [loop],
        "g",
        inputs,
        [helper.make_tensor_value_info(n, F, None) for n in ("y_final", "a", "b")],
        initializer=initializers,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])


@ENGINES
@pytest.mark.parametrize(
    ("trip_count", "cond", "cond_present", "iterations"),
    [
        (5, None, False, 5),  # for loop: M known, cond input absent
        (0, None, True, 0),  # the loop cannot start
        (-3, None, True, 0),
        (5, False, True, 0),  # initial cond false
        (5, None, True, "?"),  # the body condition may stop the loop early
        (None, True, True, "?"),
        (None, None, False, "?"),
    ],
)
def test_loop_scan_outputs_prepend_iteration_count(
    infer_shapes: Callable,
    trip_count: int | None,
    cond: bool | None,
    cond_present: bool,
    iterations: int | str,
) -> None:
    model = infer_shapes(_loop_model(trip_count, cond, cond_present, ["N", 3]))
    shapes = _output_shapes(model)
    assert shapes["y_final"] == ["N"]
    if iterations == "?":
        # A fresh name, shared by all scan outputs of the same Loop.
        first = shapes["a"][0]
        assert first.startswith("unk__")
        assert shapes["a"] == shapes["b"] == [first, "N", 3]
    else:
        assert shapes["a"] == shapes["b"] == [iterations, "N", 3]


@ENGINES
def test_loop_scan_output_without_rank_stays_unshaped(infer_shapes: Callable) -> None:
    model = infer_shapes(_loop_model(5, None, False, None))
    shapes = _output_shapes(model)
    assert shapes["a"] is None and shapes["b"] is None


@ENGINES
@pytest.mark.parametrize("cond_present", [False, True])
def test_loop_symbolic_trip_count(infer_shapes: Callable, cond_present: bool) -> None:
    # M = Shape(x)[0] = "T": a for loop runs T times; with a cond input the
    # count stays unknown. Either way the carried output is still inferred.
    model = _loop_model(5, None, cond_present, ["N", 3])
    graph = model.graph
    del graph.initializer[0]  # M
    graph.input.append(helper.make_tensor_value_info("x", F, ["T", 2]))
    graph.initializer.append(numpy_helper.from_array(np.array(0, np.int64), "zero"))
    graph.node.insert(0, helper.make_node("Shape", ["x"], ["sx"]))
    graph.node.insert(1, helper.make_node("Gather", ["sx", "zero"], ["M"]))
    shapes = _output_shapes(infer_shapes(model))
    assert shapes["y_final"] == ["N"]
    first = shapes["a"][0]
    if cond_present:
        assert first.startswith("unk__")
    else:
        assert first == "T"
    assert shapes["a"] == shapes["b"] == [first, "N", 3]


# ---------------------------------------------------------------------------
# Scan: states keep their type, scan outputs gain the sequence axis
# ---------------------------------------------------------------------------


def _scan_model(
    opset: int,
    state_shape: list[int | str],
    scan_shapes: list[list[int | str] | None],
    body_scan_shape: list[int | str] | None,
    **attrs: Any,
) -> ModelProto:
    """Scan with one state ``s`` and one scan output ``z`` (body: Identity).

    *scan_shapes* are the outer scan inputs; for opset 8 the shapes include
    the batch axis and a ``sequence_lens`` input is left out ("").
    """
    body_state = state_shape[1:] if opset == 8 else state_shape
    body = helper.make_graph(
        [
            helper.make_node("Identity", ["s_in"], ["s_out"]),
            helper.make_node("Identity", ["s_in"], ["z_out"]),
        ],
        "body",
        [helper.make_tensor_value_info("s_in", F, body_state)]
        + [helper.make_tensor_value_info(f"x{j}_in", F, None) for j in range(len(scan_shapes))],
        [
            helper.make_tensor_value_info("s_out", F, body_state),
            helper.make_tensor_value_info("z_out", F, body_scan_shape),
        ],
    )
    scan_names = [f"x{j}" for j in range(len(scan_shapes))]
    node = helper.make_node(
        "Scan",
        ([attrs.pop("sequence_lens", "")] if opset == 8 else []) + ["s"] + scan_names,
        ["s_final", "z"],
        body=body,
        num_scan_inputs=len(scan_shapes),
        **attrs,
    )
    extra_inputs = (
        [helper.make_tensor_value_info(node.input[0], TensorProto.INT32, [state_shape[0]])]
        if opset == 8 and node.input[0]
        else []
    )
    graph = helper.make_graph(
        [node],
        "g",
        extra_inputs
        + [helper.make_tensor_value_info("s", F, state_shape)]
        + [helper.make_tensor_value_info(n, F, sh) for n, sh in zip(scan_names, scan_shapes)],
        [helper.make_tensor_value_info(n, F, None) for n in ("s_final", "z")],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])


@ENGINES
@pytest.mark.parametrize(
    ("scan_shapes", "attrs", "expected_z"),
    [
        ([["T", 4]], {}, ["T", "N", 2]),
        ([[4, "T"]], {"scan_input_axes": [1]}, ["T", "N", 2]),
        ([[4, "T"]], {"scan_input_axes": [-1]}, ["T", "N", 2]),
        ([["T", 4]], {"scan_output_axes": [2]}, ["N", 2, "T"]),
        ([["T", 4]], {"scan_output_axes": [-1]}, ["N", 2, "T"]),
        # A known length from any scan input wins over a name or an unknown.
        ([None, ["T", 4], [7, 1]], {}, [7, "N", 2]),
        ([None], {}, ["?", "N", 2]),
    ],
)
def test_scan_outputs_insert_the_sequence_length(
    infer_shapes: Callable,
    scan_shapes: list,
    attrs: dict,
    expected_z: list,
) -> None:
    model = _scan_model(16, ["N", 2], scan_shapes, ["N", 2], **attrs)
    shapes = _output_shapes(infer_shapes(model))
    assert shapes == {"s_final": ["N", 2], "z": expected_z}


@ENGINES
@pytest.mark.parametrize("sequence_lens", ["", "lens"])
def test_scan8_keeps_the_batch_axis(infer_shapes: Callable, sequence_lens: str) -> None:
    model = _scan_model(8, ["B", "N"], [["B", "T", 4]], ["N"], sequence_lens=sequence_lens)
    shapes = _output_shapes(infer_shapes(model))
    assert shapes == {"s_final": ["B", "N"], "z": ["B", "T", "N"]}


@ENGINES
def test_scan_output_without_rank_stays_unshaped(infer_shapes: Callable) -> None:
    # The undeclared body output comes from an operator without a spec, so
    # body inference cannot give it a rank either.
    model = _scan_model(16, ["N"], [["T", 4]], None)
    body = model.graph.node[0].attribute[0].g
    body.node[1].op_type = "Opaque"
    body.node[1].domain = "test.custom"
    model.opset_import.append(helper.make_opsetid("test.custom", 1))
    shapes = _output_shapes(infer_shapes(model))
    assert shapes == {"s_final": ["N"], "z": None}


@ENGINES
def test_scan_rejects_conflicting_sequence_lengths(infer_shapes: Callable) -> None:
    model = _scan_model(16, ["N"], [[5, 4], [7, 4]], ["N"])
    assert _output_shapes(infer_shapes(model)) == {"s_final": None, "z": None}


# ---------------------------------------------------------------------------
# Named dimensions that travel through shape values
#
# Models from emx-onnx-cgen (tests/test_dim_param_shapes.py), each the
# smallest graph of one Qwen2.5 decoder pattern in which ONNX shape inference
# loses an interface dim_param such as ``n + 1``.
# ---------------------------------------------------------------------------


def _i64(name: str, value: Any) -> Any:
    return numpy_helper.from_array(np.array(value, dtype=np.int64), name)


def _dim_param_model(nodes: list, inputs: list, initializers: list) -> ModelProto:
    graph = helper.make_graph(
        nodes, "g", inputs, [helper.make_tensor_value_info("y", F, None)], initializers
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])


def _range_over_mask_length_model() -> ModelProto:
    """``Range(0, Shape(mask)[0], 1)``: the causal-mask positions."""
    return _dim_param_model(
        [
            helper.make_node("Shape", ["mask"], ["mask_shape"]),
            helper.make_node("Gather", ["mask_shape", "zero"], ["length"], axis=0),
            helper.make_node("Range", ["zero", "length", "one"], ["positions"]),
            helper.make_node("Cast", ["positions"], ["positions_f"], to=F),
            helper.make_node("Add", ["x", "positions_f"], ["y"]),
        ],
        [
            helper.make_tensor_value_info("mask", TensorProto.INT64, ["n + 1"]),
            helper.make_tensor_value_info("x", F, ["n + 1"]),
        ],
        [_i64("zero", 0), _i64("one", 1)],
    )


def _slice_to_shape_value_model() -> ModelProto:
    """``x[:, :Shape(x)[1]]`` followed by a Where (attention mask)."""
    return _dim_param_model(
        [
            helper.make_node("Shape", ["x"], ["x_shape"]),
            helper.make_node("Gather", ["x_shape", "axis_index"], ["length"], axis=0),
            helper.make_node("Unsqueeze", ["length", "starts"], ["ends"]),
            helper.make_node("Slice", ["x", "starts", "ends", "axes"], ["sliced"]),
            helper.make_node("Greater", ["sliced", "zero_f"], ["positive"]),
            helper.make_node("Where", ["positive", "sliced", "zero_f"], ["y"]),
        ],
        [helper.make_tensor_value_info("x", F, [1, "n + 1"])],
        [
            _i64("axis_index", 1),
            _i64("starts", [0]),
            _i64("axes", [1]),
            numpy_helper.from_array(np.array(0.0, dtype=np.float32), "zero_f"),
        ],
    )


def _repeat_kv_model() -> ModelProto:
    """``Expand`` to ``Where(target == -1, 1, target)`` (PyTorch repeat_kv)."""
    return _dim_param_model(
        [
            helper.make_node("Shape", ["x"], ["x_shape"]),
            helper.make_node("Gather", ["x_shape", "two"], ["length"], axis=0),
            helper.make_node("Unsqueeze", ["length", "axis0"], ["length_1d"]),
            helper.make_node(
                "Concat", ["heads", "length_1d", "head_dim"], ["target_raw"], axis=0
            ),
            helper.make_node("Equal", ["target_raw", "minus_ones"], ["is_unset"]),
            helper.make_node("Where", ["is_unset", "ones", "target_raw"], ["target"]),
            helper.make_node("Expand", ["x", "target"], ["expanded"]),
            helper.make_node("Relu", ["expanded"], ["y"]),
        ],
        [helper.make_tensor_value_info("x", F, [2, 1, "n", 4])],
        [
            _i64("two", 2),
            _i64("axis0", [0]),
            _i64("heads", [2, 3]),
            _i64("head_dim", [4]),
            _i64("minus_ones", [-1] * 4),
            _i64("ones", [1] * 4),
        ],
    )


def _table_prefix_model() -> ModelProto:
    """``table[:Shape(x)[0]]`` of an 8-row table: length ``min(8, n)``."""
    return _dim_param_model(
        [
            helper.make_node("Shape", ["x"], ["x_shape"]),
            helper.make_node("Gather", ["x_shape", "zero"], ["length"], axis=0),
            helper.make_node("Unsqueeze", ["length", "axis0"], ["ends"]),
            helper.make_node("Slice", ["table", "axis0", "ends", "axis0"], ["prefix"]),
            helper.make_node("Add", ["x", "prefix"], ["y"]),
        ],
        [helper.make_tensor_value_info("x", F, ["n", 4])],
        [
            numpy_helper.from_array(np.zeros((8, 4), dtype=np.float32), "table"),
            _i64("zero", 0),
            _i64("axis0", [0]),
        ],
    )


@ENGINES
@pytest.mark.parametrize(
    ("builder", "expected"),
    [
        (_range_over_mask_length_model, ["n + 1"]),
        (_slice_to_shape_value_model, [1, "n + 1"]),
        (_repeat_kv_model, [2, 3, "n", 4]),
        # Only n <= 8 makes the prefix n rows long: the length stays unknown.
        (_table_prefix_model, ["?", 4]),
    ],
    ids=["range_over_mask_length", "slice_to_shape_value", "repeat_kv", "table_prefix"],
)
def test_dim_param_travels_through_shape_values(
    infer_shapes: Callable, builder: Callable, expected: list
) -> None:
    assert _output_shapes(infer_shapes(builder())) == {"y": expected}


@pytest.mark.parametrize(
    ("op", "values", "shapes", "expected"),
    [
        # A dimension name is a non-negative size: it equals itself and no
        # negative number; other comparisons are not decidable.
        ("equal", [["n", 3], [-1, 3]], [[2], [2]], [False, True]),
        ("equal", [["n"], ["n"]], [[1], [1]], [True]),
        ("equal", [["n"], [3]], [[1], [1]], None),
        ("equal", [["n"], ["m"]], [[1], [1]], None),
        ("where", [[True, False], [1, 1], ["n", 4]], [[2], [2], [2]], [1, 4]),
        ("where", [[False], ["n"], [1]], [[1], [1], [1]], [1]),
        ("where", [[False, True], [1, 1], ["n", 4]], [[2], [2], [2]], ["n", 1]),
        # Other operations do not accept dimension names.
        ("less", [["n"], [3]], [[1], [1]], None),
        ("not", [["n"]], [[1]], None),
        ("or", [["n"], [0]], [[1], [1]], None),
    ],
)
def test_elementwise_values_with_dim_names(
    op: str, values: list, shapes: list, expected: list | None
) -> None:
    assert _builtin_elementwise_values([op, values, shapes]) == expected


@pytest.mark.parametrize(
    ("dim", "end", "start", "step", "expected"),
    [
        ("n", "n", 0, 1, "n"),
        ("n", 2**63 - 1, 0, 1, "n"),
        (None, 2**63 - 1, 0, 1, None),
        ("n", "m", 0, 1, None),
        ("n", "n", 1, 1, None),
        ("n", "n", 0, 2, None),
        ("n", 2**31 - 1, 0, 1, None),
        (8, "n", 0, 1, None),
    ],
)
def test_slice_keeps_a_whole_symbolic_axis(
    dim: Any, end: Any, start: int, step: int, expected: Any
) -> None:
    assert _builtin_slice_shape([[3, dim], [start], [end], [1], [step]]) == [3, expected]


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([[0], ["n"], [1]], ["n"]),
        ([[1], ["n"], [1]], [None]),
        ([[0], ["n"], [2]], [None]),
        ([[0], [5], [2]], [3]),
    ],
)
def test_range_output_shape_of_a_dim_name(args: list, expected: list) -> None:
    assert _builtin_range_output_shape(args) == expected


@ENGINES
@pytest.mark.parametrize("op", ["Unsqueeze", "Squeeze", "Reshape", "Flatten"])
def test_reshaping_ops_keep_shape_values(infer_shapes: Callable, op: str) -> None:
    # Shape(x) -> <op> -> Reshape target: the contents (with the name N) reach
    # the final Reshape unchanged.
    nodes = [helper.make_node("Shape", ["x"], ["s"])]
    if op == "Unsqueeze":
        nodes.append(helper.make_node("Unsqueeze", ["s", "zero"], ["t2"]))
    elif op == "Squeeze":
        nodes.append(helper.make_node("Unsqueeze", ["s", "zero"], ["t1"]))
        nodes.append(helper.make_node("Squeeze", ["t1", "zero"], ["t2"]))
    elif op == "Reshape":
        nodes.append(helper.make_node("Reshape", ["s", "minus_one"], ["t2"]))
    else:
        nodes.append(helper.make_node("Flatten", ["s"], ["t2"], axis=0))
    nodes.append(helper.make_node("Reshape", ["t2", "two_one"], ["t"]))
    nodes.append(helper.make_node("Reshape", ["y_in", "t"], ["y"]))
    model = _model(
        nodes,
        [("x", F, ["N", 3]), ("y_in", F, ["N", 3])],
        [("y", F)],
        opset=14,
        initializers={"zero": [0], "minus_one": [-1], "two_one": [2]},
    )
    assert _output_shapes(infer_shapes(model)) == {"y": ["N", 3]}


@ENGINES
@pytest.mark.parametrize("opset", [13, 18])
def test_split_of_a_symbolic_axis_keeps_the_other_dims(
    infer_shapes: Callable, opset: int
) -> None:
    attrs = {"num_outputs": 2} if opset >= 18 else {}
    model = _model(
        [helper.make_node("Split", ["x"], ["a", "b"], axis=0, **attrs)],
        [("x", F, ["N", 3])],
        [("a", F), ("b", F)],
        opset=opset,
    )
    assert _output_shapes(infer_shapes(model)) == {"a": ["?", 3], "b": ["?", 3]}


# ---------------------------------------------------------------------------
# Control-flow bodies are inferred in the scope of their node
# ---------------------------------------------------------------------------


def _untyped(name: str) -> Any:
    return helper.make_value_info(name, TypeProto())


@ENGINES
def test_scan_body_without_types_is_inferred(infer_shapes: Callable) -> None:
    # Neither the body inputs nor its outputs declare types.
    body = helper.make_graph(
        [
            helper.make_node("Add", ["s_in", "x_in"], ["s_out"]),
            helper.make_node("Relu", ["x_in"], ["z_out"]),
        ],
        "body",
        [_untyped("s_in"), _untyped("x_in")],
        [_untyped("s_out"), _untyped("z_out")],
    )
    node = helper.make_node(
        "Scan", ["s", "x"], ["s_final", "z"], body=body, num_scan_inputs=1,
        scan_input_axes=[1],
    )
    model = _model([node], [("s", F, ["N", 3]), ("x", F, ["N", "T", 3])], [("s_final", F), ("z", F)])
    assert _output_shapes(infer_shapes(model)) == {
        "s_final": ["N", 3],
        "z": ["T", "N", 3],
    }


def _if_model(then_shape: list | None, else_shape: list | None) -> ModelProto:
    """If whose branches Identity outer values ``a`` / ``b`` (undeclared outputs)."""
    then_branch = helper.make_graph(
        [helper.make_node("Identity", ["a"], ["t"])], "then", [], [_untyped("t")]
    )
    else_branch = helper.make_graph(
        [helper.make_node("Identity", ["b"], ["e"])], "else", [], [_untyped("e")]
    )
    node = helper.make_node(
        "If", ["c"], ["y"], then_branch=then_branch, else_branch=else_branch
    )
    return _model(
        [node],
        [("c", TensorProto.BOOL, []), ("a", F, then_shape), ("b", F, else_shape)],
        [("y", F)],
    )


@ENGINES
@pytest.mark.parametrize(
    ("then_shape", "else_shape", "expected"),
    [
        (["N", 3], ["N", 3], ["N", 3]),
        (["N", 3], ["N", 4], ["N", "?"]),
        (["N", 3], ["M", 3], ["?", 3]),
        (["N", 3], ["N"], None),
        (["N", 3], None, None),
    ],
)
def test_if_output_is_the_union_of_the_inferred_branches(
    infer_shapes: Callable, then_shape: list, else_shape: list | None, expected: list | None
) -> None:
    shapes = _output_shapes(infer_shapes(_if_model(then_shape, else_shape)))
    assert shapes == {"y": expected}


def _loop_carried_model(body_nodes: list, carried_shape: list) -> ModelProto:
    """Loop(M, "", y) whose body maps ``y_in`` to ``y_out`` and also scans it."""
    body = helper.make_graph(
        [helper.make_node("Identity", ["cond_in"], ["cond_out"])]
        + body_nodes
        + [helper.make_node("Identity", ["y_out"], ["scan"])],
        "body",
        [_untyped("i"), _untyped("cond_in"), _untyped("y_in")],
        [_untyped("cond_out"), _untyped("y_out"), _untyped("scan")],
    )
    node = helper.make_node("Loop", ["M", "", "y"], ["y_final", "scans"], body=body)
    return _model(
        [node],
        [("M", TensorProto.INT64, []), ("y", F, carried_shape), ("x", F, ["N", 3])],
        [("y_final", F), ("scans", F)],
    )


@ENGINES
@pytest.mark.parametrize(
    ("body_nodes", "expected_final"),
    [
        # The carried value keeps its shape: it is a fixed point.
        ([helper.make_node("Relu", ["y_in"], ["y_out"])], ["N", 3]),
        # It grows by N rows per iteration: the rows become unknown.
        (
            [helper.make_node("Concat", ["y_in", "x"], ["y_out"], axis=0)],
            ["?", 3],
        ),
        # It gains a dimension: the rank becomes unknown.
        (
            [helper.make_node("Unsqueeze", ["y_in", "zero"], ["y_out"])],
            None,
        ),
    ],
)
def test_loop_carried_shapes_are_widened_to_a_fixed_point(
    infer_shapes: Callable, body_nodes: list, expected_final: list | None
) -> None:
    model = _loop_carried_model(body_nodes, ["N", 3])
    model.graph.initializer.append(numpy_helper.from_array(np.array([0], np.int64), "zero"))
    shapes = _output_shapes(infer_shapes(model))
    assert shapes["y_final"] == expected_final
    if expected_final is None:
        assert shapes["scans"] is None
    else:
        # One body output per iteration, stacked in front.
        assert shapes["scans"][1:] == expected_final
        assert shapes["scans"][0].startswith("unk__")


@ENGINES
def test_subgraph_input_shadows_an_outer_name(infer_shapes: Callable) -> None:
    # The body input "x" (one slice, [3]) hides the outer "x" ([N, T, 3]).
    body = helper.make_graph(
        [
            helper.make_node("Identity", ["x"], ["s_out"]),
            helper.make_node("Identity", ["x"], ["z_out"]),
        ],
        "body",
        [_untyped("s_in"), _untyped("x")],
        [_untyped("s_out"), _untyped("z_out")],
    )
    node = helper.make_node(
        "Scan", ["s", "x"], ["s_final", "z"], body=body, num_scan_inputs=1
    )
    model = _model(
        [node], [("s", F, ["T", 3]), ("x", F, ["N", "T", 3])], [("s_final", F), ("z", F)]
    )
    assert _output_shapes(infer_shapes(model))["z"] == ["N", "T", 3]


@ENGINES
def test_names_written_into_a_body_stay_reserved(infer_shapes: Callable) -> None:
    # The Scan fails after its body was inferred (scan_output_axes out of
    # range); the fresh name of the body's Unique must not be reused.
    body = helper.make_graph(
        [
            helper.make_node("Identity", ["s_in"], ["s_out"]),
            helper.make_node("Unique", ["x_in"], ["z_out"]),
        ],
        "body",
        [_untyped("s_in"), _untyped("x_in")],
        [_untyped("s_out"), _untyped("z_out")],
    )
    scan = helper.make_node(
        "Scan", ["s", "x"], ["s_final", "z"], body=body, num_scan_inputs=1,
        scan_output_axes=[5],
    )
    later = helper.make_node("Unique", ["x"], ["nz"])
    model = infer_shapes(
        _model([scan, later], [("s", F, [3]), ("x", F, ["T", 4])], [("s_final", F), ("z", F), ("nz", F)])
    )
    inferred_body = model.graph.node[0].attribute[0].g
    body_names = {
        d.dim_param
        for vi in (*inferred_body.value_info, *inferred_body.output)
        for d in vi.type.tensor_type.shape.dim
        if d.dim_param.startswith("unk__")
    }
    later_names = {
        d.dim_param
        for out in model.graph.output if out.name == "nz"
        for d in out.type.tensor_type.shape.dim
        if d.dim_param.startswith("unk__")
    }
    assert body_names and later_names and not body_names & later_names


# ---------------------------------------------------------------------------
# Secondary outputs of multi-output operators
# ---------------------------------------------------------------------------


def _output_elem_types(model: ModelProto) -> dict[str, int]:
    return {out.name: out.type.tensor_type.elem_type for out in model.graph.output}


@ENGINES
def test_attention_cache_and_scores_with_past(infer_shapes: Callable) -> None:
    # 4D inputs: the cache appends the new keys/values to the past ones.
    node = helper.make_node(
        "Attention",
        ["q", "k", "v", "", "past_k", "past_v"],
        ["y", "present_k", "present_v", "qk"],
        qk_matmul_output_mode=0,
    )
    model = _model(
        [node],
        [
            ("q", F, ["B", 3, "S", 8]),
            ("k", F, ["B", 3, 6, 8]),
            ("v", F, ["B", 3, 6, 10]),
            ("past_k", F, ["B", 3, 12, 8]),
            ("past_v", F, ["B", 3, 12, 10]),
        ],
        [("y", F), ("present_k", F), ("present_v", F), ("qk", F)],
        opset=23,
    )
    assert _output_shapes(infer_shapes(model)) == {
        "y": ["B", 3, "S", 10],
        "present_k": ["B", 3, 18, 8],
        "present_v": ["B", 3, 18, 10],
        "qk": ["B", 3, "S", 18],
    }


@ENGINES
def test_attention_cache_of_packed_inputs(infer_shapes: Callable) -> None:
    # 3D inputs carry the heads in the last dimension; a symbolic sequence
    # length plus the past length is an expression (sympy) or unknown.
    node = helper.make_node(
        "Attention",
        ["q", "k", "v", "", "past_k", "past_v"],
        ["y", "present_k", "present_v", "qk"],
        q_num_heads=9,
        kv_num_heads=3,
    )
    model = _model(
        [node],
        [
            ("q", F, ["B", 4, 72]),
            ("k", F, ["B", "S", 24]),
            ("v", F, ["B", "S", 30]),
            ("past_k", F, ["B", 3, 12, 8]),
            ("past_v", F, ["B", 3, 12, 10]),
        ],
        [("y", F), ("present_k", F), ("present_v", F), ("qk", F)],
        opset=23,
    )
    assert _output_shapes(infer_shapes(model)) == {
        "y": ["B", 4, 90],
        "present_k": ["B", 3, _expr(infer_shapes, "S + 12"), 8],
        "present_v": ["B", 3, _expr(infer_shapes, "S + 12"), 10],
        "qk": ["B", 9, 4, _expr(infer_shapes, "S + 12")],
    }


@ENGINES
def test_attention_output_does_not_need_the_key_shape(infer_shapes: Callable) -> None:
    node = helper.make_node("Attention", ["q", "k", "v"], ["y"])
    model = _model(
        [node],
        [("q", F, ["B", 3, 4, 8]), ("k", F, None), ("v", F, ["B", 3, 6, 10])],
        [("y", F)],
        opset=23,
    )
    assert _output_shapes(infer_shapes(model)) == {"y": ["B", 3, 4, 10]}


@ENGINES
def test_attention_missing_head_count_is_unknown(infer_shapes: Callable) -> None:
    # Packed inputs without q_num_heads: the score heads are unknown, not 0.
    node = helper.make_node(
        "Attention", ["q", "k", "v"], ["y", "present_k", "present_v", "qk"],
        kv_num_heads=3,
    )
    model = _model(
        [node],
        [("q", F, ["B", 4, 24]), ("k", F, ["B", 6, 24]), ("v", F, ["B", 6, 24])],
        [("y", F), ("present_k", F), ("present_v", F), ("qk", F)],
        opset=23,
    )
    shapes = _output_shapes(infer_shapes(model))
    assert shapes["present_k"] == ["B", 3, 6, 8]
    assert shapes["qk"] == ["B", "?", 4, 6]


@ENGINES
def test_layer_normalization_statistics(infer_shapes: Callable) -> None:
    node = helper.make_node(
        "LayerNormalization", ["x", "scale"], ["y", "mean", "inv_std"], axis=1
    )
    model = _model(
        [node],
        [("x", TensorProto.FLOAT16, ["N", "T", 8]), ("scale", TensorProto.FLOAT16, ["T", 8])],
        [("y", TensorProto.FLOAT16), ("mean", F), ("inv_std", F)],
        opset=17,
    )
    inferred = infer_shapes(model)
    assert _output_shapes(inferred) == {
        "y": ["N", "T", 8],
        "mean": ["N", 1, 1],
        "inv_std": ["N", 1, 1],
    }
    # The statistics use stash_type (default float), not the input type.
    assert _output_elem_types(inferred)["mean"] == TensorProto.FLOAT


@ENGINES
@pytest.mark.parametrize(
    ("op_type", "gates", "outputs"),
    [("RNN", 1, ["y", "y_h"]), ("GRU", 3, ["y", "y_h"]), ("LSTM", 4, ["y", "y_h", "y_c"])],
)
@pytest.mark.parametrize(
    ("layout", "x_shape", "expected_y", "expected_state"),
    [
        (0, ["T", "B", 2], ["T", 2, "B", 5], [2, "B", 5]),
        (1, ["B", "T", 2], ["B", "T", 2, 5], ["B", 2, 5]),
    ],
)
def test_recurrent_outputs_follow_the_layout(
    infer_shapes: Callable,
    op_type: str,
    gates: int,
    outputs: list[str],
    layout: int,
    x_shape: list,
    expected_y: list,
    expected_state: list,
) -> None:
    node = helper.make_node(
        op_type, ["x", "w", "r"], outputs, hidden_size=5, layout=layout,
        direction="bidirectional",
    )
    model = _model(
        [node],
        [("x", F, x_shape), ("w", F, [2, gates * 5, 2]), ("r", F, [2, gates * 5, 5])],
        [(name, F) for name in outputs],
    )
    shapes = _output_shapes(infer_shapes(model))
    assert shapes == {
        name: (expected_y if name == "y" else expected_state) for name in outputs
    }


@ENGINES
def test_batch_normalization_training_outputs(infer_shapes: Callable) -> None:
    node = helper.make_node(
        "BatchNormalization",
        ["x", "scale", "b", "mean", "var"],
        ["y", "running_mean", "running_var"],
        training_mode=1,
    )
    model = _model(
        [node],
        [("x", F, ["N", "C", 4]), ("scale", F, ["C"]), ("b", F, ["C"]),
         ("mean", F, ["C"]), ("var", F, ["C"])],
        [("y", F), ("running_mean", F), ("running_var", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {
        "y": ["N", "C", 4],
        "running_mean": ["C"],
        "running_var": ["C"],
    }


# ---------------------------------------------------------------------------
# MatMul with 1-D operands, Flatten with axis == rank, PRelu, windows
# ---------------------------------------------------------------------------


@ENGINES
@pytest.mark.parametrize(
    ("a_shape", "b_shape", "expected"),
    [
        ([4], [4], []),
        ([4], ["N", 4, 5], ["N", 5]),
        (["N", 3, 4], [4], ["N", 3]),
        (["N", 3, 4], [4, 5], ["N", 3, 5]),
    ],
)
def test_matmul_with_vector_operands(
    infer_shapes: Callable, a_shape: list, b_shape: list, expected: list
) -> None:
    model = _model(
        [helper.make_node("MatMul", ["a", "b"], ["y"])],
        [("a", F, a_shape), ("b", F, b_shape)],
        [("y", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {"y": expected}


@ENGINES
def test_flatten_axis_equal_to_rank(infer_shapes: Callable) -> None:
    model = _model(
        [helper.make_node("Flatten", ["x"], ["y"], axis=1)],
        [("x", F, ["N"])],
        [("y", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {"y": ["N", 1]}


@ENGINES
def test_prelu_output_has_the_input_shape(infer_shapes: Callable) -> None:
    # Before opset 7 the slope applies per channel and does not broadcast
    # numpy-style.
    model = _model(
        [helper.make_node("PRelu", ["x", "slope"], ["y"])],
        [("x", F, ["N", 3, 4]), ("slope", F, [3])],
        [("y", F)],
        opset=6,
    )
    assert _output_shapes(infer_shapes(model)) == {"y": ["N", 3, 4]}


@ENGINES
@pytest.mark.parametrize("op_type", ["BlackmanWindow", "HammingWindow", "HannWindow"])
def test_window_without_output_datatype_is_float(
    infer_shapes: Callable, op_type: str
) -> None:
    model = _model(
        [helper.make_node(op_type, ["size"], ["y"])],
        [("size", TensorProto.INT64, [])],
        [("y", F)],
        opset=17,
        initializers={"size": 10},
    )
    inferred = infer_shapes(model)
    assert _output_shapes(inferred) == {"y": [10]}
    assert _output_elem_types(inferred) == {"y": TensorProto.FLOAT}


# ---------------------------------------------------------------------------
# Sequence operators
# ---------------------------------------------------------------------------


def _seq_info(name: str, elem_type: int, shape: list | None) -> Any:
    return helper.make_tensor_sequence_value_info(name, elem_type, shape)


def _sequence_outputs(model: ModelProto) -> dict[str, Any]:
    """Element shape of every sequence output (None: no shape), or "tensor"."""
    result: dict[str, Any] = {}
    for out in model.graph.output:
        tp = out.type
        if not tp.HasField("sequence_type"):
            result[out.name] = "untyped" if tp.WhichOneof("value") is None else "tensor"
            continue
        elem = tp.sequence_type.elem_type.tensor_type
        result[out.name] = (
            [d.dim_value if d.HasField("dim_value") else d.dim_param or "?" for d in elem.shape.dim]
            if elem.HasField("shape")
            else None
        )
    return result


def _seq_model(nodes: list, inputs: list, outputs: list[str], opset: int = 21) -> ModelProto:
    graph = helper.make_graph(
        nodes, "g", inputs, [helper.make_value_info(name, TypeProto()) for name in outputs]
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])


@ENGINES
def test_sequence_insert_erase_and_at(infer_shapes: Callable) -> None:
    nodes = [
        helper.make_node("SequenceInsert", ["s", "t"], ["s1"]),
        helper.make_node("SequenceErase", ["s1"], ["s2"]),
        helper.make_node("SequenceAt", ["s2", "pos"], ["e"]),
    ]
    model = _seq_model(
        nodes,
        [
            _seq_info("s", F, ["N", 3]),
            helper.make_tensor_value_info("t", F, ["M", 3]),
            helper.make_tensor_value_info("pos", TensorProto.INT64, []),
        ],
        ["s1", "s2", "e"],
    )
    inferred = infer_shapes(model)
    # The inserted tensor joins the elements: dimensions they share remain.
    assert _sequence_outputs(inferred) == {"s1": ["?", 3], "s2": ["?", 3], "e": "tensor"}
    assert _output_shapes(inferred)["e"] == ["?", 3]


@ENGINES
def test_sequence_empty_has_no_element_shape(infer_shapes: Callable) -> None:
    model = _seq_model(
        [helper.make_node("SequenceEmpty", [], ["s"], dtype=TensorProto.INT32)], [], ["s"]
    )
    inferred = infer_shapes(model)
    assert _sequence_outputs(inferred) == {"s": None}
    assert inferred.graph.output[0].type.sequence_type.elem_type.tensor_type.elem_type == (
        TensorProto.INT32
    )


@ENGINES
def test_concat_from_sequence_needs_the_element_rank(infer_shapes: Callable) -> None:
    # An element type without a shape is not a scalar.
    model = _seq_model(
        [helper.make_node("ConcatFromSequence", ["s"], ["y"], axis=0, new_axis=1)],
        [_seq_info("s", F, None)],
        ["y"],
    )
    inferred = infer_shapes(model)
    assert _output_shapes(inferred) == {"y": None}
    # The element type does not depend on the rank.
    assert _output_elem_types(inferred) == {"y": F}


@ENGINES
def test_sequence_map_infers_the_body(infer_shapes: Callable) -> None:
    body = helper.make_graph(
        [
            helper.make_node("Add", ["x", "bias"], ["y"]),
            helper.make_node("NonZero", ["x"], ["nz"]),
        ],
        "body",
        [helper.make_value_info("x", TypeProto()), helper.make_value_info("bias", TypeProto())],
        [helper.make_value_info("y", TypeProto()), helper.make_value_info("nz", TypeProto())],
    )
    node = helper.make_node("SequenceMap", ["s", "b"], ["ys", "nzs"], body=body)
    model = _seq_model(
        [node],
        [_seq_info("s", F, ["N", 3]), helper.make_tensor_value_info("b", F, [3])],
        ["ys", "nzs"],
        opset=17,
    )
    # Names of the inputs stay; a name the body creates (the NonZero count)
    # may differ between elements and becomes unknown.
    assert _sequence_outputs(infer_shapes(model)) == {"ys": ["N", 3], "nzs": [2, "?"]}


# ---------------------------------------------------------------------------
# ML and signal operators
# ---------------------------------------------------------------------------


def _ml_model(node: Any, inputs: list, outputs: list[tuple[str, int]], opset: int = 21) -> ModelProto:
    graph = helper.make_graph(
        [node],
        "g",
        inputs,
        [helper.make_tensor_value_info(n, t, None) for n, t in outputs],
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", opset), helper.make_opsetid("ai.onnx.ml", 5)],
    )


@ENGINES
@pytest.mark.parametrize(
    ("attrs", "expected"),
    [
        ({"keys_strings": ["a"], "values_int64s": [1]}, TensorProto.INT64),
        ({"keys_int64s": [1], "values_strings": ["a"]}, TensorProto.STRING),
        ({"keys_strings": ["a"], "values_floats": [1.0]}, TensorProto.FLOAT),
        (
            {
                "keys_strings": ["a"],
                "values_tensor": helper.make_tensor("v", TensorProto.INT16, [1], [7]),
            },
            TensorProto.INT16,
        ),
    ],
)
def test_label_encoder_output_type(infer_shapes: Callable, attrs: dict, expected: int) -> None:
    node = helper.make_node("LabelEncoder", ["x"], ["y"], domain="ai.onnx.ml", **attrs)
    in_type = TensorProto.STRING if "keys_strings" in attrs else TensorProto.INT64
    model = _ml_model(node, [helper.make_tensor_value_info("x", in_type, ["N", 2])], [("y", expected)])
    inferred = infer_shapes(model)
    assert _output_shapes(inferred) == {"y": ["N", 2]}
    assert _output_elem_types(inferred) == {"y": expected}


@ENGINES
def test_tree_ensemble_rows_and_targets(infer_shapes: Callable) -> None:
    node = helper.make_node("TreeEnsemble", ["x"], ["y"], domain="ai.onnx.ml", n_targets=4)
    model = _ml_model(node, [helper.make_tensor_value_info("x", TensorProto.DOUBLE, ["N", 5])], [("y", TensorProto.DOUBLE)])
    assert _output_shapes(infer_shapes(model)) == {"y": ["N", 4]}


@ENGINES
@pytest.mark.parametrize(
    ("x_shape", "expected"), [(["N", 5], ["N", 2]), ([5], [1, 2]), (["B", "N", 5], ["B", "N", 2])]
)
def test_array_feature_extractor_selects_the_last_axis(
    infer_shapes: Callable, x_shape: list, expected: list
) -> None:
    node = helper.make_node("ArrayFeatureExtractor", ["x", "i"], ["z"], domain="ai.onnx.ml")
    model = _ml_model(
        node,
        [helper.make_tensor_value_info("x", F, x_shape), helper.make_tensor_value_info("i", TensorProto.INT64, [2])],
        [("z", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {"z": expected}


@ENGINES
@pytest.mark.parametrize(("x_shape", "expected"), [(["N"], [7]), (["B", "N"], ["B", 7])])
def test_tfidf_vectorizer_width(infer_shapes: Callable, x_shape: list, expected: list) -> None:
    node = helper.make_node(
        "TfIdfVectorizer", ["x"], ["y"], mode="TF", min_gram_length=1, max_gram_length=1,
        max_skip_count=0, ngram_counts=[0], ngram_indexes=[0, 6, 2],
        pool_int64s=[1, 2, 3],
    )
    model = _model([node], [("x", TensorProto.INT64, x_shape)], [("y", F)])
    inferred = infer_shapes(model)
    assert _output_shapes(inferred) == {"y": expected}
    assert _output_elem_types(inferred) == {"y": F}


@ENGINES
@pytest.mark.parametrize(
    ("axes", "shape_value", "expected"),
    [
        (None, [4, 5, 3], [4, 5, 3]),
        ([0, 1], [4, 5], [4, 5, "C"]),
        ([-3, -2], [4, 5], [4, 5, "C"]),
        ([0, 1], None, ["?", "?", "C"]),
    ],
)
def test_center_crop_pad_sizes(
    infer_shapes: Callable, axes: list | None, shape_value: list | None, expected: list
) -> None:
    attrs = {} if axes is None else {"axes": axes}
    node = helper.make_node("CenterCropPad", ["x", "s"], ["y"], **attrs)
    count = 3 if axes is None else len(axes)
    model = _model(
        [node],
        [("x", F, ["H", "W", "C"]), ("s", TensorProto.INT64, [count])],
        [("y", F)],
        opset=18,
        initializers=None if shape_value is None else {"s": shape_value},
    )
    assert _output_shapes(infer_shapes(model)) == {"y": expected}


@ENGINES
def test_mel_weight_matrix_shape(infer_shapes: Callable) -> None:
    node = helper.make_node(
        "MelWeightMatrix", ["bins", "length", "rate", "low", "high"], ["y"],
        output_datatype=TensorProto.DOUBLE,
    )
    model = _model(
        [node],
        [("bins", TensorProto.INT64, []), ("length", TensorProto.INT64, []),
         ("rate", TensorProto.INT64, []), ("low", F, []), ("high", F, [])],
        [("y", TensorProto.DOUBLE)],
        opset=17,
        initializers={"bins": 8, "length": 16},
    )
    inferred = infer_shapes(model)
    assert _output_shapes(inferred) == {"y": [9, 8]}
    assert _output_elem_types(inferred) == {"y": TensorProto.DOUBLE}


@ENGINES
@pytest.mark.parametrize(("pixel_format", "channels"), [("RGB", 3), ("BGR", 3), ("Grayscale", 1)])
def test_image_decoder_channels(infer_shapes: Callable, pixel_format: str, channels: int) -> None:
    node = helper.make_node("ImageDecoder", ["data"], ["image"], pixel_format=pixel_format)
    model = _model([node], [("data", TensorProto.UINT8, ["L"])], [("image", TensorProto.UINT8)], opset=20)
    inferred = infer_shapes(model)
    assert _output_shapes(inferred) == {"image": ["?", "?", channels]}
    assert _output_elem_types(inferred) == {"image": TensorProto.UINT8}


@ENGINES
def test_center_crop_pad_rejects_a_size_count_mismatch(infer_shapes: Callable) -> None:
    node = helper.make_node("CenterCropPad", ["x", "s"], ["y"], axes=[0, 1])
    model = _model(
        [node],
        [("x", F, ["H", "W", "C"]), ("s", TensorProto.INT64, [3])],
        [("y", F)],
        opset=18,
        initializers={"s": [4, 5, 6]},
    )
    assert _output_shapes(infer_shapes(model)) == {"y": None}


@ENGINES
def test_sequence_at_shape_uses_the_engine_representation(infer_shapes: Callable) -> None:
    # A tensor taken from a sequence feeds later specs like any other tensor.
    nodes = [
        helper.make_node("SequenceAt", ["s", "pos"], ["e"]),
        helper.make_node("Flatten", ["e"], ["f"], axis=1),
    ]
    model = _seq_model(
        nodes,
        [_seq_info("s", F, ["N", 3, 4]), helper.make_tensor_value_info("pos", TensorProto.INT64, [])],
        ["f"],
    )
    assert _output_shapes(infer_shapes(model)) == {"f": ["N", 12]}


# ---------------------------------------------------------------------------
# Variadic outputs: training operators
# ---------------------------------------------------------------------------


def _training_model(
    node: Any,
    inputs: list[tuple[str, int, list[int | str] | None]],
    outputs: list[str],
) -> ModelProto:
    graph = helper.make_graph(
        [node],
        "g",
        [helper.make_tensor_value_info(n, t, s) for n, t, s in inputs],
        [helper.make_tensor_value_info(n, TensorProto.UNDEFINED, None) for n in outputs],
    )
    return helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 21),
            helper.make_opsetid("ai.onnx.preview.training", 1),
        ],
    )


@ENGINES
@pytest.mark.parametrize(
    ("op_type", "groups", "updated"),
    [
        ("Adagrad", ["X", "G", "H"], ["X", "H"]),
        ("Momentum", ["X", "G", "V"], ["X", "V"]),
        ("Adam", ["X", "G", "V", "H"], ["X", "V", "H"]),
    ],
)
def test_optimizer_outputs_follow_the_updated_inputs(
    infer_shapes: Callable, op_type: str, groups: list[str], updated: list[str]
) -> None:
    # Two tensors per group; the last tensor of the last group has no shape,
    # so its output keeps only the element type.
    shapes: dict[str, list[int | str] | None] = {"1": ["N"], "2": [3, "M"]}
    inputs: list[tuple[str, int, list[int | str] | None]] = [
        ("R", F, []),
        ("T", TensorProto.INT64, []),
    ]
    for group in groups:
        for k in ("1", "2"):
            unknown = group == groups[-1] and k == "2"
            inputs.append((group + k, TensorProto.DOUBLE, None if unknown else shapes[k]))
    outputs = [f"{group}{k}_new" for group in updated for k in ("1", "2")]
    node = helper.make_node(
        op_type,
        [name for name, _, _ in inputs],
        outputs,
        domain="ai.onnx.preview.training",
    )
    inferred = infer_shapes(_training_model(node, inputs, outputs))
    expected = {name: shapes[name[-5]] for name in outputs}
    expected[outputs[-1]] = None
    assert _output_shapes(inferred) == expected
    assert _output_elem_types(inferred) == {name: TensorProto.DOUBLE for name in outputs}


@ENGINES
def test_optimizer_with_a_wrong_input_count_is_not_inferred(infer_shapes: Callable) -> None:
    inputs = [("R", F, []), ("T", TensorProto.INT64, []), ("X", F, [2]), ("G", F, [2])]
    node = helper.make_node(
        "Momentum", ["R", "T", "X", "G"], ["X_new"], domain="ai.onnx.preview.training"
    )
    inferred = infer_shapes(_training_model(node, inputs, ["X_new"]))
    assert _output_shapes(inferred) == {"X_new": None}
    assert _output_elem_types(inferred) == {"X_new": TensorProto.UNDEFINED}


@ENGINES
def test_gradient_outputs_are_shaped_like_xs(infer_shapes: Callable) -> None:
    # The inputs feed xs followed by zs; zs get no gradient.
    inputs = [
        ("a", F, ["N", 3]),
        ("b", TensorProto.DOUBLE, ["N"]),
        ("c", F, [7]),
    ]
    node = helper.make_node(
        "Gradient",
        ["a", "b", "c"],
        ["da", "db"],
        domain="ai.onnx.preview.training",
        xs=["a", "b"],
        zs=["c"],
        y="y",
    )
    inferred = infer_shapes(_training_model(node, inputs, ["da", "db"]))
    assert _output_shapes(inferred) == {"da": ["N", 3], "db": ["N"]}
    assert _output_elem_types(inferred) == {"da": F, "db": TensorProto.DOUBLE}


@ENGINES
def test_gradient_inputs_must_feed_xs_and_zs(infer_shapes: Callable) -> None:
    inputs = [("a", F, [2]), ("b", F, [3])]
    node = helper.make_node(
        "Gradient", ["a", "b"], ["da"], domain="ai.onnx.preview.training", xs=["a"], y="y"
    )
    inferred = infer_shapes(_training_model(node, inputs, ["da"]))
    assert _output_shapes(inferred) == {"da": None}


def test_variadic_output_results_need_one_entry_per_node_output() -> None:
    spec = parse("rules { inputs Xs[]; outputs Ys[]; result Ys.shape = Xs; result Ys.type = 1; }")
    shapes, types, _, _ = _execute_spec(spec, {"Xs": [[2], None]}, {})
    assert shapes == {"Ys": [[2], None]}
    assert types == {"Ys": 1}
    with pytest.raises(ConstraintViolation):
        _execute_spec(
            spec, {"Xs": [[2], None]}, {}, node_output_types=[None], partial_results=True
        )
    value_spec = parse("rules { inputs Xs[]; outputs Ys[]; result Ys.value = [1]; }")
    with pytest.raises(TypeError):
        _execute_spec(value_spec, {"Xs": []}, {})


# ---------------------------------------------------------------------------
# Partial results: a failing statement does not fail the whole node
# ---------------------------------------------------------------------------


@ENGINES
def test_type_is_kept_when_an_input_shape_is_unknown(infer_shapes: Callable) -> None:
    node = helper.make_node("Add", ["a", "b"], ["c"])
    model = _model([node], [("a", F, ["N", 3]), ("b", F, None)], [("c", TensorProto.UNDEFINED)])
    inferred = infer_shapes(model)
    assert _output_shapes(inferred) == {"c": None}
    assert _output_elem_types(inferred) == {"c": F}


@ENGINES
def test_type_travels_through_a_chain_without_shapes(infer_shapes: Callable) -> None:
    nodes = [
        helper.make_node("Relu", ["x"], ["r"]),
        helper.make_node("Transpose", ["r"], ["t"], perm=[1, 0]),
        helper.make_node("CastLike", ["t", "like"], ["y"]),
    ]
    model = _model(
        nodes,
        [("x", F, None), ("like", TensorProto.DOUBLE, [])],
        [("y", TensorProto.UNDEFINED)],
    )
    inferred = infer_shapes(model)
    assert _output_shapes(inferred) == {"y": None}
    assert _output_elem_types(inferred) == {"y": TensorProto.DOUBLE}


@ENGINES
def test_false_require_still_fails_the_node(infer_shapes: Callable) -> None:
    # MatMul requires matching inner dimensions; the type is not inferred
    # for a node that is known to be invalid.
    node = helper.make_node("MatMul", ["a", "b"], ["c"])
    model = _model([node], [("a", F, [2, 3]), ("b", F, [4, 5])], [("c", TensorProto.UNDEFINED)])
    inferred = infer_shapes(model)
    assert _output_shapes(inferred) == {"c": None}
    assert _output_elem_types(inferred) == {"c": TensorProto.UNDEFINED}


@ENGINES
@pytest.mark.parametrize(
    ("value_info", "expected"),
    [
        (helper.make_tensor_sequence_value_info("x", F, ["N"]), "sequence"),
        (
            helper.make_value_info(
                "x",
                helper.make_optional_type_proto(
                    helper.make_tensor_type_proto(F, ["N", 2])
                ),
            ),
            "optional",
        ),
    ],
)
def test_identity_keeps_composite_types(
    infer_shapes: Callable, value_info: Any, expected: str
) -> None:
    node = helper.make_node("Identity", ["x"], ["y"])
    graph = helper.make_graph(
        [node], "g", [value_info], [helper.make_value_info("y", TypeProto())]
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    out = infer_shapes(model).graph.output[0].type
    assert out.WhichOneof("value") == f"{expected}_type"
    assert out == value_info.type


def test_partial_results_isolate_failing_statements() -> None:
    spec = parse(
        """rules {
          inputs X, Y;
          outputs A, B, C;
          let d = dim(Y, 0);
          require dim(Y, 1) == 2;
          result A.shape = [d, dim(X, 0)];
          result B.shape = [?, dim(Y, 0)];
          result C.shape = [?, dim(X, 0)];
          result C.type = type(X);
        }"""
    )
    namer = UnknownDimNamer()
    shapes, types, _, _ = _execute_spec(
        spec, {"X": [4]}, {}, elem_types={"X": F}, unknown_namer=namer, partial_results=True
    )
    # A uses the failed let, B the unknown Y; the ``?`` B evaluated first is
    # released again, so C gets the first name.
    assert shapes == {"C": ["unk__0", 4]}
    assert types == {"C": F}
    with pytest.raises(NameError):
        _execute_spec(spec, {"X": [4]}, {})


def test_partial_results_keep_a_false_require_fatal() -> None:
    spec = parse("rules { inputs X; outputs Y; require dim(X, 0) == 2; result Y.type = 1; }")
    with pytest.raises(ConstraintViolation):
        _execute_spec(spec, {"X": [3]}, {}, partial_results=True)


def test_pinned_names_survive_a_rollback() -> None:
    namer = UnknownDimNamer()
    checkpoint = namer.checkpoint()
    assert namer() == "unk__0"
    namer.pin()
    assert namer() == "unk__1"
    namer.rollback(checkpoint)
    assert namer() == "unk__1"


@ENGINES
def test_group_query_attention_cache_length_from_the_mask(infer_shapes: Callable) -> None:
    """The cache is max(past, total_sequence_length) long.

    ``total_sequence_length`` comes from the shape of a mask of length
    ``P + S``; the sympy engine decides ``max(P, P + S) = P + S``, the
    numerical engine cannot compare the names.
    """
    nodes = [
        helper.make_node("Shape", ["mask"], ["mask_shape"]),
        helper.make_node("Gather", ["mask_shape", "one"], ["total64"], axis=0),
        helper.make_node("Cast", ["total64"], ["total"], to=TensorProto.INT32),
        helper.make_node(
            "GroupQueryAttention",
            ["q", "k", "v", "past_k", "past_v", "seqlens", "total"],
            ["y", "present_k", "present_v"],
            domain="com.microsoft",
            num_heads=4,
            kv_num_heads=2,
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "g",
        [
            helper.make_tensor_value_info("q", F, ["B", "S", 32]),
            helper.make_tensor_value_info("k", F, ["B", "S", 16]),
            helper.make_tensor_value_info("v", F, ["B", "S", 16]),
            helper.make_tensor_value_info("past_k", F, ["B", 2, "P", 8]),
            helper.make_tensor_value_info("past_v", F, ["B", 2, "P", 8]),
            helper.make_tensor_value_info("seqlens", TensorProto.INT32, ["B"]),
            helper.make_tensor_value_info("mask", TensorProto.INT64, ["B", "P + S"]),
        ],
        [helper.make_tensor_value_info(n, F, None) for n in ("y", "present_k", "present_v")],
        initializer=[numpy_helper.from_array(np.array(1, dtype=np.int64), name="one")],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
    )
    cache = ["B", 2, _expr(infer_shapes, "P + S"), 8]
    assert _output_shapes(infer_shapes(model)) == {
        "y": ["B", "S", 32],
        "present_k": cache,
        "present_v": cache,
    }


# ---------------------------------------------------------------------------
# Values and types in control-flow bodies
# ---------------------------------------------------------------------------


def _branch(name: str, nodes: list[Any], output: str) -> Any:
    return helper.make_graph(nodes, name, [], [_untyped(output)])


@ENGINES
def test_outer_initializer_values_are_known_in_a_branch(infer_shapes: Callable) -> None:
    node = helper.make_node(
        "If",
        ["c"],
        ["y"],
        then_branch=_branch("t", [helper.make_node("Reshape", ["x", "target"], ["a"])], "a"),
        else_branch=_branch("e", [helper.make_node("Reshape", ["x", "target"], ["b"])], "b"),
    )
    model = _model(
        [node],
        [("c", TensorProto.BOOL, []), ("x", F, [6])],
        [("y", F)],
        initializers={"target": [2, 3]},
    )
    assert _output_shapes(infer_shapes(model)) == {"y": [2, 3]}


@ENGINES
def test_values_of_a_widening_pass_do_not_survive_it(infer_shapes: Callable) -> None:
    # The first pass infers the body with v: [1, 4], where Shape(v) is known.
    # v grows along axis 0, so the shape, and the scan output made from it,
    # must not keep the 1.
    body = helper.make_graph(
        [
            helper.make_node("Identity", ["cond_in"], ["cond_out"]),
            helper.make_node("Concat", ["v", "v"], ["v_out"], axis=0),
            helper.make_node("Shape", ["v"], ["dims"]),
            helper.make_node("ConstantOfShape", ["dims"], ["zeros"]),
        ],
        "body",
        [_untyped("i"), _untyped("cond_in"), _untyped("v")],
        [_untyped("cond_out"), _untyped("v_out"), _untyped("zeros")],
    )
    model = _model(
        [helper.make_node("Loop", ["m", ""], ["last", "stacked"], body=body)],
        [("m", TensorProto.INT64, []), ("x", F, [1, 4])],
        [("last", F), ("stacked", F)],
        initializers={"m": 3},
    )
    model.graph.node[0].input.append("x")
    assert _output_shapes(infer_shapes(model)) == {"last": ["?", 4], "stacked": [3, "?", 4]}


@ENGINES
def test_nested_body_sees_the_values_of_the_outer_body(infer_shapes: Callable) -> None:
    inner = helper.make_node(
        "If",
        ["cond_in"],
        ["r"],
        then_branch=_branch("t", [helper.make_node("Reshape", ["x", "target"], ["a"])], "a"),
        else_branch=_branch("e", [helper.make_node("Reshape", ["x", "target"], ["b"])], "b"),
    )
    body = helper.make_graph(
        [helper.make_node("Identity", ["cond_in"], ["cond_out"]), inner],
        "body",
        [_untyped("i"), _untyped("cond_in")],
        [_untyped("cond_out"), _untyped("r")],
        initializer=[numpy_helper.from_array(np.array([3, 2], dtype=np.int64), name="target")],
    )
    model = _model(
        [helper.make_node("Loop", ["m", ""], ["y"], body=body)],
        [("m", TensorProto.INT64, []), ("x", F, [6])],
        [("y", F)],
        initializers={"m": 5},
    )
    assert _output_shapes(infer_shapes(model)) == {"y": [5, 3, 2]}


@ENGINES
def test_control_flow_without_a_body_is_not_inferred(infer_shapes: Callable) -> None:
    # An invalid If without branches: no types, not an empty list of them.
    model = _model([helper.make_node("If", ["c"], ["y"])], [("c", TensorProto.BOOL, [])], [("y", F)])
    assert _output_shapes(infer_shapes(model)) == {"y": None}


@ENGINES
def test_full_type_of_an_unknown_input_is_unknown(infer_shapes: Callable) -> None:
    # The sequence the SequenceAt reads has no known type; an unrelated model
    # value that happens to have the spec's input name does not stand in.
    graph = helper.make_graph(
        [
            helper.make_node("Custom", ["input_sequence"], ["s"], domain="com.example"),
            helper.make_node("SequenceAt", ["s", "p"], ["y"]),
        ],
        "g",
        [
            helper.make_tensor_sequence_value_info("input_sequence", F, [2, 3]),
            helper.make_tensor_value_info("p", TensorProto.INT64, []),
        ],
        [_untyped("y")],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.example", 1)],
    )
    assert infer_shapes(model).graph.output[0].type.WhichOneof("value") is None


@ENGINES
def test_type_list_does_not_apply_to_one_of_several_outputs(infer_shapes: Callable) -> None:
    constant = [helper.make_node("Constant", [], ["k"], value_float=1.0)]
    node = helper.make_node(
        "Two",
        ["c"],
        ["a", "b"],
        domain="com.example",
        then_branch=_branch("t", constant, "k"),
        else_branch=_branch("e", constant, "k"),
    )
    graph = helper.make_graph(
        [node],
        "g",
        [helper.make_tensor_value_info("c", TensorProto.BOOL, [])],
        [_untyped("a"), _untyped("b")],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.example", 1)],
    )
    embed_spec(
        model,
        "com.example",
        "Two",
        "rules { inputs c; outputs a, b; result a.onnx_type = if_output_types(); result b.type = type(c); }",
    )
    outputs = infer_shapes(model).graph.output
    assert outputs[0].type.WhichOneof("value") is None
    assert outputs[1].type.tensor_type.elem_type == TensorProto.BOOL


@ENGINES
def test_body_outputs_that_pass_a_value_through(infer_shapes: Callable) -> None:
    # The body returns its carried input unchanged, also as a scan output.
    loop_body = helper.make_graph(
        [], "body", [_untyped("i"), _untyped("cond_in"), _untyped("v")],
        [_untyped("cond_in"), _untyped("v"), _untyped("v")],
    )
    # The branches return values of the main graph, or their own initializers.
    outer_values = helper.make_node(
        "If", ["c"], ["y"], then_branch=_branch("t", [], "x"), else_branch=_branch("e", [], "z")
    )
    constants = [
        helper.make_graph(
            [], "const", [], [_untyped("k")],
            initializer=[numpy_helper.from_array(np.zeros(shape, dtype=np.float32), name="k")],
        )
        for shape in ((2, 3), (4, 3))
    ]
    initializers = helper.make_node(
        "If", ["c"], ["k_out"], then_branch=constants[0], else_branch=constants[1]
    )
    loop = helper.make_node("Loop", ["m", "", "x"], ["last", "stacked"], body=loop_body)
    model = _model(
        [loop, outer_values, initializers],
        [("c", TensorProto.BOOL, []), ("x", F, ["N", 3]), ("z", F, [5, 3])],
        [("last", F), ("stacked", F), ("y", F), ("k_out", F)],
        initializers={"m": 7},
    )
    assert _output_shapes(infer_shapes(model)) == {
        "last": ["N", 3],
        "stacked": [7, "N", 3],
        "y": ["?", 3],
        "k_out": ["?", 3],
    }


@ENGINES
def test_elements_of_a_sequence_do_not_share_an_unknown_dimension(infer_shapes: Callable) -> None:
    # The elements have 1 and 3 entries; their sum broadcasts. An equal name
    # for both would make the sum, and the concatenation of them, wrong.
    graph = helper.make_graph(
        [
            helper.make_node("SequenceConstruct", ["x"], ["s0"]),
            helper.make_node("SequenceInsert", ["s0", "y"], ["s"]),
            helper.make_node("SequenceAt", ["s", "i"], ["a"]),
            helper.make_node("SequenceAt", ["s", "j"], ["b"]),
            helper.make_node("Add", ["a", "b"], ["sum"]),
        ],
        "g",
        [
            helper.make_tensor_value_info("x", F, [1]),
            helper.make_tensor_value_info("y", F, [3]),
            helper.make_tensor_value_info("i", TensorProto.INT64, []),
            helper.make_tensor_value_info("j", TensorProto.INT64, []),
        ],
        [_untyped("a"), _untyped("b"), _untyped("sum")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    assert _output_shapes(infer_shapes(model)) == {"a": ["?"], "b": ["?"], "sum": ["?"]}


@ENGINES
@pytest.mark.parametrize(("levels", "known"), [(16, True), (17, False)])
def test_nesting_of_sequence_types_is_limited(
    infer_shapes: Callable, levels: int, known: bool
) -> None:
    # protobuf cannot read a model whose types nest too deeply.
    graph = helper.make_graph(
        [helper.make_node("Deep", ["x"], ["y"], domain="com.example")],
        "g",
        [helper.make_tensor_value_info("x", F, [2])],
        [_untyped("y")],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.example", 1)],
    )
    wraps = "".join(f"let t{k + 1} = wrap_sequence_type(t{k}); " for k in range(levels))
    embed_spec(
        model,
        "com.example",
        "Deep",
        f"rules {{ inputs x; outputs y; let t0 = full_type(x); {wraps}result y.onnx_type = t{levels}; }}",
    )
    inferred = ModelProto.FromString(infer_shapes(model).SerializeToString())
    tp = inferred.graph.output[0].type
    depth = 0
    while tp.HasField("sequence_type"):
        tp = tp.sequence_type.elem_type
        depth += 1
    assert depth == (levels if known else 0)


@ENGINES
def test_nesting_of_sequence_map_outputs_is_limited(infer_shapes: Callable) -> None:
    # The body of every node returns the sequence of the previous node, which
    # adds a level; without a limit protobuf could not read the result.
    nodes = [helper.make_node("SequenceConstruct", ["x"], ["s1"])]
    for k in range(1, 60):
        body = helper.make_graph([], "body", [_untyped("e")], [_untyped(f"s{k}")])
        nodes.append(helper.make_node("SequenceMap", ["s1"], [f"s{k + 1}"], body=body))
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("x", F, [2])],
        [_untyped("s16"), _untyped("s17")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    inferred = ModelProto.FromString(infer_shapes(model).SerializeToString())
    depths = []
    for output in inferred.graph.output:
        tp, depth = output.type, 0
        while tp.HasField("sequence_type"):
            tp = tp.sequence_type.elem_type
            depth += 1
        depths.append(depth)
    # A type that would nest too deeply stays unknown.
    assert depths == [16, 0]


def _sequence_model(
    nodes: list[Any],
    inputs: list[Any],
    initializers: list[TensorProto] | None = None,
) -> ModelProto:
    """A model whose *nodes* give the sequence ``s``, with two of its elements added."""
    graph = helper.make_graph(
        [
            *nodes,
            helper.make_node("SequenceAt", ["s", "i"], ["a"]),
            helper.make_node("SequenceAt", ["s", "j"], ["b"]),
            helper.make_node("Add", ["a", "b"], ["sum"]),
        ],
        "g",
        [
            *inputs,
            helper.make_tensor_value_info("i", TensorProto.INT64, []),
            helper.make_tensor_value_info("j", TensorProto.INT64, []),
        ],
        [_untyped("a"), _untyped("b"), _untyped("sum")],
        initializer=initializers or [],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])


@ENGINES
@pytest.mark.parametrize(
    ("shapes", "expected"),
    [
        ([["N", 3], ["N", 3]], ["N", 3]),
        ([[1, 4], [3, 4]], ["?", 4]),
        ([["N", 4], ["M", 4]], ["?", 4]),
        ([[1], [3, 4]], None),
        ([[1], None], None),
    ],
)
def test_sequence_construct_covers_all_inputs(
    infer_shapes: Callable, shapes: list[Any], expected: list[Any] | None
) -> None:
    names = [f"x{k}" for k in range(len(shapes))]
    model = _sequence_model(
        [helper.make_node("SequenceConstruct", names, ["s"])],
        [helper.make_tensor_value_info(n, F, s) for n, s in zip(names, shapes)],
    )
    inferred = infer_shapes(model)
    assert _output_shapes(inferred) == {"a": expected, "b": expected, "sum": expected}
    assert all(o.type.tensor_type.elem_type == F for o in inferred.graph.output)


@ENGINES
def test_sequence_construct_with_an_untyped_input(infer_shapes: Callable) -> None:
    # The other input still tells the element type.
    model = _sequence_model(
        [helper.make_node("SequenceConstruct", ["x", "y"], ["s"])],
        [_untyped("x"), helper.make_tensor_value_info("y", F, [2])],
    )
    inferred = infer_shapes(model)
    assert _output_shapes(inferred)["a"] is None
    assert inferred.graph.output[0].type.tensor_type.elem_type == F


@ENGINES
@pytest.mark.parametrize(
    ("dim", "split", "size"),
    [
        (4, [1, 3], "?"),
        (4, [2, 2], 2),
        ("N", [2], 2),
        ("N", [2, 2], "?"),
        # A scalar split leaves a smaller last part.
        (6, 2, 2),
        (5, 2, "?"),
        (5, 3, "?"),
        ("N", 2, "?"),
        (None, 2, "?"),
        (None, [2, 2], "?"),
        ("N", 1, 1),
    ],
)
def test_split_to_sequence_part_sizes(
    infer_shapes: Callable, dim: int | str | None, split: Any, size: int | str
) -> None:
    model = _sequence_model(
        [helper.make_node("SplitToSequence", ["x", "split"], ["s"], axis=1, keepdims=0)],
        [helper.make_tensor_value_info("x", F, [3, dim])],
        # keepdims has no effect with a split.
        [numpy_helper.from_array(np.array(split, dtype=np.int64), name="split")],
    )
    assert _output_shapes(infer_shapes(model)) == {k: [3, size] for k in ("a", "b", "sum")}


@ENGINES
@pytest.mark.parametrize("split_shape", [[], [2], None])
def test_split_to_sequence_with_unknown_split(
    infer_shapes: Callable, split_shape: list[int] | None
) -> None:
    model = _sequence_model(
        [helper.make_node("SplitToSequence", ["x", "split"], ["s"])],
        [
            helper.make_tensor_value_info("x", F, [4, 3]),
            helper.make_tensor_value_info("split", TensorProto.INT64, split_shape),
        ],
    )
    assert _output_shapes(infer_shapes(model)) == {k: ["?", 3] for k in ("a", "b", "sum")}


@ENGINES
@pytest.mark.parametrize(("keepdims", "expected"), [(1, [1, 3]), (0, [3])])
def test_split_to_sequence_without_split(
    infer_shapes: Callable, keepdims: int, expected: list[int]
) -> None:
    model = _sequence_model(
        [helper.make_node("SplitToSequence", ["x"], ["s"], keepdims=keepdims)],
        [helper.make_tensor_value_info("x", F, ["N", 3])],
    )
    assert _output_shapes(infer_shapes(model)) == {k: expected for k in ("a", "b", "sum")}


@ENGINES
@pytest.mark.parametrize("dim", [None, "N", 5])
def test_split_to_sequence_with_symbolic_scalar_split(
    infer_shapes: Callable, dim: int | str | None
) -> None:
    # The parts have A entries except for the last one.
    model = _sequence_model(
        [
            helper.make_node("Shape", ["y"], ["shape"]),
            helper.make_node("Gather", ["shape", "zero"], ["split"]),
            helper.make_node("SplitToSequence", ["x", "split"], ["s"]),
        ],
        [helper.make_tensor_value_info("x", F, [dim]), helper.make_tensor_value_info("y", F, ["A"])],
        [numpy_helper.from_array(np.array(0, dtype=np.int64), name="zero")],
    )
    assert _output_shapes(infer_shapes(model)) == {k: ["?"] for k in ("a", "b", "sum")}


@ENGINES
@pytest.mark.parametrize(
    ("type_result", "expected"),
    [
        ("", TensorProto.INT64),
        ("result Y.type = undefined;", TensorProto.UNDEFINED),
        ("result Y.type = type(Z);", TensorProto.UNDEFINED),
        ("result Y.type = type(X);", TensorProto.INT64),
    ],
)
def test_type_of_the_first_input_only_without_a_type_result(
    infer_shapes: Callable, type_result: str, expected: int
) -> None:
    """A ``.type`` result that gives no type leaves it open."""
    node = helper.make_node("Custom", ["x"], ["y"], domain="com.example")
    graph = helper.make_graph(
        [node],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.INT64, ["N", 3])],
        [helper.make_tensor_value_info("y", TensorProto.UNDEFINED, None)],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.example", 1)]
    )
    source = f"rules {{ inputs X, Z; outputs Y; result Y.shape = shape(X); {type_result} }}"
    embed_spec(model, "com.example", "Custom", source)
    inferred = infer_shapes(model)
    assert _output_shapes(inferred) == {"y": ["N", 3]}
    assert inferred.graph.output[0].type.tensor_type.elem_type == expected


@ENGINES
@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ("0, 5, 2", [2, 4, 6]),
        ("1, 5, 3", [3, 6]),
        ("1, -1, 2", [3, 5]),
        ("0, 5, 9", [2]),
        ("0, 5, 0", None),
        ("0, 5, -1", None),
    ],
)
def test_subshape_step(infer_shapes: Callable, args: str, expected: list[int] | None) -> None:
    node = helper.make_node("Custom", ["x"], ["y"], domain="com.example")
    graph = helper.make_graph(
        [node],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3, 4, 5, 6])],
        [helper.make_tensor_value_info("y", TensorProto.UNDEFINED, None)],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.example", 1)]
    )
    source = f"rules {{ inputs X; outputs Y; result Y.shape = subshape(shape(X), {args}); }}"
    embed_spec(model, "com.example", "Custom", source)
    assert _output_shapes(infer_shapes(model)) == {"y": expected}
