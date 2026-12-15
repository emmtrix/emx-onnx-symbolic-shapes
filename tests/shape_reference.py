"""Per-test-case shape references for the official ONNX backend tests.

Every official test case has a reference file ``tests/reference/<kind>/<name>.json``
that states, for every named tensor of the model (graph inputs, node outputs
and graph outputs, initializers excluded), which type and shape shape
inference is expected to produce.  The files are maintained by hand: when an
implementation change intentionally changes a result, the reference is
updated in the same pull request (``python -m tests.update_shape_references``).

Inference runs on a *probe model* derived from the test case:

* shape-relevant inputs of the first test data set are injected as
  initializers (the same rule as the ``onnx.shape_inference`` comparison), and
* all ``value_info`` entries and the types of the graph outputs are removed,

so the result is what the engine derives itself, not what the model file
already declares.

Dimensions are written as an ``int``, a ``str`` or ``null``:

* names declared on the probe model's graph inputs (``dim_param``) are
  *fixed* and must match exactly;
* any other name is a *generated* unknown (for example ``unk__0``).  Generated
  names are compared up to a consistent renaming within a test case, so a
  different numbering is not a mismatch, but losing the information that two
  dimensions are the same unknown is;
* ``null`` is an anonymous unknown dimension.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
from onnx import ModelProto, TensorProto, TypeProto, numpy_helper

from tests.official_numerical_engine_suite import OfficialTestCase

REFERENCE_DIR = Path(__file__).resolve().parent / "reference"
REFERENCE_STATUS_PATH = (
    Path(__file__).resolve().parent / "data" / "shape_reference_status.json"
)
REFERENCE_FORMAT = "otsl-shape-reference"
REFERENCE_VERSION = 1

ENGINE_NAMES = ("numerical", "numpy", "sympy")

# Order in which mismatch categories are reported.
MISMATCH_CATEGORIES = (
    "missing",
    "extra",
    "type",
    "dtype",
    "rank",
    "conflict",
    "less_precise",
    "more_precise",
    "naming",
)

Tensors = dict[str, dict[str, Any]]
# ``"OK"`` or ``{category: [tensor names]}``; ``{"error": [exception type]}``
# when the comparison itself failed.
Result = str | dict[str, list[str]]

# Shape-relevant test inputs injected into the probe model: integer tensors
# and float tensors with at most this many elements.  Changing the rule
# changes what every reference describes; regenerate them if you do.
PROBE_MAX_FLOAT_ELEMENTS = 16


# ---------------------------------------------------------------------------
# Probe model
# ---------------------------------------------------------------------------


def reference_path(case: OfficialTestCase) -> Path:
    """Return the reference file path for *case*."""
    return REFERENCE_DIR / case.kind / f"{case.name}.json"


def build_probe_model(case: OfficialTestCase) -> ModelProto:
    """Return the model the reference describes (see module docstring)."""
    # Imported lazily: tests.test_numerical_engine collects the official
    # suite at import time.
    from tests.test_numerical_engine import _load_first_input_data_set, _load_model

    model = _load_model(case)
    _inject_probe_inputs(model, _load_first_input_data_set(model, case))
    del model.graph.value_info[:]
    for output in model.graph.output:
        output.type.Clear()
    return model


def _inject_probe_inputs(model: ModelProto, values: list[Any]) -> None:
    """Add shape-relevant test input values to *model* as initializers."""
    graph = model.graph
    existing = {init.name for init in graph.initializer}
    for value_info, value in zip(graph.input, values):
        if value_info.type.HasField("optional_type") or value_info.name in existing:
            continue
        if isinstance(value, np.generic):
            value = np.array(value)
        if not isinstance(value, np.ndarray):
            continue
        if value.dtype.kind in ("i", "u") or (
            value.dtype.kind == "f" and value.size <= PROBE_MAX_FLOAT_ELEMENTS
        ):
            graph.initializer.append(numpy_helper.from_array(value, name=value_info.name))


def fixed_dim_params(probe: ModelProto) -> frozenset[str]:
    """Return the ``dim_param`` names declared on the probe's graph inputs."""
    names: set[str] = set()
    for value_info in probe.graph.input:
        tensor_type = _tensor_type(value_info.type)
        if tensor_type is None or not tensor_type.HasField("shape"):
            continue
        for dim in tensor_type.shape.dim:
            if dim.WhichOneof("value") == "dim_param" and dim.dim_param:
                names.add(dim.dim_param)
    return frozenset(names)


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def build_report(probe: ModelProto, inferred: ModelProto) -> Tensors:
    """Describe every named tensor of *probe* as inferred in *inferred*."""
    graph = probe.graph
    initializers = {init.name for init in graph.initializer}
    output_names = {out.name for out in graph.output}
    inferred_types: dict[str, TypeProto] = {}
    for value_info in (
        list(inferred.graph.input)
        + list(inferred.graph.value_info)
        + list(inferred.graph.output)
    ):
        if value_info.type.WhichOneof("value") is not None:
            inferred_types[value_info.name] = value_info.type

    tensors: Tensors = {}

    def add(name: str, kind: str) -> None:
        if not name or name in initializers or name in tensors:
            return
        entry: dict[str, Any] = {"kind": kind}
        entry.update(describe_type(inferred_types.get(name)))
        tensors[name] = entry

    for value_info in graph.input:
        add(value_info.name, "input")
    for node in graph.node:
        for name in node.output:
            add(name, "output" if name in output_names else "internal")
    for value_info in graph.output:
        add(value_info.name, "output")
    return tensors


def describe_type(type_proto: TypeProto | None) -> dict[str, Any]:
    """Return the ``sequence`` / ``dtype`` / ``dims`` fields for a type."""
    if type_proto is None:
        return {}
    entry: dict[str, Any] = {}
    kind = type_proto.WhichOneof("value")
    if kind == "optional_type":
        type_proto = type_proto.optional_type.elem_type
        kind = type_proto.WhichOneof("value")
    if kind == "sequence_type":
        entry["sequence"] = True
        type_proto = type_proto.sequence_type.elem_type
    tensor_type = _tensor_type(type_proto)
    if tensor_type is None:
        return entry
    if tensor_type.elem_type != TensorProto.UNDEFINED:
        entry["dtype"] = TensorProto.DataType.Name(tensor_type.elem_type).lower()
    if tensor_type.HasField("shape"):
        dims: list[int | str | None] = []
        for dim in tensor_type.shape.dim:
            which = dim.WhichOneof("value")
            if which == "dim_value":
                dims.append(int(dim.dim_value))
            elif which == "dim_param" and dim.dim_param:
                dims.append(dim.dim_param)
            else:
                dims.append(None)
        entry["dims"] = dims
    return entry


def _tensor_type(type_proto: TypeProto) -> Any:
    kind = type_proto.WhichOneof("value")
    if kind == "tensor_type":
        return type_proto.tensor_type
    if kind == "sparse_tensor_type":
        return type_proto.sparse_tensor_type
    return None


# ---------------------------------------------------------------------------
# Engines
# ---------------------------------------------------------------------------


def engine_infer(engine: str) -> Callable[[ModelProto], ModelProto]:
    """Return the ``infer_shapes`` function of the named OTSL engine."""
    if engine == "numerical":
        from otsl.numerical_engine import infer_shapes
    elif engine == "numpy":
        from otsl.numpy_engine import infer_shapes
    elif engine == "sympy":
        from otsl.sympy_engine import infer_shapes
    else:
        raise ValueError(f"unknown engine {engine!r}")
    return infer_shapes


def compare_case_with_reference(case: OfficialTestCase, engine: str) -> Result:
    """Return ``OK`` or the mismatching tensors per category for one case.

    A failing comparison is reported by exception type only, so the frozen
    result does not depend on paths or other run-specific message text.
    """
    try:
        reference = load_reference(reference_path(case))
        probe = build_probe_model(case)
        inferred = engine_infer(engine)(copy.deepcopy(probe))
        actual = build_report(probe, inferred)
        return compare_reports(reference, actual, fixed_dim_params(probe))
    except Exception as exc:  # noqa: BLE001
        return {"error": [type(exc).__name__]}


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


class _Renaming:
    """Bijection between generated names of the reference and the result."""

    def __init__(self) -> None:
        self._forward: dict[str, str] = {}
        self._backward: dict[str, str] = {}

    def match(self, ref: str, act: str) -> bool:
        if ref in self._forward or act in self._backward:
            return self._forward.get(ref) == act and self._backward.get(act) == ref
        self._forward[ref] = act
        self._backward[act] = ref
        return True


def compare_reports(
    reference: Tensors,
    actual: Tensors,
    fixed: Iterable[str],
) -> Result:
    """Compare two reports; return ``OK`` or ``{category: [names]}``."""
    fixed = frozenset(fixed)
    renaming = _Renaming()
    found: dict[str, list[str]] = {category: [] for category in MISMATCH_CATEGORIES}

    for name in list(reference) + [n for n in actual if n not in reference]:
        category = _compare_tensor(
            reference.get(name, {}), actual.get(name, {}), fixed, renaming
        )
        if category is not None:
            found[category].append(name)

    mismatches = {category: names for category, names in found.items() if names}
    return mismatches or "OK"


def _compare_tensor(
    ref: dict[str, Any],
    act: dict[str, Any],
    fixed: frozenset[str],
    renaming: _Renaming,
) -> str | None:
    ref_info = {k: v for k, v in ref.items() if k != "kind"}
    act_info = {k: v for k, v in act.items() if k != "kind"}
    if not ref_info and not act_info:
        return None
    if not act_info:
        return "missing"
    if not ref_info:
        return "extra"
    if ref_info.get("sequence", False) != act_info.get("sequence", False):
        return "type"
    if ref_info.get("dtype") != act_info.get("dtype"):
        return "dtype"
    ref_dims = ref_info.get("dims")
    act_dims = act_info.get("dims")
    if ref_dims is None and act_dims is None:
        return None
    if ref_dims is None or act_dims is None or len(ref_dims) != len(act_dims):
        return "rank"

    less = more = conflict = naming = False
    for r, a in zip(ref_dims, act_dims):
        r_known = _is_known(r, fixed)
        a_known = _is_known(a, fixed)
        if r_known or a_known:
            if r == a:
                continue
            if r_known and a_known:
                conflict = True
            elif r_known:
                less = True
            else:
                more = True
        elif r is None or a is None:
            if r is not a:
                # A generated name carries more information than None.
                if r is None:
                    more = True
                else:
                    less = True
        elif not renaming.match(r, a):
            naming = True
    if conflict:
        return "conflict"
    if less and more:
        return "conflict"
    if less:
        return "less_precise"
    if more:
        return "more_precise"
    if naming:
        return "naming"
    return None


def _is_known(dim: int | str | None, fixed: frozenset[str]) -> bool:
    return isinstance(dim, int) or (isinstance(dim, str) and dim in fixed)


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def load_reference(path: Path) -> Tensors:
    """Load the tensors of a reference file."""
    with path.open("r", encoding="utf-8") as handle:
        document = json.load(handle)
    if document.get("format") != REFERENCE_FORMAT:
        raise ValueError(f"{path}: not an {REFERENCE_FORMAT} file")
    if document.get("version") != REFERENCE_VERSION:
        raise ValueError(f"{path}: unsupported version {document.get('version')!r}")
    return document["tensors"]


def dump_reference(case: OfficialTestCase, tensors: Tensors) -> str:
    """Serialize a reference file, one tensor per line."""
    lines = [
        "{",
        f'  "format": {json.dumps(REFERENCE_FORMAT)},',
        f'  "version": {REFERENCE_VERSION},',
        f'  "case": {json.dumps(case.case_id)},',
    ]
    if not tensors:
        lines.append('  "tensors": {}')
    else:
        lines.append('  "tensors": {')
        items = list(tensors.items())
        for index, (name, entry) in enumerate(items):
            ordered = {
                key: entry[key]
                for key in ("kind", "sequence", "dtype", "dims")
                if key in entry
            }
            comma = "," if index < len(items) - 1 else ""
            lines.append(f"    {json.dumps(name)}: {json.dumps(ordered)}{comma}")
        lines.append("  }")
    lines.append("}")
    return "\n".join(lines) + "\n"


def write_reference(case: OfficialTestCase, tensors: Tensors) -> Path:
    """Write the reference file of *case* and return its path."""
    path = reference_path(case)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump_reference(case, tensors), encoding="utf-8", newline="\n")
    return path


def load_reference_status(path: Path = REFERENCE_STATUS_PATH) -> dict[str, Any]:
    """Load the frozen per-case comparison results."""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
