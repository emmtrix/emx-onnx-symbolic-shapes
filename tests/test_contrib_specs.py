"""Compare both engines with ONNX Runtime on its contrib operators.

The reference ``tests/data/contrib_ort_reference.json`` is written by
``python -m tests.generate_contrib_ort_reference`` (needs onnxruntime); this
test only reads it. For every output of a case (``tests/contrib_ort_cases.py``):

- with a run result (concrete input shapes), the engine must give its type
  and its shape;
- otherwise (symbolic shapes, or an optional output the CPU kernel does not
  produce) the engine must agree with ONNX Runtime's static inference on the
  type and on every dimension that inference knows.

``DEVIATIONS`` lists the outputs where the engines know less than that
reference on purpose, with the reason.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from onnx import TensorProto

from otsl.numerical_engine import OtslNumericalShapeInferenceEngine
from otsl.sympy_engine import OtslSympyShapeInferenceEngine
from tests.contrib_ort_cases import CASES, CASES_BY_NAME, REFERENCE_PATH, ContribCase

ENGINES = {
    "numerical": OtslNumericalShapeInferenceEngine(),
    "sympy": OtslSympyShapeInferenceEngine(),
}

REFERENCE: dict[str, Any] = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))

# (case, output) -> (the engines' shape, reason). The engines' type still
# has to match.
_TOTAL_UNKNOWN = (
    "the cache length is max(past length, total_sequence_length) and the "
    "value of total_sequence_length is not known; ONNX Runtime's static "
    "inference assumes a shared buffer and keeps the past length"
)
_VALUE_DEPENDENT = "the number of unique values depends on the values of the input"
DEVIATIONS: dict[tuple[str, str], tuple[list[Any], str]] = {
    ("unique", "y"): ([None], _VALUE_DEPENDENT),
    ("unique", "counts"): ([None], _VALUE_DEPENDENT),
    ("groupqueryattention_total_unknown", "present_key"): ([1, 2, None, 8], _TOTAL_UNKNOWN),
    ("groupqueryattention_total_unknown", "present_value"): ([1, 2, None, 8], _TOTAL_UNKNOWN),
    ("groupqueryattention_symbolic", "present_key"): (["B", 2, None, 8], _TOTAL_UNKNOWN),
    ("groupqueryattention_symbolic", "present_value"): (["B", 2, None, 8], _TOTAL_UNKNOWN),
}

# Cases ONNX Runtime cannot load on the CPU provider (no kernel), so it
# gives no reference: the expected output type and shape. Where
# onnxruntime.tools.symbolic_shape_infer has a handler (BiasSplitGelu,
# GemmFastGelu, GroupNorm, SkipGroupNorm, RelativePositionBias,
# PackedAttention, PackedMultiHeadAttention, RemovePadding, RestorePadding,
# LongformerAttention, GemmFloat8) it gives the same shapes; NhwcConv follows that tool's channels-last weight layout
# (M, kernel..., C / group); MatMulInteger16 follows the schema's type
# constraint (uint32 for two uint16 inputs).
WITHOUT_ORT: dict[str, dict[str, tuple[str, list[Any]]]] = {
    "biasadd": {"y": ("FLOAT", [2, 3, 8])},
    "biasadd_symbolic": {"y": ("FLOAT", ["B", "S", 8])},
    "biasdropout": {"y": ("FLOAT", [2, 3, 8]), "mask": ("BOOL", [2, 3, 8])},
    "biassoftmax": {"y": ("FLOAT", [2, 3, 4, 5])},
    "biassplitgelu": {"y": ("FLOAT", [2, 4, 8])},
    "biassplitgelu_symbolic": {"y": ("FLOAT", ["N", "HW", 8])},
    "gemmfastgelu": {"y": ("FLOAT", [2, 4, 5])},
    "gemmfastgelu_symbolic": {"y": ("FLOAT", ["N", "HW", 5])},
    "groupnorm": {"y": ("FLOAT", [1, 4, 4, 8])},
    "matmulinteger16_uint16": {"y": ("UINT32", [2, 4])},
    "mulinteger": {"c": ("INT32", [2, 3])},
    # (1, 5, 5, 2) with a 3 x 3 kernel and strides (2, 1).
    "nhwcconv": {"y": ("FLOAT", [1, 2, 3, 4])},
    "relativepositionbias": {"y": ("FLOAT", [1, 2, 3, 5])},
    "skipgroupnorm": {"y": ("FLOAT", [1, 4, 4, 8]), "s": ("FLOAT", [1, 4, 4, 8])},
    "complexmul": {"c": ("FLOAT", [2, 3, 2])},
    "complexmulconj": {"c": ("FLOAT", [2, 3, 2])},
    # Shared cache buffer: present keeps the past shape.
    "decodermaskedselfattention": {"y": ("FLOAT", [2, 1, 8]), "present": ("FLOAT", [2, 2, 2, 10, 4])},
    "dequantizewithorder": {"y": ("FLOAT", [2, 3])},
    "fusedmatmulactivation": {"y": ("FLOAT", [2, 3, 5])},
    "gemmarotaryembedding": {"output1": ("FLOAT16", [2, 2, 3, 4]), "output2": ("FLOAT16", [2, 2, 3, 4])},
    "gemmfloat8": {"y": ("FLOAT", [3, 5])},
    "isallfinite": {"y": ("BOOL", [])},
    "longformerattention": {"y": ("FLOAT", [1, 4, 8])},
    "nhwcfusedconv": {"y": ("FLOAT", [1, 2, 3, 4])},
    "packedattention": {"y": ("FLOAT", [5, 8])},
    "packedmultiheadattention": {"y": ("FLOAT", [5, 8])},
    "packedmultiheadattention_packed_qkv": {"y": ("FLOAT", [5, 8])},
    "qlinearreducemean_keepdims_0": {"y": ("UINT8", [2, 4])},
    "qlinearreducemean_keepdims_1": {"y": ("UINT8", [2, 1, 4])},
    "quantizewithorder": {"y": ("INT8", [2, 3])},
    # The token count depends on the values of sequence_token_count.
    "removepadding": {
        "y": ("FLOAT", [None, 8]),
        "token_offset": ("INT32", [2, 4]),
        "cumulated_seq_len": ("INT32", [3]),
        "max_seq_len": ("INT32", [1]),
    },
    "restorepadding": {"y": ("FLOAT", [2, 4, 8])},
    "torchembedding": {"y": ("FLOAT", [2, 3, 4])},
}


def _engine_outputs(case: ContribCase, engine: Any) -> dict[str, tuple[str | None, list[Any] | None]]:
    inferred = engine.infer_shapes(case.model())
    result = {}
    for out in inferred.graph.output:
        tensor_type = out.type.tensor_type
        elem = TensorProto.DataType.Name(tensor_type.elem_type) if tensor_type.elem_type else None
        shape = None
        if tensor_type.HasField("shape"):
            shape = [
                d.dim_value if d.HasField("dim_value") else (d.dim_param or None)
                for d in tensor_type.shape.dim
            ]
        result[out.name] = (elem, shape)
    return result


def _expected(name: str, output: str) -> tuple[str, list[Any] | None, bool]:
    """(type, shape, exact): *exact* when the shape is a run result."""
    entry = REFERENCE["cases"][name]
    runtime = entry.get("runtime", {}).get("outputs", {})
    if runtime.get(output) is not None:
        return runtime[output]["type"], runtime[output]["shape"], True
    static = entry["static"][output]
    return static["type"], static["shape"], False


def test_reference_covers_all_cases() -> None:
    assert sorted(REFERENCE["cases"]) == sorted(CASES_BY_NAME)
    for name, entry in REFERENCE["cases"].items():
        if "load_error" in entry:
            assert name in WITHOUT_ORT, f"{name}: {entry['load_error']}"
        assert "runtime" not in entry or "error" not in entry["runtime"], (
            f"{name}: {entry['runtime']['error']}"
        )


@pytest.mark.parametrize("engine_name", sorted(ENGINES))
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_engine_matches_onnxruntime(case: ContribCase, engine_name: str) -> None:
    outputs = _engine_outputs(case, ENGINES[engine_name])
    if case.name in WITHOUT_ORT:
        for output, (elem, shape) in WITHOUT_ORT[case.name].items():
            assert outputs[output] == (elem, shape)
        return
    for output in case.outputs:
        elem, shape = outputs[output]
        expected_elem, expected_shape, exact = _expected(case.name, output)
        assert elem == expected_elem, f"{output}: type {elem} != {expected_elem}"
        deviation = DEVIATIONS.get((case.name, output))
        if deviation is not None:
            assert shape == deviation[0], f"{output}: {shape} (deviation: {deviation[1]})"
            continue
        if expected_shape is None:
            continue
        if exact:
            assert shape == expected_shape, f"{output}: {shape} != run {expected_shape}"
            continue
        assert shape is not None and len(shape) == len(expected_shape), (
            f"{output}: {shape} != static {expected_shape}"
        )
        for got, want in zip(shape, expected_shape):
            if want is not None:
                assert got == want, f"{output}: {shape} != static {expected_shape}"


def test_deviations_are_less_precise_than_the_reference() -> None:
    """A deviation only leaves dimensions unknown; it never contradicts ONNX Runtime."""
    for (name, output), (shape, _reason) in DEVIATIONS.items():
        entry = REFERENCE["cases"][name]
        for source in (entry["static"].get(output), entry.get("runtime", {}).get("outputs", {}).get(output)):
            if source is None or source["shape"] is None:
                continue
            assert len(shape) == len(source["shape"])
            for got, want in zip(shape, source["shape"]):
                assert got is None or got == want, (name, output, shape, source["shape"])


@pytest.mark.parametrize("engine_name", sorted(ENGINES))
def test_matmulnbits_rejects_a_known_size_other_than_k(engine_name: str) -> None:
    """A last dimension of A that is known and not K leaves the node uninferred."""
    case = CASES_BY_NAME["matmulnbits"]
    bad = ContribCase(
        "matmulnbits_wrong_k",
        case.op_type,
        case.domain,
        [("a", TensorProto.FLOAT, [2, 3, 10]), *case.inputs[1:]],
        case.outputs,
        attrs=case.attrs,
    )
    assert _engine_outputs(bad, ENGINES[engine_name]) == {"y": (None, None)}
