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

import dataclasses
import json
from typing import Any

import onnx
import pytest
from onnx import TensorProto, helper

from otsl.numerical_engine import OtslNumericalShapeInferenceEngine
from otsl.sympy_engine import OtslSympyShapeInferenceEngine
from tests import cpp_interpreter
from tests.contrib_ort_cases import CASES, CASES_BY_NAME, MICROSOFT, REFERENCE_PATH, ContribCase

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
_VALUE_DEPENDENT = "the size depends on the values of the inputs"
_VOCAB_UNKNOWN = "without the vocab_size attribute only the decoder subgraph tells the vocabulary size"
DEVIATIONS: dict[tuple[str, str], tuple[list[Any], str]] = {
    ("unique", "y"): ([None], _VALUE_DEPENDENT),
    ("unique", "counts"): ([None], _VALUE_DEPENDENT),
    ("groupqueryattention_total_unknown", "present_key"): ([1, 2, None, 8], _TOTAL_UNKNOWN),
    ("groupqueryattention_total_unknown", "present_value"): ([1, 2, None, 8], _TOTAL_UNKNOWN),
    ("groupqueryattention_symbolic", "present_key"): (["B", 2, None, 8], _TOTAL_UNKNOWN),
    ("groupqueryattention_symbolic", "present_value"): (["B", 2, None, 8], _TOTAL_UNKNOWN),
    ("beamsearch", "scores"): ([4, 2, 4, None], _VOCAB_UNKNOWN),
    ("beamsearch_unknown_length", "sequences"): ([2, None, None], _VALUE_DEPENDENT),
    ("beamsearch_unknown_length", "sequences_scores"): ([2, None], _VALUE_DEPENDENT),
    ("beamsearch_unknown_length", "scores"): ([None, 2, None, None], _VALUE_DEPENDENT),
    ("greedysearch_unknown_length", "sequences"): ([2, None], _VALUE_DEPENDENT),
    ("sampling_unknown_length", "sequences"): ([2, None], _VALUE_DEPENDENT),
    ("bifurcationdetector", "tokens"): ([None], _VALUE_DEPENDENT),
    ("dynamictimewarping", "y"): ([2, None], _VALUE_DEPENDENT),
    ("tokenizer", "y"): ([2, 3, None], _VALUE_DEPENDENT),
    ("tokenizer_1d", "y"): ([3, None], _VALUE_DEPENDENT),
}

# Cases ONNX Runtime cannot load on the CPU provider (no kernel), so it
# gives no reference: the expected output type and shape. Where
# onnxruntime.tools.symbolic_shape_infer has a handler (BiasSplitGelu,
# GemmFastGelu, GroupNorm, SkipGroupNorm, RelativePositionBias,
# PackedAttention, PackedMultiHeadAttention, RemovePadding, RestorePadding,
# LongformerAttention, GemmFloat8) it gives the same shapes; NhwcConv follows that tool's channels-last weight layout
# (M, kernel..., C / group); MatMulInteger16 follows the schema's type
# constraint (uint32 for two uint16 inputs).
WITHOUT_ORT: dict[str, dict[str, tuple[str | None, list[Any] | None]]] = {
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
    "bitmaskdropout": {"y": ("FLOAT", [2, 7, 5]), "mask": ("UINT32", None)},
    "bitmaskbiasdropout": {"y": ("FLOAT", [2, 7, 5]), "mask": ("UINT32", None)},
    "decoderattention": {"y": ("FLOAT", [3, 2, 8]), "key_cache": ("FLOAT", [2, 2, None, 4]), "value_cache": ("FLOAT", [2, 2, None, 4])},
    "gatedrelativepositionbias": {"y": ("FLOAT", [2, 2, 3, 3])},
    "qorderedgelu": {"y": ("INT8", [2, 3, 8])},
    "qorderedlayernormalization": {"y": ("INT8", [2, 3, 8])},
    "qorderedmatmul": {"y": ("INT8", [2, 3, 5])},
    "rfft": {"y": ("FLOAT", [2, 5, 2])},
    "irfft": {"y": ("FLOAT", [2, 8])},
    "bitmaskdropout_symbolic": {"y": ("FLOAT", ["B", 7, 5]), "mask": ("UINT32", None)},
    "bitmaskbiasdropout_symbolic": {"y": ("FLOAT", ["B", 7, 5]), "mask": ("UINT32", None)},
    "decoderattention_symbolic": {"y": ("FLOAT", ["S", "B", 8]), "key_cache": ("FLOAT", ["B", 2, None, 4]), "value_cache": ("FLOAT", ["B", 2, None, 4])},
    "gatedrelativepositionbias_symbolic": {"y": ("FLOAT", ["B", 2, "S", "S"])},
    "qorderedgelu_symbolic": {"y": ("INT8", ["B", "S", 8])},
    "qorderedlayernormalization_symbolic": {"y": ("INT8", ["B", "S", 8])},
    "qorderedmatmul_symbolic": {"y": ("INT8", ["B", "S", 5])},
    "rfft_symbolic": {"y": ("FLOAT", ["B", 5, 2])},
    "irfft_symbolic": {"y": ("FLOAT", ["B", 8])},
    "bitmaskdropout_mask_size": {"y": ("FLOAT", [65]), "mask": ("UINT32", None)},
    "bitmaskdropout_empty": {"y": ("FLOAT", [0, 3]), "mask": ("UINT32", None)},
    "gatedrelativepositionbias_packed": {"y": ("FLOAT", [2, 2, 3, 3])},
    # The CPU kernel has the one-dimensional form only.
    "causalconvwithstate_2d": {"y": ("FLOAT", [2, 4, 6, 7]), "present": ("FLOAT", [2, 4, 6, 1])},
    "dequantizebfp": {"y": ("FLOAT", [2, 3])},
    "quantizebfp": {"y": ("UINT8", [None]), "shape": ("INT64", [2]), "strides": ("INT64", [2])},
    # Only on some processors.
    "matmulfpq4": {"y": ("FLOAT", [2, 3, 5])},
    "matmulnbitsmlp": {"y": ("FLOAT", [2, 3, 5])},
    "matmulnbitsmlp_skip": {"y": ("FLOAT", ["B", "S", 5]), "sum": ("FLOAT", ["B", "S", 8])},
    "matmulnbitsqkv": {"q": ("FLOAT", ["B", 3, 8]), "k": ("FLOAT", ["B", 3, 4]), "v": ("FLOAT", ["B", 3, 4]), "sum": ("FLOAT", ["B", 3, 8])},
    "pagedattention": {"y": ("FLOAT16", ["T", 16]), "key_out": ("FLOAT16", [16, 4, 2, 4]), "value_out": ("FLOAT16", [16, 4, 2, 4])},
    "pagedattention_packed": {"y": ("FLOAT16", [6, 16]), "key_out": ("FLOAT16", [16, 4, 2, 4]), "value_out": ("FLOAT16", [16, 4, 2, 4])},
    "qorderedattention": {"y": ("INT8", ["B", 3, 16])},
    "qorderedlongformerattention": {"y": ("INT8", ["B", 8, 16])},
    # The type is int32 or uint32; ONNX Runtime refuses an output without one.
    "reducesuminteger_keepdims_0": {"y": (None, [2, 4])},
    "reducesuminteger_keepdims_1": {"y": (None, [2, 1, 4])},
    # Nothing tells the type; ONNX Runtime fails without an input.
    "giventensorfill": {"y": (None, [2, 3])},
    "giventensorfill_like": {"y": ("FLOAT", [2, 3, 4])},
    "gruunit": {"y": ("FLOAT", [2, 4])},
    # Needs an encoder subgraph to load.
    "whisperbeamsearch": {
        "sequences": ("INT32", ["B", 3, 7]),
        "sequences_scores": ("FLOAT", ["B", 3]),
        "scores": ("FLOAT", [None, "B", 4, 10]),
        "cross_qk": ("FLOAT", ["B", 3, 6, None, None]),
        "non_speech_probs": ("FLOAT", ["B"]),
    },
    # The inferred shapes ONNX Runtime prints when a graph output declares another one.
    "efficientnms_trt": {
        "count": ("INT32", [2, 1]),
        "detections": ("FLOAT", [2, 7, 4]),
        "detection_scores": ("FLOAT", [2, 7]),
        "classes": ("INT32", [2, 7]),
    },
    "multilevelcropandresize_trt": {"y": ("FLOAT", [2, 50, 3, 5, 5])},
    "pyramidroialign_trt": {"y": ("FLOAT", [2, 50, 3, 5, 5])},
    "disentangledattention_trt": {"y": ("FLOAT", [2, "S", 4])},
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


@pytest.mark.skipif(cpp_interpreter.cpp_binary() is None, reason=f"{cpp_interpreter.BINARY_ENV} is not set")
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_cpp_interpreter_matches_the_numerical_engine(case: ContribCase) -> None:
    assert _engine_outputs(case, cpp_interpreter) == _engine_outputs(case, ENGINES["numerical"])


@pytest.mark.parametrize("engine_name", sorted(ENGINES))
@pytest.mark.parametrize("trans_b, columns", [(0, 5), (1, 4)])
def test_sparse_to_dense_matmul(engine_name: str, trans_b: int, columns: int) -> None:
    """The sparse operand gives the rows, which OTSL does not see."""
    graph = helper.make_graph(
        [helper.make_node("SparseToDenseMatMul", ["a", "b"], ["y"], domain=MICROSOFT, transB=trans_b)],
        "sparse",
        [
            helper.make_sparse_tensor_value_info("a", TensorProto.FLOAT, [3, 4]),
            helper.make_tensor_value_info("b", TensorProto.FLOAT, [4, 5]),
        ],
        [onnx.ValueInfoProto(name="y")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid(MICROSOFT, 1)])
    out = ENGINES[engine_name].infer_shapes(model).graph.output[0].type.tensor_type
    assert out.elem_type == TensorProto.FLOAT
    assert len(out.shape.dim) == 2
    assert not out.shape.dim[0].HasField("dim_value")
    assert out.shape.dim[1].dim_value == columns


@pytest.mark.parametrize("engine_name", sorted(ENGINES))
def test_dropped_operators_only_apply_up_to_opset_9(engine_name: str) -> None:
    case = dataclasses.replace(CASES_BY_NAME["affine"], opset=10)
    assert _engine_outputs(case, ENGINES[engine_name]) == {"y": (None, None)}


ALL_ENGINES = [
    *(pytest.param(engine, id=name) for name, engine in ENGINES.items()),
    pytest.param(
        cpp_interpreter,
        id="cpp",
        marks=pytest.mark.skipif(
            cpp_interpreter.cpp_binary() is None, reason=f"{cpp_interpreter.BINARY_ENV} is not set"
        ),
    ),
]


def _with_shape(name: str, index: int, shape: list[Any], **attrs: Any) -> ContribCase:
    """The case *name* with another shape of the input *index*."""
    case = CASES_BY_NAME[name]
    inputs = list(case.inputs)
    inputs[index] = (*inputs[index][:2], shape)
    return dataclasses.replace(case, inputs=inputs, attrs={**case.attrs, **attrs})


@pytest.mark.parametrize("engine", ALL_ENGINES)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(_with_shape("crop", 0, [1, 1, 8, 8], border=[5, 0, 6, 0]), id="crop_width"),
        pytest.param(_with_shape("crop", 0, [1, 1, 8, 8], border=[0, 5, 0, 6]), id="crop_height"),
        pytest.param(_with_shape("crop", 0, [1, 1, 8, 8], border=[1, 1, 3, 3], scale=[8, 7]), id="crop_scale_height"),
        pytest.param(_with_shape("crop", 0, [1, 1, 8, 8], border=[1, 1, 3, 3], scale=[7, 8]), id="crop_scale_width"),
        pytest.param(_with_shape("beamsearch", 0, [2, 9]), id="beamsearch_prompt_too_long"),
        pytest.param(_with_shape("irfft", 0, [3, 0, 2]), id="irfft_empty"),
        pytest.param(_with_shape("causalconvwithstate", 1, [4, 1, 0]), id="causalconvwithstate_empty_kernel"),
        pytest.param(_with_shape("gatedrelativepositionbias", 0, [5, 8]), id="packed_query_without_token_offset"),
    ],
)
def test_invalid_sizes_leave_the_node_uninferred(case: ContribCase, engine: Any) -> None:
    assert all(output == (None, None) for output in _engine_outputs(case, engine).values())


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_crop_scale_only_counts_from_the_left_and_top_border(engine: Any) -> None:
    """ONNX Runtime ignores the right and bottom border then."""
    case = _with_shape("crop", 0, [1, 1, 8, "W"], border=[1, 1, 3, 3], scale=[7, 7])
    assert _engine_outputs(case, engine) == {"y": ("FLOAT", [1, 1, 7, 7])}


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_open_result_type_keeps_the_declared_type(engine: Any) -> None:
    """The sum is int32 or uint32; the model's value_info tells which."""
    graph = helper.make_graph(
        [
            helper.make_node("ReduceSumInteger", ["x"], ["y"], domain=MICROSOFT, axes=[1], keepdims=0),
            helper.make_node("Abs", ["y"], ["z"]),
        ],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.UINT8, [2, 3])],
        [onnx.ValueInfoProto(name="z")],
        value_info=[helper.make_tensor_value_info("y", TensorProto.INT32, None)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid(MICROSOFT, 1)])
    out = engine.infer_shapes(model).graph.output[0].type.tensor_type
    assert out.elem_type == TensorProto.INT32
    assert [d.dim_value for d in out.shape.dim] == [2]
