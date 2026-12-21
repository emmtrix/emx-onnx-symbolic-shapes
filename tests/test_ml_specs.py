"""Operators without an official backend test that infers their shapes.

The operators of ``ai.onnx.ml`` and a few of the default domain. onnx itself
infers only some of them. The expected shapes are those of a run with
ONNX Runtime where it has a kernel; where it contradicts the operator's
specification, the spec leaves the dimension or the shape unknown. Every case
runs against both engines and, when ``OTSL_CPP_INFER`` names its binary, the
C++ interpreter.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from onnx import AttributeProto, ModelProto, TensorProto, TypeProto, ValueInfoProto, defs, helper

from tests.test_symbolic_dims import ENGINES

F = TensorProto.FLOAT
D = TensorProto.DOUBLE
I32 = TensorProto.INT32
I64 = TensorProto.INT64
STR = TensorProto.STRING
ML = "ai.onnx.ml"

SPECS_DIR = Path(__file__).resolve().parent.parent / "otsl" / "specs"


def _tensor(elem_type: int, shape: list[int | str | None] | None) -> TypeProto:
    return helper.make_tensor_type_proto(elem_type, shape)


def _infer(
    infer_shapes: Callable,
    op_type: str,
    inputs: list[TypeProto],
    attrs: dict[str, Any],
    domain: str,
    outputs: int,
) -> list[TypeProto]:
    names = [f"x{k}" for k in range(len(inputs))]
    out_names = [f"y{k}" for k in range(outputs)]
    protos = [value for value in attrs.values() if isinstance(value, AttributeProto)]
    attrs = {name: value for name, value in attrs.items() if not isinstance(value, AttributeProto)}
    node = helper.make_node(op_type, names, out_names, domain=domain, **attrs)
    node.attribute.extend(protos)
    graph = helper.make_graph(
        [node],
        "g",
        [helper.make_value_info(name, tp) for name, tp in zip(names, inputs)],
        [ValueInfoProto(name=name) for name in out_names],
    )
    model: ModelProto = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid(ML, 3)],
        ir_version=10,
    )
    return [out.type for out in infer_shapes(model).graph.output]


def _describe(tp: TypeProto) -> Any:
    """(element type, dimensions) of a tensor type, with ``None`` for what is unknown."""
    assert tp.WhichOneof("value") in (None, "tensor_type")
    tensor = tp.tensor_type
    if not tensor.HasField("shape"):
        return tensor.elem_type, None
    return tensor.elem_type, [
        d.dim_value if d.HasField("dim_value") else d.dim_param or None for d in tensor.shape.dim
    ]


L2 = {"classlabels_ints": [0, 1]}
L3 = {"classlabels_ints": [0, 1, 2]}
S3 = {"classlabels_strings": ["a", "b", "c"]}
S4 = {"classlabels_strings": ["a", "b", "c", "d"]}
SVC = {"vectors_per_class": [2, 2, 2]}
PROBA = {"prob_a": [0.1] * 6, "prob_b": [0.1] * 6}

# (id, op_type, domain, input types, attributes, expected outputs)
CASES: list[tuple[str, str, str, list[TypeProto], dict[str, Any], list[Any]]] = [
    ("globallppool", "GlobalLpPool", "", [_tensor(F, ["N", 3, 4, "W"])], {}, [(F, ["N", 3, 1, 1])]),
    (
        "maxroipool", "MaxRoiPool", "", [_tensor(F, [1, "C", 8, 8]), _tensor(F, ["R", 5])],
        {"pooled_shape": [2, 3]}, [(F, ["R", "C", 2, 3])],
    ),
    (
        "maxroipool_pooled_shape_length", "MaxRoiPool", "", [_tensor(F, [1, 3, 8, 8]), _tensor(F, [2, 5])],
        {"pooled_shape": [2]}, [(0, None)],
    ),
    (
        "maxroipool_pooled_shape_sign", "MaxRoiPool", "", [_tensor(F, [1, 3, 8, 8]), _tensor(F, [2, 5])],
        {"pooled_shape": [2, 0]}, [(0, None)],
    ),
    ("multinomial", "Multinomial", "", [_tensor(F, ["N", 3])], {}, [(I32, ["N", 1])]),
    (
        "multinomial_attributes", "Multinomial", "", [_tensor(F, [2, 3])],
        {"sample_size": 5, "dtype": I64}, [(I64, [2, 5])],
    ),
    ("randomnormal", "RandomNormal", "", [], {"shape": [2, 3]}, [(F, [2, 3])]),
    ("randomuniform_dtype", "RandomUniform", "", [], {"shape": [2], "dtype": D}, [(D, [2])]),
    (
        "randomnormal_scalar", "RandomNormal", "", [],
        {"shape": helper.make_attribute("shape", [], attr_type=AttributeProto.INTS)}, [(F, [])],
    ),
    ("randomnormal_negative_size", "RandomNormal", "", [], {"shape": [2, -3]}, [(0, None)]),
    ("randomuniform_negative_size", "RandomUniform", "", [], {"shape": [-1]}, [(0, None)]),
    ("randomnormallike", "RandomNormalLike", "", [_tensor(D, ["N", 3])], {}, [(D, ["N", 3])]),
    ("randomnormallike_dtype", "RandomNormalLike", "", [_tensor(I32, [2])], {"dtype": F}, [(F, [2])]),
    ("categorymapper_strings", "CategoryMapper", ML, [_tensor(STR, ["N", 2])], {}, [(I64, ["N", 2])]),
    ("categorymapper_ints", "CategoryMapper", ML, [_tensor(I64, [2])], {}, [(STR, [2])]),
    (
        "featurevectorizer", "FeatureVectorizer", ML, [_tensor(F, ["N", 3]), _tensor(F, ["N", 2])],
        {"inputdimensions": [3, 2]}, [(F, ["N", 5])],
    ),
    # The attribute counts, not the inputs (ONNX Runtime pads or cuts them).
    (
        "featurevectorizer_padding", "FeatureVectorizer", ML, [_tensor(I64, [2, 3]), _tensor(I64, [2, 2])],
        {"inputdimensions": [2, 4]}, [(F, [2, 6])],
    ),
    (
        "featurevectorizer_1d", "FeatureVectorizer", ML, [_tensor(F, [3]), _tensor(F, [1, 2])],
        {"inputdimensions": [3, 2]}, [(F, [1, 5])],
    ),
    ("featurevectorizer_no_widths", "FeatureVectorizer", ML, [_tensor(F, [2, 3])], {}, [(F, [2, None])]),
    ("imputer", "Imputer", ML, [_tensor(I64, ["N", 3])], {"imputed_value_int64s": [1]}, [(I64, ["N", 3])]),
    ("scaler", "Scaler", ML, [_tensor(I64, ["N", 3, 4])], {}, [(F, ["N", 3, 4])]),
    ("normalizer", "Normalizer", ML, [_tensor(D, ["N", 3])], {}, [(F, ["N", 3])]),
    ("normalizer_rank_3", "Normalizer", ML, [_tensor(F, [2, 3, 4])], {}, [(0, None)]),
    ("linearregressor", "LinearRegressor", ML, [_tensor(F, ["N", 3])], {}, [(F, ["N", 1])]),
    ("linearregressor_1d", "LinearRegressor", ML, [_tensor(F, [3])], {"targets": 2}, [(F, [1, 2])]),
    ("svmregressor", "SVMRegressor", ML, [_tensor(F, ["N", 3])], {}, [(F, ["N", 1])]),
    ("svmregressor_1d", "SVMRegressor", ML, [_tensor(F, [3])], {}, [(F, [1, 1])]),
    (
        "linearclassifier", "LinearClassifier", ML, [_tensor(F, ["N", 3])],
        {**L3, "intercepts": [0.0] * 3}, [(I64, ["N"]), (F, ["N", 3])],
    ),
    (
        "linearclassifier_binary", "LinearClassifier", ML, [_tensor(F, [2, 3])],
        {**L2, "intercepts": [0.0]}, [(I64, [2]), (F, [2, 2])],
    ),
    (
        "linearclassifier_1d_strings", "LinearClassifier", ML, [_tensor(F, [3])],
        {**S3, "intercepts": [0.0] * 3}, [(STR, [1]), (F, [1, 3])],
    ),
    (
        "linearclassifier_no_intercepts", "LinearClassifier", ML, [_tensor(F, [2, 3])],
        L3, [(I64, [2]), (F, [2, None])],
    ),
    (
        "onehotencoder", "OneHotEncoder", ML, [_tensor(I64, ["N", 3])],
        {"cats_int64s": [1, 2, 3, 4]}, [(F, ["N", 3, 4])],
    ),
    (
        "onehotencoder_strings", "OneHotEncoder", ML, [_tensor(STR, [2])],
        {"cats_strings": ["a", "b", "c"]}, [(F, [2, 3])],
    ),
    ("onehotencoder_no_categories", "OneHotEncoder", ML, [_tensor(I64, [2])], {}, [(0, None)]),
    (
        "onehotencoder_both_categories", "OneHotEncoder", ML, [_tensor(I64, [2])],
        {"cats_strings": ["a", "b"], "cats_int64s": [1]}, [(0, None)],
    ),
    ("svmclassifier_binary", "SVMClassifier", ML, [_tensor(F, ["N", 3])], L2, [(I64, ["N"]), (F, ["N", 2])]),
    ("svmclassifier_linear", "SVMClassifier", ML, [_tensor(F, [3])], S4, [(STR, [1]), (F, [1, 4])]),
    (
        "svmclassifier_one_vs_one", "SVMClassifier", ML, [_tensor(F, [2, 3])],
        {**S4, **SVC}, [(STR, [2]), (F, [2, 6])],
    ),
    (
        "svmclassifier_probabilities", "SVMClassifier", ML, [_tensor(F, [2, 3])],
        {**S4, **SVC, **PROBA}, [(STR, [2]), (F, [2, 4])],
    ),
    (
        "svmclassifier_one_label", "SVMClassifier", ML, [_tensor(F, [2, 3])],
        {"classlabels_ints": [0]}, [(I64, [2]), (F, [2, None])],
    ),
    (
        "treeensembleclassifier", "TreeEnsembleClassifier", ML, [_tensor(F, ["N", 3])],
        {"classlabels_int64s": [0, 1]}, [(I64, ["N"]), (F, ["N", 2])],
    ),
    (
        "treeensembleclassifier_strings", "TreeEnsembleClassifier", ML, [_tensor(F, [2, 3])],
        S3, [(STR, [2]), (F, [2, 3])],
    ),
    (
        "treeensembleclassifier_one_label", "TreeEnsembleClassifier", ML, [_tensor(F, [2, 3])],
        {"classlabels_int64s": [0]}, [(I64, [2]), (F, [2, None])],
    ),
    (
        "treeensembleregressor", "TreeEnsembleRegressor", ML, [_tensor(F, ["N", 3])],
        {"n_targets": 2}, [(F, ["N", 2])],
    ),
    ("treeensembleregressor_no_targets", "TreeEnsembleRegressor", ML, [_tensor(F, [2, 3])], {}, [(F, [2, None])]),
    (
        "dictvectorizer", "DictVectorizer", ML, [helper.make_map_type_proto(STR, _tensor(D, []))],
        {"string_vocabulary": ["a", "b"]}, [(D, None)],
    ),
    ("castmap", "CastMap", ML, [helper.make_map_type_proto(I64, _tensor(F, []))], {}, [(F, None)]),
    (
        "castmap_int64", "CastMap", ML, [helper.make_map_type_proto(I64, _tensor(F, []))],
        {"cast_to": "TO_INT64"}, [(I64, None)],
    ),
    (
        "castmap_string", "CastMap", ML, [helper.make_map_type_proto(I64, _tensor(F, []))],
        {"cast_to": "TO_STRING"}, [(STR, None)],
    ),
]


@ENGINES
@pytest.mark.parametrize(
    ("op_type", "domain", "inputs", "attrs", "expected"),
    [pytest.param(*case[1:], id=case[0]) for case in CASES],
)
def test_output_shapes(
    infer_shapes: Callable,
    op_type: str,
    domain: str,
    inputs: list[TypeProto],
    attrs: dict[str, Any],
    expected: list[Any],
) -> None:
    outputs = _infer(infer_shapes, op_type, inputs, attrs, domain, len(expected))
    assert [_describe(tp) for tp in outputs] == expected


@ENGINES
@pytest.mark.parametrize("unranked", ["Multinomial", "LinearRegressor", "TreeEnsembleRegressor", "SVMClassifier"])
def test_an_input_of_unknown_rank_leaves_the_node_uninferred_or_unshaped(
    infer_shapes: Callable, unranked: str
) -> None:
    domain = "" if unranked == "Multinomial" else ML
    (output,) = _infer(infer_shapes, unranked, [_tensor(F, None)], {}, domain, 1)
    assert _describe(output)[1] is None


@ENGINES
@pytest.mark.parametrize(
    ("attrs", "key_type"),
    [
        ({"classlabels_strings": ["a", "b", "c"]}, STR),
        ({"classlabels_int64s": [1, 2, 3]}, I64),
    ],
)
def test_zipmap_gives_a_sequence_of_maps(
    infer_shapes: Callable, attrs: dict[str, Any], key_type: int
) -> None:
    (output,) = _infer(infer_shapes, "ZipMap", [_tensor(F, ["N", 3])], attrs, ML, 1)
    assert output == helper.make_sequence_type_proto(
        helper.make_map_type_proto(key_type, _tensor(F, []))
    )


@ENGINES
@pytest.mark.parametrize("attrs", [{}, {"classlabels_strings": ["a"], "classlabels_int64s": [1]}])
def test_zipmap_needs_exactly_one_list_of_labels(infer_shapes: Callable, attrs: dict[str, Any]) -> None:
    (output,) = _infer(infer_shapes, "ZipMap", [_tensor(F, ["N", 3])], attrs, ML, 1)
    assert output.WhichOneof("value") is None


@ENGINES
@pytest.mark.parametrize(
    "tp",
    [
        _tensor(F, ["N", 3]),
        helper.make_sequence_type_proto(_tensor(I64, [2])),
        helper.make_map_type_proto(I64, _tensor(F, [])),
    ],
    ids=["tensor", "sequence", "map"],
)
def test_optional_wraps_its_input_or_the_type_attribute(infer_shapes: Callable, tp: TypeProto) -> None:
    (output,) = _infer(infer_shapes, "Optional", [tp], {}, "", 1)
    assert output == helper.make_optional_type_proto(tp)

    attr = AttributeProto(name="type", type=AttributeProto.TYPE_PROTO, tp=tp)
    node = helper.make_node("Optional", [], ["y"])
    node.attribute.append(attr)
    model = helper.make_model(
        helper.make_graph([node], "g", [], [ValueInfoProto(name="y")]),
        opset_imports=[helper.make_opsetid("", 21)],
        ir_version=10,
    )
    assert infer_shapes(model).graph.output[0].type == helper.make_optional_type_proto(tp)


@ENGINES
def test_fresh_names_avoid_those_of_a_type_attribute(infer_shapes: Callable) -> None:
    empty = helper.make_node("Optional", [], ["o"])
    names = [f"unk__{k}" for k in range(4)]
    empty.attribute.append(
        AttributeProto(name="type", type=AttributeProto.TYPE_PROTO, tp=_tensor(F, names))
    )
    scalar = _tensor(TensorProto.BOOL, [])
    body = helper.make_graph(
        [helper.make_node("Identity", ["ci"], ["co"]), helper.make_node("Identity", ["ci"], ["s"])],
        "body",
        [helper.make_tensor_value_info("i", I64, []), helper.make_value_info("ci", scalar)],
        [helper.make_value_info("co", scalar), helper.make_value_info("s", scalar)],
    )
    # The number of iterations is a fresh name.
    loop = helper.make_node("Loop", ["", "c"], ["y"], body=body)
    model = helper.make_model(
        helper.make_graph(
            [empty, helper.make_node("OptionalGetElement", ["o"], ["x"]), loop],
            "g",
            [helper.make_tensor_value_info("c", TensorProto.BOOL, [])],
            [ValueInfoProto(name="x"), ValueInfoProto(name="y")],
        ),
        opset_imports=[helper.make_opsetid("", 21)],
        ir_version=10,
    )
    x, y = (_describe(out.type)[1] for out in infer_shapes(model).graph.output)
    assert x == names
    assert len(y) == 1 and y[0] is not None and y[0] not in names


@ENGINES
def test_optional_nesting_is_limited(infer_shapes: Callable) -> None:
    """The limit counts maps, sequences and optionals alike."""
    tp = helper.make_map_type_proto(I64, _tensor(F, []))
    for _ in range(14):
        tp = helper.make_sequence_type_proto(tp)
    (output,) = _infer(infer_shapes, "Optional", [tp], {}, "", 1)
    assert output == helper.make_optional_type_proto(tp)
    (output,) = _infer(infer_shapes, "Optional", [helper.make_sequence_type_proto(tp)], {}, "", 1)
    assert output.WhichOneof("value") is None


def test_every_onnx_operator_has_a_spec() -> None:
    specs = {
        ("" if path.parent == SPECS_DIR else path.parent.name, path.stem)
        for path in SPECS_DIR.rglob("*.otsl")
    }
    missing = {
        (schema.domain, schema.name)
        for schema in defs.get_all_schemas_with_history()
        if (schema.domain, schema.name.lower()) not in specs
    }
    assert not missing
