"""OTSL specs embedded in an ONNX model for its custom operators."""

from __future__ import annotations

import pytest
from onnx import TensorProto, helper

import otsl
from otsl.embedding import embed_spec, embedded_specs, remove_spec
from otsl.lexer import LexError
from otsl.numerical_engine import OtslNumericalShapeInferenceEngine
from otsl.parser import ParseError
from otsl.sympy_engine import OtslSympyShapeInferenceEngine

ENGINES = {
    "numerical": OtslNumericalShapeInferenceEngine(),
    "sympy": OtslSympyShapeInferenceEngine(),
}

F = TensorProto.FLOAT

# A custom operator that stacks its input twice along a new first axis.
STACK2 = """
rules {
  inputs X;
  outputs Y;
  result Y.shape = concat([2], shape(X));
  result Y.type = type(X);
}
"""


def _model(op_type: str = "Stack2", domain: str = "com.example", opset: int = 1):
    node = helper.make_node(op_type, ["x"], ["y"], domain=domain)
    relu = helper.make_node("Relu", ["y"], ["z"])
    graph = helper.make_graph(
        [node, relu],
        "g",
        [helper.make_tensor_value_info("x", F, ["N", 3])],
        [helper.make_tensor_value_info("z", TensorProto.UNDEFINED, None)],
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(domain, opset)],
    )


def _shape(model, name: str):
    for vi in [*model.graph.value_info, *model.graph.output]:
        if vi.name == name:
            t = vi.type.tensor_type
            if not t.HasField("shape"):
                return t.elem_type, None
            return t.elem_type, [
                d.dim_value if d.HasField("dim_value") else (d.dim_param or None)
                for d in t.shape.dim
            ]
    return None


@pytest.mark.parametrize("engine_name", sorted(ENGINES))
def test_embedded_spec_infers_a_custom_operator(engine_name: str) -> None:
    model = _model()
    assert _shape(ENGINES[engine_name].infer_shapes(model), "z") == (0, None)
    embed_spec(model, "com.example", "Stack2", STACK2)
    inferred = ENGINES[engine_name].infer_shapes(model)
    assert _shape(inferred, "y") == (F, [2, "N", 3])
    # The node behind the custom operator is inferred from its result.
    assert _shape(inferred, "z") == (F, [2, "N", 3])


def test_embedded_spec_round_trips_through_serialization() -> None:
    model = _model()
    embed_spec(model, "com.example", "Stack2", STACK2)
    loaded = type(model).FromString(model.SerializeToString())
    assert [p.key for p in loaded.metadata_props] == ["otsl/com.example/Stack2"]
    assert _shape(otsl.infer_shapes(loaded), "y") == (F, [2, "N", 3])


@pytest.mark.parametrize("engine_name", sorted(ENGINES))
def test_embedded_spec_selects_blocks_by_the_domain_opset(engine_name: str) -> None:
    source = (
        "rules opset < 2 { inputs X; outputs Y; result Y.shape = shape(X); result Y.type = type(X); }\n"
        "rules opset >= 2 { inputs X; outputs Y; result Y.shape = [prod(shape(X))]; result Y.type = type(X); }"
    )
    for opset, expected in ((1, ["N", 3]), (2, [None])):
        model = _model(opset=opset)
        embed_spec(model, "com.example", "Stack2", source)
        shape = _shape(ENGINES[engine_name].infer_shapes(model), "y")[1]
        if engine_name == "sympy" and opset == 2:
            assert shape == ["3*N"]
        else:
            assert shape == expected


def test_embedded_spec_takes_the_place_of_a_bundled_one() -> None:
    # com.microsoft Gelu is bundled; the embedded spec wins for this model.
    model = _model("Gelu", "com.microsoft")
    assert _shape(otsl.infer_shapes(model), "y") == (F, ["N", 3])
    embed_spec(model, "com.microsoft", "Gelu", STACK2)
    assert _shape(otsl.infer_shapes(model), "y") == (F, [2, "N", 3])


def test_embed_replaces_and_remove_deletes() -> None:
    model = _model()
    model.metadata_props.add(key="author", value="me")
    embed_spec(model, "com.example", "Stack2", STACK2)
    embed_spec(model, "com.example", "stack2", STACK2.replace("[2]", "[4]"))
    assert [p.key for p in model.metadata_props] == ["author", "otsl/com.example/stack2"]
    assert _shape(otsl.infer_shapes(model), "y") == (F, [4, "N", 3])
    remove_spec(model, "com.example", "STACK2")
    assert [p.key for p in model.metadata_props] == ["author"]
    assert embedded_specs(model) == {}


@pytest.mark.parametrize(
    "domain", ["", "ai.onnx", "ai.onnx.ml", "ai.onnx.preview.training", "ai.onnx.training"]
)
def test_standard_domains_cannot_be_embedded(domain: str) -> None:
    with pytest.raises(ValueError, match="standard ONNX domain"):
        embed_spec(_model(), domain, "Relu", STACK2)


_DEEP = "rules { inputs X; outputs Y; let a = " + "(" * 3000 + "1" + ")" * 3000 + "; }"


def test_a_spec_that_nests_too_deeply_is_rejected() -> None:
    model = _model()
    with pytest.raises(ValueError, match="nests too deeply"):
        embed_spec(model, "com.example", "Stack2", _DEEP)
    model.metadata_props.add(key="otsl/com.example/Stack2", value=_DEEP)
    with pytest.raises(ValueError, match="nests too deeply"):
        embedded_specs(model)
    with pytest.warns(UserWarning, match="nests too deeply"):
        inferred = otsl.infer_shapes(model)
    assert _shape(inferred, "z") == (0, None)


def test_embed_rejects_a_spec_that_does_not_parse() -> None:
    model = _model()
    with pytest.raises(ParseError):
        embed_spec(model, "com.example", "Stack2", "rules { result }")
    with pytest.raises(LexError):
        embed_spec(model, "com.example", "Stack2", "rules { $ }")
    assert len(model.metadata_props) == 0


@pytest.mark.parametrize(
    "key, value",
    [
        ("otsl/com.example/Stack2", "rules { result }"),  # does not parse
        ("otsl/Relu", STACK2),  # no domain
        ("otsl//Relu", STACK2),  # default domain
        ("otsl/ai.onnx/Relu", STACK2),  # default domain
        ("otsl/ai.onnx.ml/TreeEnsemble", STACK2),  # standard domain
        ("otsl/com.example/a/b", STACK2),  # malformed
    ],
)
def test_invalid_entries(key: str, value: str) -> None:
    model = _model()
    model.metadata_props.add(key=key, value=value)
    with pytest.raises((ValueError, ParseError)):
        embedded_specs(model)
    with pytest.warns(UserWarning, match="Ignoring embedded spec"):
        assert embedded_specs(model, strict=False) == {}
    # Inference skips the invalid entry and still runs.
    with pytest.warns(UserWarning):
        inferred = otsl.infer_shapes(model)
    assert _shape(inferred, "z") == (0, None)


def test_duplicate_entries_for_one_operator() -> None:
    model = _model()
    model.metadata_props.add(key="otsl/com.example/Stack2", value=STACK2)
    model.metadata_props.add(key="otsl/com.example/stack2", value=STACK2)
    with pytest.raises(ValueError, match="Two embedded specs"):
        embedded_specs(model)
    with pytest.warns(UserWarning):
        specs = embedded_specs(model, strict=False)
    assert list(specs["com.example"]) == ["stack2"]
