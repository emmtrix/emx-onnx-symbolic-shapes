"""Regression tests for symbolic (``dim_param``) and unknown dimensions.

These cases are not covered by the official ONNX backend suite, which only
uses concrete shapes.  Every test runs against both reference engines.
"""

from __future__ import annotations

from typing import Any, Callable

import pytest
from onnx import ModelProto, TensorProto, helper

from otsl.numerical_engine import _execute_spec
from otsl.numerical_engine import infer_shapes as numerical_infer_shapes
from otsl.numpy_engine import infer_shapes as numpy_infer_shapes
from otsl.parser import parse

ENGINES = pytest.mark.parametrize(
    "infer_shapes",
    [numerical_infer_shapes, numpy_infer_shapes],
    ids=["numerical", "numpy"],
)


def _model(
    nodes: list[Any],
    inputs: list[tuple[str, int, list[int | str] | None]],
    outputs: list[tuple[str, int]],
    opset: int = 21,
) -> ModelProto:
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info(n, t, s) for n, t, s in inputs],
        [helper.make_tensor_value_info(n, t, None) for n, t in outputs],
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
    assert _output_shapes(infer_shapes(model)) == {"y": ["N", "?"]}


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
    assert _output_shapes(infer_shapes(model)) == {"y": [0, "?"]}


@ENGINES
def test_space_to_depth_symbolic_channels(infer_shapes: Callable) -> None:
    model = _model(
        [helper.make_node("SpaceToDepth", ["x"], ["y"], blocksize=2)],
        [("x", F, ["N", "C", 4, 6])],
        [("y", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {"y": ["N", "?", 2, 3]}


@ENGINES
def test_depth_to_space_symbolic_spatial(infer_shapes: Callable) -> None:
    model = _model(
        [helper.make_node("DepthToSpace", ["x"], ["y"], blocksize=2)],
        [("x", F, [1, 8, "H", 3])],
        [("y", F)],
    )
    assert _output_shapes(infer_shapes(model)) == {"y": [1, 2, "?", 6]}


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
