"""Tests for the dimension algebras and their use by the engines."""

from __future__ import annotations

from typing import Any

import pytest
from onnx import TensorProto, helper

from otsl.dim_algebra import (
    NUMERICAL_ALGEBRA,
    NumericalDimAlgebra,
    current_algebra,
    use_algebra,
)
from otsl.numerical_engine import OtslNumericalShapeInferenceEngine, _execute_spec
from otsl.numpy_engine import OtslNumpyShapeInferenceEngine
from otsl.parser import parse

A = NUMERICAL_ALGEBRA


@pytest.mark.parametrize(
    ("op", "a", "b", "expected"),
    [
        ("add", 2, 3, 5),
        ("add", "N", 0, "N"),
        ("add", 0, "N", "N"),
        ("add", "N", 1, None),
        ("add", None, 0, None),
        ("sub", 5, 3, 2),
        ("sub", "N", 0, "N"),
        ("sub", "N", "N", 0),
        ("sub", "N", "M", None),
        ("sub", None, None, None),
        ("mul", 2, 3, 6),
        ("mul", "N", 1, "N"),
        ("mul", 1, "N", "N"),
        ("mul", "N", 0, 0),
        ("mul", None, 0, 0),
        ("mul", "N", 2, None),
        ("floordiv", 7, 2, 3),
        ("floordiv", "N", 1, "N"),
        ("floordiv", "N", 2, None),
    ],
)
def test_numerical_algebra_applies_only_exact_identities(
    op: str, a: Any, b: Any, expected: Any
) -> None:
    assert getattr(A, op)(a, b) == expected


def test_numerical_algebra_classifies_and_converts_dims() -> None:
    import numpy as np

    assert A.is_known(3) and A.is_known(np.int64(3))
    assert not A.is_known(True) and not A.is_known("N") and not A.is_known(None)
    assert A.is_name("N") and not A.is_name(3) and not A.is_name(None)
    assert A.is_symbolic_or_unknown(None) and A.is_symbolic_or_unknown("N")
    assert A.known(3) == 3 and A.name("N") == "N"
    assert A.names_in("N + 1") == {"N + 1"}
    assert A.to_onnx(np.int64(4)) == 4 and type(A.to_onnx(np.int64(4))) is int
    assert A.to_onnx("N") == "N"
    assert A.to_onnx(None) is None
    assert A.compare("==", "N", "N") and not A.compare("==", "N", 3)
    assert A.compare("<", 2, 3)
    assert A.truth(1) and not A.truth(0) and not A.truth([])


def test_use_algebra_restores_the_previous_algebra() -> None:
    other = NumericalDimAlgebra()
    assert current_algebra() is NUMERICAL_ALGEBRA
    with pytest.raises(RuntimeError):
        with use_algebra(other):
            assert current_algebra() is other
            raise RuntimeError
    assert current_algebra() is NUMERICAL_ALGEBRA


class _TermAlgebra(NumericalDimAlgebra):
    """Builds names such as ``N + 1`` and records what the engine asks."""

    label = "term"

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def known(self, value: int) -> Any:
        self.calls.append(("known", value))
        return value

    def name(self, text: str) -> Any:
        self.calls.append(("name", text))
        return text

    def truth(self, value: Any) -> bool:
        self.calls.append(("truth", value))
        return super().truth(value)

    def add(self, a: Any, b: Any) -> Any:
        if self.is_name(a) or self.is_name(b):
            return f"{a} + {b}"
        return super().add(a, b)

    def mul(self, a: Any, b: Any) -> Any:
        if self.is_name(a) or self.is_name(b):
            return f"{a}*{b}"
        return super().mul(a, b)

    def compare(self, op: str, a: Any, b: Any) -> Any:
        self.calls.append(("compare", op))
        return super().compare(op, a, b)

    def to_onnx(self, value: Any) -> int | str | None:
        self.calls.append(("to_onnx", value))
        return super().to_onnx(value)


_TERM_SPEC = """rules {
  inputs X;
  outputs Y;
  require dim(X, 1) == dim(X, 1) and dim(X, 2) == 3;
  let u = ?;
  result Y.shape = [dim(X, 0) + 1, dim(X, 1) * 2, u, prod(shape(X))];
  result Y.type = type(X);
}"""


@pytest.mark.parametrize(
    "engine_base",
    [OtslNumericalShapeInferenceEngine, OtslNumpyShapeInferenceEngine],
    ids=["numerical", "numpy"],
)
def test_engine_evaluates_with_its_dim_algebra(engine_base: type) -> None:
    algebra = _TermAlgebra()

    class TermEngine(engine_base):  # type: ignore[misc, valid-type]
        dim_algebra = algebra

    engine = TermEngine()
    engine._specs["relu"] = parse(_TERM_SPEC)
    graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", "M", 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
    )
    inferred = engine.infer_shapes(helper.make_model(graph))

    dims = inferred.graph.output[0].type.tensor_type.shape.dim
    # Arithmetic, fresh names and the ONNX boundary all go through the
    # algebra; ``prod`` multiplies with it too.
    assert [d.dim_param or d.dim_value for d in dims] == [
        "N + 1",
        "M*2",
        "unk__0",
        "1*N*M*3",
    ]
    assert ("name", "N") in algebra.calls and ("name", "unk__0") in algebra.calls
    assert ("known", 3) in algebra.calls
    assert ("compare", "==") in algebra.calls
    # ``and`` and ``require`` ask the algebra whether a value is true.
    assert [c for c in algebra.calls if c[0] == "truth"] == [("truth", True)] * 2
    assert ("to_onnx", "N + 1") in algebra.calls
    # The engine leaves the default algebra in effect afterwards.
    assert current_algebra() is NUMERICAL_ALGEBRA


def test_spec_execution_uses_the_algebra_in_effect() -> None:
    spec = parse("rules { inputs X; outputs Y; result Y.shape = [dim(X, 0) + 1]; }")
    shapes, _, _, _ = _execute_spec(spec, {"X": ["N"]}, {})
    assert shapes == {"Y": [None]}
    with use_algebra(_TermAlgebra()):
        shapes, _, _, _ = _execute_spec(spec, {"X": ["N"]}, {})
    assert shapes == {"Y": ["N + 1"]}
