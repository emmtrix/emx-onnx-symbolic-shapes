"""Tests for the OTSL sympy shape inference engine.

* :func:`parse_dim_param` and :class:`SympyDimAlgebra` on their own,
* the engine on hand-written models with symbolic dimensions,
* every ``onnx.backend.test`` case against ``onnx.shape_inference`` with the
  frozen result in ``tests/data/test_sympy_engine_expected.json``, without
  injecting the test's input data (``compare_official_case_without_inputs``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import sympy
from onnx import ModelProto, TensorProto, helper

from otsl.dim_algebra import use_algebra
from otsl.numerical_engine import (
    ConstraintViolation,
    _execute_spec,
    _merge_tensor_shapes,
)
from otsl.parser import parse
from otsl.sympy_engine import (
    SYMPY_ALGEBRA,
    OtslSympyShapeInferenceEngine,
    UndecidableComparison,
    dim_symbol,
    infer_shapes,
    parse_dim_param,
)
from tests.official_numerical_engine_suite import load_expected_results
from tests.test_numerical_engine import (
    OfficialCaseExpectation,
    build_case_expectations,
    compare_official_case_without_inputs,
)
from tests.test_numerical_engine import _OFFICIAL_CASES as OFFICIAL_CASES

EXPECTED_RESULTS_PATH = (
    Path(__file__).resolve().parent / "data" / "test_sympy_engine_expected.json"
)

A = SYMPY_ALGEBRA
N = dim_symbol("N")
M = dim_symbol("M")
F = TensorProto.FLOAT


# ---------------------------------------------------------------------------
# dim_param parser
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "N + 1",
        "2*N",
        "M*N",
        "N**2",
        "-M + N",
        "3 - N",
        "floor(N/2)",
        "ceiling(N/2)",
        "floor(N/2 - 3/2) + 1",
        "floor(-N/8) + 17",
        "Max(M, N)",
        "Min(M, N)",
        "Mod(N, 2)",
        "(M + 2)*(N + 1)",
    ],
)
def test_printed_expressions_are_parsed(text: str) -> None:
    expr = parse_dim_param(text)
    assert expr != dim_symbol(text)
    assert str(expr) == text
    assert A.to_onnx(expr) == text


def test_parsed_expression_uses_the_dimension_symbols() -> None:
    assert parse_dim_param("N + 1") == N + 1
    assert parse_dim_param("floor(N/2)") == sympy.floor(N / 2)


@pytest.mark.parametrize(
    "text",
    [
        "N",
        "batch",
        "unk__3",
        # Not sympy's printed form: kept as one name, spelled as written.
        "N+1",
        "batch-size",
        "batch size",
        "2 * N",
        # No name, or not integer-valued.
        "3",
        "-3",
        "N/2",
        # Not part of the grammar.
        "__import__('os').system('echo')",
        "exec(N)",
        "N.real",
        "N**99999999",
        "N**M",
        "floor(N",
        "N/(M - M)",
        "Max()",
        # Hostile input must not crash inference.
        "(" * 5000 + "N" + ")" * 5000,
        "(((2**64)**64)**64)**8*N",
        "N + " + "1 + " * 100 + "1",
    ],
)
def test_other_dim_params_are_opaque_names(text: str) -> None:
    assert parse_dim_param(text) == dim_symbol(text)
    assert A.to_onnx(A.name(text)) == text


# ---------------------------------------------------------------------------
# Algebra
# ---------------------------------------------------------------------------


def test_classification_and_conversion() -> None:
    assert A.is_known(3) and A.is_known(sympy.Integer(3)) and not A.is_known(True)
    assert not A.is_known(N) and not A.is_known(None)
    assert A.is_name(N) and A.is_name(N + 1) and not A.is_name(sympy.Integer(2))
    assert not A.is_name(None) and not A.is_name("N")
    # A constant that is not an integer is neither known nor a name.
    for constant in (sympy.Float(1.5), sympy.Rational(1, 2)):
        assert not A.is_known(constant) and not A.is_name(constant)
    assert A.names_in("N + unk__0") == {"N + unk__0", "unk__0", "N"}
    assert A.names_in("batch-size") == {"batch-size"}
    assert A.known(4) == 4 and isinstance(A.known(4), sympy.Integer)
    assert A.name("N") == N
    to_onnx = A.to_onnx(sympy.Integer(5))
    assert to_onnx == 5 and type(to_onnx) is int
    assert A.to_onnx(None) is None


def test_arithmetic_builds_expressions() -> None:
    assert A.add(N, 1) == N + 1
    assert A.sub(N, N) == 0 and A.is_known(A.sub(N, N))
    assert A.mul(2, N) == 2 * N
    assert A.floordiv(N, 2) == sympy.floor(N / 2)
    assert A.floordiv(7, 2) == 3
    assert A.floordiv(2 * N, 2) == N
    with pytest.raises(ZeroDivisionError):
        A.floordiv(N, 0)


@pytest.mark.parametrize(
    ("op", "a", "b", "expected"),
    [
        ("add", None, 0, None),
        ("add", None, 3, None),
        ("mul", None, 0, 0),
        ("mul", N, None, None),
        ("sub", None, None, None),
        ("floordiv", None, 1, None),
    ],
)
def test_unknown_operands_follow_the_numerical_identities(
    op: str, a: Any, b: Any, expected: Any
) -> None:
    assert getattr(A, op)(a, b) == expected


@pytest.mark.parametrize(
    ("op", "a", "b", "expected"),
    [
        ("==", N, N, True),
        ("==", N + 1, 1 + N, True),
        ("==", N, 3, False),
        ("==", N, M, False),
        ("==", 2 * sympy.floor(N / 2), N, False),
        ("!=", N, 3, True),
        ("==", [N, 3], [N, 3], True),
        ("==", [N, 3], [N, 4], False),
        ("==", "SAME_UPPER", "SAME_UPPER", True),
        (">", N + 1, N, True),
        (">=", N, 0, True),
        ("<", N, 0, False),
        ("<", 2, 3, True),
    ],
)
def test_comparisons(op: str, a: Any, b: Any, expected: bool) -> None:
    assert A.compare(op, a, b) is expected


@pytest.mark.parametrize(("op", "a", "b"), [(">", N, 0), ("<", N, M), (">=", N, 3)])
def test_undecidable_ordering_raises(op: str, a: Any, b: Any) -> None:
    with pytest.raises(UndecidableComparison):
        A.compare(op, a, b)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


def _model(
    nodes: list[Any],
    inputs: list[tuple[str, list[int | str] | None]],
    outputs: list[str],
    opset: int = 21,
) -> ModelProto:
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info(n, F, s) for n, s in inputs],
        [helper.make_tensor_value_info(n, F, None) for n in outputs],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])


def _output_shapes(model: ModelProto) -> dict[str, list[int | str] | None]:
    return {
        out.name: [
            d.dim_value if d.HasField("dim_value") else d.dim_param or "?"
            for d in out.type.tensor_type.shape.dim
        ]
        if out.type.tensor_type.HasField("shape")
        else None
        for out in model.graph.output
    }


def test_expressions_flow_into_later_nodes() -> None:
    model = _model(
        [
            helper.make_node("Tile", ["x", "r"], ["t"]),
            helper.make_node("Flatten", ["t"], ["y"], axis=0),
        ],
        [("x", ["N", 3]), ("r", [2])],
        ["t", "y"],
    )
    model.graph.initializer.append(
        helper.make_tensor("r", TensorProto.INT64, [2], [2, 1])
    )
    assert _output_shapes(infer_shapes(model)) == {"t": ["2*N", 3], "y": [1, "6*N"]}


def test_package_infer_shapes_is_the_sympy_engine() -> None:
    import otsl

    model = _model(
        [helper.make_node("Concat", ["a", "b"], ["y"], axis=0)],
        [("a", ["N"]), ("b", [3])],
        ["y"],
    )
    assert _output_shapes(otsl.infer_shapes(model)) == {"y": ["N + 3"]}


def test_importing_the_package_loads_no_engine_dependency() -> None:
    import subprocess
    import sys

    code = (
        "import sys, otsl; "
        "print(sorted(m for m in ('onnx', 'numpy', 'sympy') if m in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=Path(__file__).resolve().parent.parent,
    )
    assert out.stdout.strip() == "[]"


def test_expression_dim_params_are_read_back() -> None:
    # A written expression is read back as the same expression.
    model = _model(
        [
            helper.make_node("Tile", ["x", "r"], ["t"]),
            helper.make_node("Add", ["t", "y"], ["z"]),
        ],
        [("x", ["N", 3]), ("r", [2]), ("y", ["2*N", 1])],
        ["z"],
    )
    model.graph.initializer.append(
        helper.make_tensor("r", TensorProto.INT64, [2], [2, 1])
    )
    assert _output_shapes(infer_shapes(model)) == {"z": ["2*N", 3]}


def test_opaque_dim_params_keep_their_spelling() -> None:
    model = _model(
        [helper.make_node("Relu", ["x"], ["y"])],
        [("x", ["batch-size", "N+1", "seq len"])],
        ["y"],
    )
    assert _output_shapes(infer_shapes(model)) == {"y": ["batch-size", "N+1", "seq len"]}


def test_fresh_names_avoid_names_inside_expressions() -> None:
    # unk__0 is used inside the declared "unk__0 + 1", so ``?`` must not
    # issue it again.
    model = _model(
        [helper.make_node("NonZero", ["x"], ["y"])],
        [("x", ["unk__0 + 1"])],
        ["y"],
    )
    engine = OtslSympyShapeInferenceEngine()
    engine._specs[""]["nonzero"] = parse(
        "rules {\n  inputs X;\n  outputs Y;\n"
        "  result Y.shape = [rank(X), ?];\n  result Y.type = type(X);\n}"
    )
    assert _output_shapes(engine.infer_shapes(model)) == {"y": [1, "unk__1"]}


def test_only_bare_unknown_names_are_merge_placeholders() -> None:
    unk = dim_symbol("unk__0")
    with use_algebra(SYMPY_ALGEBRA):
        # A bare ``unk__N`` gives way to the other side ...
        assert _merge_tensor_shapes([unk, 3], [N, 3]) == [N, 3]
        # ... an expression that contains one does not.
        assert _merge_tensor_shapes([unk + 1], [N]) == [None]
        assert _merge_tensor_shapes([2 * unk], [N]) == [None]


def test_inference_is_deterministic() -> None:
    model = _model(
        [helper.make_node("SpaceToDepth", ["x"], ["y"], blocksize=2)],
        [("x", ["N", "C", "H", 6])],
        ["y"],
    )
    first = _output_shapes(infer_shapes(model))
    assert first == _output_shapes(infer_shapes(model))
    assert first == {"y": ["N", "4*C", "floor(H/2)", 3]}


def _relu_with(statements: str) -> Any:
    return parse(
        "rules {\n  inputs X;\n  outputs Y;\n"
        + statements
        + "\n  result Y.shape = shape(X);\n  result Y.type = type(X);\n}"
    )


def test_decided_require_on_expressions_holds() -> None:
    engine = OtslSympyShapeInferenceEngine()
    engine._specs[""]["relu"] = _relu_with(
        "  require dim(X, 0) + 1 > dim(X, 0);\n  require dim(X, 0) >= 0;"
    )
    model = _model([helper.make_node("Relu", ["x"], ["y"])], [("x", ["N"])], ["y"])
    assert _output_shapes(engine.infer_shapes(model)) == {"y": ["N"]}


def test_undecidable_require_is_skipped_at_model_level() -> None:
    # Like a name compared with ``<`` in the numerical engine (RFC 12, 17).
    engine = OtslSympyShapeInferenceEngine()
    engine._specs[""]["relu"] = _relu_with("  require dim(X, 0) > 2;")
    model = _model([helper.make_node("Relu", ["x"], ["y"])], [("x", ["N"])], ["y"])
    assert _output_shapes(engine.infer_shapes(model)) == {"y": ["N"]}


def test_decided_false_require_is_a_constraint_violation() -> None:
    spec = _relu_with("  require dim(X, 0) + 1 <= dim(X, 0);")
    with use_algebra(SYMPY_ALGEBRA), pytest.raises(ConstraintViolation):
        _execute_spec(spec, {"X": [N]}, {})
    # At model level, a violated constraint leaves the node uninferred.
    engine = OtslSympyShapeInferenceEngine()
    engine._specs[""]["relu"] = spec
    model = _model([helper.make_node("Relu", ["x"], ["y"])], [("x", ["N"])], ["y"])
    assert _output_shapes(engine.infer_shapes(model)) == {"y": None}


# ---------------------------------------------------------------------------
# Official ONNX backend cases
# ---------------------------------------------------------------------------

SYMPY_ENGINE = OtslSympyShapeInferenceEngine()
if EXPECTED_RESULTS_PATH.exists():
    _EXPECTED_RESULTS = load_expected_results(EXPECTED_RESULTS_PATH)
    _CASE_EXPECTATIONS = build_case_expectations(OFFICIAL_CASES, _EXPECTED_RESULTS)
else:
    _EXPECTED_RESULTS = {"suite": {"case_count": 0}, "tests": {}}
    _CASE_EXPECTATIONS = []


def compare_official_case_with_onnx_sympy(case: Any) -> str:
    """Return ``OK`` or a deterministic error string for one official test."""
    return compare_official_case_without_inputs(case, SYMPY_ENGINE)


def test_expected_results_cover_all_official_cases() -> None:
    assert EXPECTED_RESULTS_PATH.exists()
    assert _EXPECTED_RESULTS["suite"]["case_count"] == len(OFFICIAL_CASES)
    assert {case.case_id for case in OFFICIAL_CASES} == set(_EXPECTED_RESULTS["tests"])


@pytest.mark.parametrize(
    "expectation",
    [pytest.param(e, id=e.case.case_id) for e in _CASE_EXPECTATIONS],
)
def test_otsl_sympy_vs_onnx(expectation: OfficialCaseExpectation) -> None:
    actual = compare_official_case_with_onnx_sympy(expectation.case)
    assert actual == expectation.expected_comparison_result, (
        f"{expectation.case.case_id}: "
        f"expected {expectation.expected_comparison_result!r}, got {actual!r}"
    )
