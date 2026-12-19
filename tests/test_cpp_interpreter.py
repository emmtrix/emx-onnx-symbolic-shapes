"""Compare the C++ OTSL interpreter with the numerical engine.

Skipped unless ``OTSL_CPP_INFER`` names the ``otsl_infer`` binary
(``cpp/README.md``).  On every official ONNX backend test the interpreter,
running inside onnx's C++ ``InferShapes``, must reach the same shape
reference result as the numerical engine, except for the differences frozen
in ``tests/data/cpp_interpreter_status.json``.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import onnx
import pytest
from onnx import TensorProto, helper

from otsl.embedding import embed_spec
from tests.cpp_interpreter import (
    BINARY_ENV,
    compare_cases_with_reference,
    cpp_binary,
    load_cpp_status,
    run_batch,
)
from tests.official_numerical_engine_suite import collect_official_test_cases
from tests.shape_reference import load_reference_status

BINARY = cpp_binary()

pytestmark = pytest.mark.skipif(BINARY is None, reason=f"{BINARY_ENV} is not set")


def test_cpp_interpreter_matches_numerical_engine(tmp_path: Path) -> None:
    assert BINARY is not None
    cases = collect_official_test_cases()
    numerical = load_reference_status()["cases"]
    status = load_cpp_status()
    assert status["case_count"] == len(cases)
    deviations = status["deviations"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        results = compare_cases_with_reference(BINARY, cases, tmp_path)
    changed = {
        case_id: (deviations.get(case_id, numerical[case_id]["numerical"]), result)
        for case_id, result in results.items()
        if result != deviations.get(case_id, numerical[case_id]["numerical"])
    }
    assert changed == {}, "frozen vs. now; regenerate with python -m tests.generate_cpp_interpreter_status"


def _custom_op_model() -> onnx.ModelProto:
    node = helper.make_node("Window", ["x"], ["y"], domain="com.example", size=3)
    graph = helper.make_graph(
        [node],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 10])],
        [helper.make_tensor_value_info("y", TensorProto.UNDEFINED, None)],
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.example", 1)],
    )


def _output_dims(model: onnx.ModelProto) -> tuple[int, list[int | str]]:
    tensor_type = model.graph.output[0].type.tensor_type
    dims = [d.dim_value if d.HasField("dim_value") else d.dim_param for d in tensor_type.shape.dim]
    return tensor_type.elem_type, dims


def test_cpp_interpreter_uses_embedded_spec(tmp_path: Path) -> None:
    assert BINARY is not None
    model = _custom_op_model()
    embed_spec(
        model,
        "com.example",
        "Window",
        """
        rules {
          inputs x;
          outputs y;
          attributes size;
          require rank(x) == 2;
          result y.shape = [dim(x, 0), dim(x, 1) - attribute("size", 1) + 1];
          result y.type = type(x);
        }
        """,
    )
    src, dst = tmp_path / "in.onnx", tmp_path / "out.onnx"
    onnx.save(model, src)
    line = run_batch(BINARY, [(src, dst)])[str(src)]
    assert line["evaluated"] == 1
    assert _output_dims(onnx.load(dst)) == (TensorProto.FLOAT, ["N", 8])


def test_cpp_interpreter_skips_custom_op_without_spec(tmp_path: Path) -> None:
    assert BINARY is not None
    src, dst = tmp_path / "in.onnx", tmp_path / "out.onnx"
    onnx.save(_custom_op_model(), src)
    line = run_batch(BINARY, [(src, dst)])[str(src)]
    assert "error" not in line
    assert not onnx.load(dst).graph.output[0].type.tensor_type.HasField("shape")


def test_cpp_interpreter_fresh_dims_give_way_to_names(tmp_path: Path) -> None:
    # A fresh `?` dimension, written as a generated name, still counts as an
    # unknown placeholder for later nodes: Concat keeps the real name N.
    assert BINARY is not None
    nodes = [
        helper.make_node("Fresh", ["x"], ["f"], domain="com.example"),
        helper.make_node("Concat", ["f", "x"], ["y"], axis=1),
    ]
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 2])],
        [helper.make_tensor_value_info("y", TensorProto.UNDEFINED, None)],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.example", 1)],
    )
    embed_spec(
        model,
        "com.example",
        "Fresh",
        "rules { inputs x; outputs y; result y.shape = [?, 1]; result y.type = type(x); }",
    )
    src, dst = tmp_path / "in.onnx", tmp_path / "out.onnx"
    onnx.save(model, src)
    run_batch(BINARY, [(src, dst)])
    assert _output_dims(onnx.load(dst)) == (TensorProto.FLOAT, ["N", 3])
