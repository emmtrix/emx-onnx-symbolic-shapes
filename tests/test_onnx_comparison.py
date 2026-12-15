"""Tests for the comparison of engine results with ``onnx.shape_inference``."""

from __future__ import annotations

from onnx import TensorProto, helper

from tests.official_numerical_engine_suite import (
    declared_dim_params,
    first_output_mismatch,
)


def _tensor(*dims: int | str) -> dict:
    return {"kind": "tensor", "elem_type": "FLOAT", "shape": list(dims)}


def test_generated_names_are_compared_up_to_renaming() -> None:
    onnx_outputs = {"a": _tensor("unk__0", 3), "b": _tensor("unk__0")}
    otsl_outputs = {"a": _tensor("unk__5", 3), "b": _tensor("unk__5")}
    assert first_output_mismatch(onnx_outputs, otsl_outputs) is None


def test_engine_may_merge_onnx_names_or_know_the_value() -> None:
    onnx_outputs = {
        "a": _tensor("unk__0"),
        "b": _tensor("unk__1"),
        "c": _tensor("unk__2", "unk__2"),
    }
    otsl_outputs = {"a": _tensor("unk__0"), "b": _tensor("unk__0"), "c": _tensor(6, 6)}
    assert first_output_mismatch(onnx_outputs, otsl_outputs) is None


def test_engine_may_not_split_an_onnx_name() -> None:
    onnx_outputs = {"a": _tensor("unk__0"), "b": _tensor("unk__0")}
    otsl_outputs = {"a": _tensor("unk__0"), "b": _tensor("unk__1")}
    assert first_output_mismatch(onnx_outputs, otsl_outputs) == (
        "output 'b' mismatch: "
        'OTSL={"elem_type": "FLOAT", "kind": "tensor", "shape": ["unk__1"]} '
        'ONNX={"elem_type": "FLOAT", "kind": "tensor", "shape": ["unk__0"]}'
    )


def test_engine_may_not_drop_a_generated_name() -> None:
    assert first_output_mismatch({"a": _tensor("unk__0")}, {"a": _tensor("?")})


def test_declared_names_must_match_exactly() -> None:
    onnx_outputs = {"a": _tensor("N")}
    assert first_output_mismatch(onnx_outputs, {"a": _tensor("M")}, frozenset({"N"}))
    assert first_output_mismatch(onnx_outputs, {"a": _tensor(4)}, frozenset({"N"}))
    # A known value of onnx stays a known value.
    assert first_output_mismatch({"a": _tensor(4)}, {"a": _tensor("unk__0")})


def test_names_inside_composite_types_are_renamed() -> None:
    onnx_outputs = {"s": {"kind": "sequence", "elem": _tensor("unk__0")}}
    otsl_outputs = {"s": {"kind": "sequence", "elem": _tensor("unk__3")}}
    assert first_output_mismatch(onnx_outputs, otsl_outputs) is None


def test_declared_dim_params_reads_inputs_outputs_and_value_info() -> None:
    seq = helper.make_tensor_sequence_value_info("s", TensorProto.FLOAT, ["S"])
    graph = helper.make_graph(
        [],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 3]), seq],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["M", None])],
        value_info=[helper.make_tensor_value_info("t", TensorProto.FLOAT, ["K"])],
    )
    model = helper.make_model(graph)
    assert declared_dim_params(model) == {"N", "S", "M", "K"}


def test_declared_dim_params_reads_subgraphs() -> None:
    def branch(name: str, dim: str) -> object:
        return helper.make_graph(
            [helper.make_node("Identity", ["x"], [name])],
            name,
            [],
            [helper.make_tensor_value_info(name, TensorProto.FLOAT, [dim])],
        )

    node = helper.make_node(
        "If", ["c"], ["y"], then_branch=branch("t", "T"), else_branch=branch("e", "E")
    )
    graph = helper.make_graph(
        [node],
        "g",
        [helper.make_tensor_value_info("c", TensorProto.BOOL, [])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
    )
    assert declared_dim_params(helper.make_model(graph)) == {"T", "E"}
