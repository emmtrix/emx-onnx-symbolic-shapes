"""Older opset forms of operators whose attributes later became inputs.

Most specs tell the older forms apart by what the node has (an absent input,
an attribute only older versions define); where the node does not tell them
apart, a rule block applies to the older opsets only (``rules opset < 10``).
Each case is one node of an older opset, checked in both engines against the
shapes the operator definition of that opset gives.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from otsl.numerical_engine import OtslNumericalShapeInferenceEngine, _to_elem_type
from otsl.sympy_engine import OtslSympyShapeInferenceEngine

ENGINES = {
    "numerical": OtslNumericalShapeInferenceEngine(),
    "sympy": OtslSympyShapeInferenceEngine(),
}

F = TensorProto.FLOAT
I64 = TensorProto.INT64
X = ("x", F, [4, 6, 8])


def _model(
    opset: int,
    op: str,
    inputs: list[tuple[str, int, list[Any]]],
    outputs: list[str],
    attrs: dict[str, Any],
    constants: dict[str, np.ndarray],
):
    node = helper.make_node(op, [name for name, _, _ in inputs], outputs, **attrs)
    graph = helper.make_graph(
        [node],
        op,
        [
            helper.make_tensor_value_info(name, elem, shape)
            for name, elem, shape in inputs
            if name and name not in constants
        ],
        [helper.make_tensor_value_info(name, TensorProto.UNDEFINED, None) for name in outputs],
        initializer=[numpy_helper.from_array(value, name) for name, value in constants.items()],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])


# (id, opset, op, inputs, attrs, constants, {output: (type, shape)})
CASES: list[tuple[str, int, str, list[Any], dict[str, Any], dict[str, np.ndarray], dict[str, Any]]] = [
    # The mask has the type of the input before opset 10 and is bool since.
    *(
        (
            f"dropout_{opset}",
            opset, "Dropout", [X], {}, {},
            {"y": (F, [4, 6, 8]), "mask": (mask, [4, 6, 8])},
        )
        for opset, mask in ((7, F), (9, F), (10, TensorProto.BOOL), (13, TensorProto.BOOL))
    ),
    (
        "split_2_attribute",
        2, "Split", [X], {"axis": 1, "split": [2, 4]}, {},
        {"a": (F, [4, 2, 8]), "b": (F, [4, 4, 8])},
    ),
    (
        "split_11_attribute",
        11, "Split", [X], {"axis": 1, "split": [2, 4]}, {},
        {"a": (F, [4, 2, 8]), "b": (F, [4, 4, 8])},
    ),
    (
        "split_11_equal",
        11, "Split", [X], {"axis": 1}, {},
        {"a": (F, [4, 3, 8]), "b": (F, [4, 3, 8])},
    ),
    (
        "resize_10",
        10, "Resize", [X, ("scales", F, [3])], {}, {"scales": np.array([1, 2, 2], np.float32)},
        {"y": (F, [4, 12, 16])},
    ),
    # A later Resize keeps reading scales and sizes from their own inputs.
    (
        "resize_13_sizes",
        13, "Resize", [X, ("", F, []), ("", F, []), ("sizes", I64, [3])], {},
        {"sizes": np.array([4, 3, 2], np.int64)},
        {"y": (F, [4, 3, 2])},
    ),
    (
        "resize_10_unknown_scales",
        10, "Resize", [X, ("scales", F, [3])], {}, {},
        {"y": (F, [None, None, None])},
    ),
    (
        "topk_1",
        1, "TopK", [X], {"k": 3, "axis": 1}, {},
        {"values": (F, [4, 3, 8]), "indices": (I64, [4, 3, 8])},
    ),
    (
        "reshape_1",
        1, "Reshape", [X], {"shape": [24, 8]}, {},
        {"y": (F, [24, 8])},
    ),
    (
        "reshape_4_inferred_dim",
        4, "Reshape", [X], {"shape": [24, -1]}, {},
        {"y": (F, [24, 8])},
    ),
    (
        "cast_1_type_name",
        1, "Cast", [X], {"to": "INT32"}, {},
        {"y": (TensorProto.INT32, [4, 6, 8])},
    ),
    (
        "add_6_broadcast_axis",
        6, "Add", [("a", F, [2, 3, 4, 5]), ("b", F, [3, 4])], {"broadcast": 1, "axis": 1}, {},
        {"c": (F, [2, 3, 4, 5])},
    ),
    (
        "add_6_broadcast_trailing",
        6, "Add", [("a", F, [2, 3, 4, 5]), ("b", F, [5])], {"broadcast": 1}, {},
        {"c": (F, [2, 3, 4, 5])},
    ),
    (
        "mul_1_broadcast_axis_0",
        1, "Mul", [("a", F, [2, 3, 4]), ("b", F, [2])], {"broadcast": 1, "axis": 0}, {},
        {"c": (F, [2, 3, 4])},
    ),
    (
        "tile_1_integer_values",
        1, "Tile", [X, ("tiles", I64, []), ("axis", I64, [])], {},
        {"tiles": np.array(3, np.int64), "axis": np.array(1, np.int64)},
        {"y": (F, [4, 18, 8])},
    ),
    # Tile-1 defines tiles and axis as float tensors: the tiled size stays unknown.
    (
        "tile_1",
        1, "Tile", [X, ("tiles", F, []), ("axis", F, [])], {},
        {"tiles": np.array(3, np.float32), "axis": np.array(1, np.float32)},
        {"y": (F, [4, None, 8])},
    ),
    (
        "concat_1_default_axis",
        1, "Concat", [X, ("x2", F, [4, 6, 8])], {}, {},
        {"y": (F, [4, 12, 8])},
    ),
    (
        "upsample_1",
        1, "Upsample", [("x", F, [1, 2, 4, 5])], {"height_scale": 2.0, "width_scale": 3.0}, {},
        {"y": (F, [1, 2, 8, 15])},
    ),
    # Without any scales the scaled sizes are unknown.
    (
        "upsample_1_without_scales",
        1, "Upsample", [("x", F, [1, 2, 4, 5])], {}, {},
        {"y": (F, [1, 2, None, None])},
    ),
    (
        "upsample_7",
        7, "Upsample", [X], {"scales": [1.0, 2.0, 3.0]}, {},
        {"y": (F, [4, 12, 24])},
    ),
    (
        "pad_1_paddings",
        1, "Pad", [X], {"paddings": [0, 1, 0, 0, 1, 0]}, {},
        {"y": (F, [4, 8, 8])},
    ),
    (
        "pad_2",
        2, "Pad", [X], {"pads": [0, 1, 0, 0, 1, 0]}, {},
        {"y": (F, [4, 8, 8])},
    ),
]


def test_type_name_undefined_is_rejected() -> None:
    with pytest.raises(ValueError):
        _to_elem_type("UNDEFINED")
    with pytest.raises(ValueError):
        _to_elem_type("NO_SUCH_TYPE")
    assert _to_elem_type("int32") == TensorProto.INT32


def test_legacy_broadcast_axis_aligns_constant_values() -> None:
    """Equal with broadcast = 1 and axis = 0 compares B with the rows of A.

    A = [[1, 4], [3, 4]], B = [1, 4]: row-wise [[T, F], [F, T]], where numpy
    alignment would compare columns ([[T, T], [F, T]]). The values become the
    target shape of a Reshape, [1, 0, 0, 1], which keeps (1, 5, 7, 1).
    """
    def const(name: str, value: np.ndarray) -> Any:
        return numpy_helper.from_array(value, name)

    nodes = [
        helper.make_node("Equal", ["a", "b"], ["c"], broadcast=1, axis=0),
        helper.make_node("Where", ["c", "one", "zero"], ["w"]),
        helper.make_node("Reshape", ["w", "flat"], ["target"]),
        helper.make_node("Reshape", ["data", "target"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "legacy_equal",
        [helper.make_tensor_value_info("data", F, [1, 5, 7, 1])],
        [helper.make_tensor_value_info("y", TensorProto.UNDEFINED, None)],
        initializer=[
            const("a", np.array([[1, 4], [3, 4]], np.int64)),
            const("b", np.array([1, 4], np.int64)),
            const("one", np.array([1], np.int64)),
            const("zero", np.array([0], np.int64)),
            const("flat", np.array([4], np.int64)),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 9)])
    for engine in ENGINES.values():
        assert _outputs(engine.infer_shapes(model)) == {"y": (F, [1, 5, 7, 1])}


def test_rule_block_follows_the_imported_opset() -> None:
    """The engine picks the block for the opset the model imports for the
    node's domain; without an import of the domain, the latest one."""
    from otsl.parser import parse_rules

    blocks = parse_rules(
        "rules opset < 5 { inputs X; outputs Y; result Y.shape = [1]; }\n"
        "rules opset >= 8 { inputs X; outputs Y; result Y.shape = [2]; }"
    )
    for engine in ENGINES.values():
        engine._specs.setdefault("com.example", {})["probe"] = blocks
    try:
        for imports, expected in (
            ([("com.example", 4)], [1]),
            ([("com.example", 8)], [2]),
            ([("com.example", 6)], None),  # no block applies: the node is skipped
            ([], [2]),
        ):
            node = helper.make_node("Probe", ["x"], ["y"], domain="com.example")
            graph = helper.make_graph(
                [node],
                "g",
                [helper.make_tensor_value_info("x", F, [3])],
                [helper.make_tensor_value_info("y", F, None)],
            )
            model = helper.make_model(
                graph,
                opset_imports=[helper.make_opsetid("", 17)]
                + [helper.make_opsetid(d, v) for d, v in imports],
            )
            for name, engine in ENGINES.items():
                assert _outputs(engine.infer_shapes(model))["y"][1] == expected, (name, imports)
    finally:
        for engine in ENGINES.values():
            del engine._specs["com.example"]


def _outputs(model: Any) -> dict[str, tuple[int, list[Any] | None]]:
    result = {}
    for out in model.graph.output:
        tensor_type = out.type.tensor_type
        shape = None
        if tensor_type.HasField("shape"):
            shape = [
                d.dim_value if d.HasField("dim_value") else (d.dim_param or None)
                for d in tensor_type.shape.dim
            ]
        result[out.name] = (tensor_type.elem_type, shape)
    return result


@pytest.mark.parametrize("engine_name", sorted(ENGINES))
@pytest.mark.parametrize("case", CASES, ids=lambda case: case[0])
def test_old_opset_form(case: tuple[Any, ...], engine_name: str) -> None:
    _name, opset, op, inputs, attrs, constants, expected = case
    model = _model(opset, op, inputs, list(expected), attrs, constants)
    assert _outputs(ENGINES[engine_name].infer_shapes(model)) == expected
