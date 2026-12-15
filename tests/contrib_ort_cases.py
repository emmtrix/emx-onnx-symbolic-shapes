"""Single-node test models for ONNX Runtime contrib operators.

The specs in ``otsl/specs/com.microsoft`` (and the ONNX Runtime operators of
the default domain, such as ``SimplifiedLayerNormalization``) have no
``onnx.backend.test`` cases. Each case here is one node with typed graph
inputs and untyped graph outputs. ``tests.generate_contrib_ort_reference``
records what ONNX Runtime infers for the outputs (its static type and shape
inference) and, for cases with concrete shapes, the types and shapes of a
real run, in ``tests/data/contrib_ort_reference.json``.
``tests/test_contrib_specs.py`` compares both engines with that file.

This module only needs ``onnx`` and ``numpy``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

MICROSOFT = "com.microsoft"

REFERENCE_PATH = Path(__file__).resolve().parent / "data" / "contrib_ort_reference.json"

F = TensorProto.FLOAT
F16 = TensorProto.FLOAT16
I8 = TensorProto.INT8
U8 = TensorProto.UINT8
I32 = TensorProto.INT32
I64 = TensorProto.INT64

Shape = list[int | str]


@dataclass(frozen=True)
class ContribCase:
    """One node of *op_type* in *domain*.

    *inputs* lists ``(name, elem_type, shape)`` per node input; ``None``
    leaves an optional input out. *feeds* fixes input values for the
    ONNX Runtime run (other inputs get random values); the inputs named in
    *constants* are initializers with their *feeds* value instead of graph
    inputs, so the engines see their contents.
    """

    name: str
    op_type: str
    domain: str
    inputs: list[tuple[str, int, Shape] | None]
    outputs: list[str]
    attrs: dict[str, Any] = field(default_factory=dict)
    feeds: dict[str, np.ndarray] = field(default_factory=dict)
    constants: frozenset[str] = frozenset()

    @property
    def concrete(self) -> bool:
        """Whether every input shape is concrete (then the case is run)."""
        return all(
            isinstance(d, int) for inp in self.inputs if inp is not None for d in inp[2]
        )

    def model(self) -> onnx.ModelProto:
        node = helper.make_node(
            self.op_type,
            [inp[0] if inp is not None else "" for inp in self.inputs],
            self.outputs,
            domain=self.domain,
            **self.attrs,
        )
        present = [i for i in self.inputs if i is not None]
        graph = helper.make_graph(
            [node],
            self.name,
            [
                helper.make_tensor_value_info(name, elem_type, shape)
                for name, elem_type, shape in present
                if name not in self.constants
            ],
            [onnx.ValueInfoProto(name=name) for name in self.outputs],
            initializer=[
                numpy_helper.from_array(self.feeds[name], name=name)
                for name, _, _ in present
                if name in self.constants
            ],
        )
        return helper.make_model(
            graph,
            opset_imports=[
                helper.make_opsetid("", 21),
                helper.make_opsetid(MICROSOFT, 1),
            ],
            ir_version=10,
        )


def _unary(op: str, *, attrs: dict[str, Any] | None = None) -> list[ContribCase]:
    cases = []
    for suffix, shape in (("", [2, 3, 8]), ("_symbolic", ["B", "S", 8])):
        cases.append(
            ContribCase(
                f"{op.lower()}{suffix}",
                op,
                MICROSOFT,
                [("x", F, shape)],
                ["y"],
                attrs=attrs or {},
            )
        )
    return cases


def _cases() -> list[ContribCase]:
    cases: list[ContribCase] = []

    # Activations: the output has the shape and type of the first input.
    cases += _unary("Gelu")
    cases += _unary("QuickGelu", attrs={"alpha": 1.5})
    cases += _unary("FastGelu")
    for suffix, shape in (("", [2, 3, 8]), ("_symbolic", ["B", "S", 8])):
        cases.append(
            ContribCase(
                f"fastgelu_bias{suffix}",
                "FastGelu",
                MICROSOFT,
                [("x", F, shape), ("bias", F, [8])],
                ["y"],
            )
        )
        cases.append(
            ContribCase(
                f"biasgelu{suffix}",
                "BiasGelu",
                MICROSOFT,
                [("x", F, shape), ("bias", F, [8])],
                ["y"],
            )
        )
        cases.append(
            ContribCase(
                f"biasadd{suffix}",
                "BiasAdd",
                MICROSOFT,
                [("x", F, shape), ("bias", F, [8]), ("skip", F, shape)],
                ["y"],
            )
        )

    # SimplifiedLayerNormalization (ONNX Runtime, default domain).
    for suffix, shape in (("", [2, 3, 8]), ("_symbolic", ["B", "S", 8])):
        cases.append(
            ContribCase(
                f"simplifiedlayernormalization{suffix}",
                "SimplifiedLayerNormalization",
                "",
                [("x", F, shape), ("scale", F, [8])],
                ["y", "inv_std_var"],
            )
        )
    cases.append(
        ContribCase(
            "simplifiedlayernormalization_axis1",
            "SimplifiedLayerNormalization",
            "",
            [("x", F, [2, 3, 8]), ("scale", F, [3, 8])],
            ["y", "inv_std_var"],
            attrs={"axis": 1},
        )
    )
    cases.append(
        ContribCase(
            "simplifiedlayernormalization_float16",
            "SimplifiedLayerNormalization",
            "",
            [("x", F16, [2, 3, 8]), ("scale", F16, [8])],
            ["y", "inv_std_var"],
        )
    )
    cases.append(
        ContribCase(
            "simplifiedlayernormalization_mixed_types",
            "SimplifiedLayerNormalization",
            "",
            [("x", F, [2, 3, 8]), ("scale", F16, [8])],
            ["y", "inv_std_var"],
        )
    )
    cases.append(
        ContribCase(
            "simplifiedlayernormalization_y_only",
            "SimplifiedLayerNormalization",
            "",
            [("x", F, ["B", "S", 8]), ("scale", F, [8])],
            ["y"],
        )
    )

    # SkipLayerNormalization / SkipSimplifiedLayerNormalization.
    for suffix, shape, skip in (
        ("", [2, 3, 8], [2, 3, 8]),
        ("_symbolic", ["B", "S", 8], ["B", "S", 8]),
        ("_skip2d", [2, 3, 8], [3, 8]),
    ):
        cases.append(
            ContribCase(
                f"skiplayernormalization{suffix}",
                "SkipLayerNormalization",
                MICROSOFT,
                [
                    ("x", F, shape),
                    ("skip", F, skip),
                    ("gamma", F, [8]),
                    ("beta", F, [8]),
                    ("bias", F, [8]),
                ],
                ["y", "mean", "inv_std_var", "sum"],
            )
        )
    for suffix, shape in (
        ("", [2, 3, 8]),
        ("_symbolic", ["B", "S", 8]),
        ("_2d", [6, 8]),
    ):
        cases.append(
            ContribCase(
                f"skipsimplifiedlayernormalization{suffix}",
                "SkipSimplifiedLayerNormalization",
                MICROSOFT,
                [("x", F, shape), ("skip", F, shape), ("gamma", F, [8]), ("bias", F, [8])],
                ["y", "mean", "inv_std_var", "sum"],
            )
        )
    cases.append(
        ContribCase(
            "skiplayernormalization_output_only",
            "SkipLayerNormalization",
            MICROSOFT,
            [("x", F, [2, 3, 8]), ("skip", F, [2, 3, 8]), ("gamma", F, [8])],
            ["y"],
        )
    )

    # RotaryEmbedding: the output has the shape of the input.
    positions = np.array([[0, 1, 2, 3]], dtype=np.int64)
    for suffix, shape in (("", [1, 4, 16]), ("_4d", [1, 2, 4, 8])):
        cases.append(
            ContribCase(
                f"rotaryembedding{suffix}",
                "RotaryEmbedding",
                MICROSOFT,
                [
                    ("x", F, shape),
                    ("position_ids", I64, [1, 4]),
                    ("cos_cache", F, [16, 4]),
                    ("sin_cache", F, [16, 4]),
                ],
                ["y"],
                feeds={"position_ids": positions},
            )
        )
    cases.append(
        ContribCase(
            "rotaryembedding_symbolic",
            "RotaryEmbedding",
            MICROSOFT,
            [
                ("x", F, ["B", "S", 16]),
                ("position_ids", I64, ["B", "S"]),
                ("cos_cache", F, ["M", 4]),
                ("sin_cache", F, ["M", 4]),
            ],
            ["y"],
        )
    )

    # GroupQueryAttention: 4 query heads, 2 key/value heads, head size 8.
    gqa_attrs = {"num_heads": 4, "kv_num_heads": 2}
    gqa_constants = frozenset({"seqlens_k", "total_sequence_length"})
    # A shared cache buffer: the past is longer than the total sequence.
    cases.append(
        ContribCase(
            "groupqueryattention_shared_buffer",
            "GroupQueryAttention",
            MICROSOFT,
            [
                ("query", F, [1, 3, 32]),
                ("key", F, [1, 3, 16]),
                ("value", F, [1, 3, 16]),
                ("past_key", F, [1, 2, 10, 8]),
                ("past_value", F, [1, 2, 10, 8]),
                ("seqlens_k", I32, [1]),
                ("total_sequence_length", I32, []),
            ],
            ["output", "present_key", "present_value"],
            attrs=gqa_attrs,
            feeds={
                "seqlens_k": np.array([7], dtype=np.int32),
                "total_sequence_length": np.array(8, dtype=np.int32),
            },
            constants=gqa_constants,
        )
    )
    # The total sequence length as a graph input: its value is unknown.
    cases.append(
        ContribCase(
            "groupqueryattention_total_unknown",
            "GroupQueryAttention",
            MICROSOFT,
            [
                ("query", F, [1, 3, 32]),
                ("key", F, [1, 3, 16]),
                ("value", F, [1, 3, 16]),
                ("past_key", F, [1, 2, 5, 8]),
                ("past_value", F, [1, 2, 5, 8]),
                ("seqlens_k", I32, [1]),
                ("total_sequence_length", I32, []),
            ],
            ["output", "present_key", "present_value"],
            attrs=gqa_attrs,
            feeds={
                "seqlens_k": np.array([7], dtype=np.int32),
                "total_sequence_length": np.array(8, dtype=np.int32),
            },
        )
    )
    cases.append(
        ContribCase(
            "groupqueryattention_symbolic_hidden",
            "GroupQueryAttention",
            MICROSOFT,
            [
                ("query", F, ["B", "S", "H"]),
                ("key", F, ["B", "S", "KH"]),
                ("value", F, ["B", "S", "KH"]),
                None,
                None,
                ("seqlens_k", I32, ["B"]),
                ("total_sequence_length", I32, []),
            ],
            ["output", "present_key", "present_value"],
            attrs=gqa_attrs,
        )
    )
    cases.append(
        ContribCase(
            "groupqueryattention_past",
            "GroupQueryAttention",
            MICROSOFT,
            [
                ("query", F, [1, 3, 32]),
                ("key", F, [1, 3, 16]),
                ("value", F, [1, 3, 16]),
                ("past_key", F, [1, 2, 5, 8]),
                ("past_value", F, [1, 2, 5, 8]),
                ("seqlens_k", I32, [1]),
                ("total_sequence_length", I32, []),
            ],
            ["output", "present_key", "present_value"],
            attrs=gqa_attrs,
            feeds={
                "seqlens_k": np.array([7], dtype=np.int32),
                "total_sequence_length": np.array(8, dtype=np.int32),
            },
            constants=gqa_constants,
        )
    )
    cases.append(
        ContribCase(
            "groupqueryattention_prompt",
            "GroupQueryAttention",
            MICROSOFT,
            [
                ("query", F, [1, 3, 32]),
                ("key", F, [1, 3, 16]),
                ("value", F, [1, 3, 16]),
                None,
                None,
                ("seqlens_k", I32, [1]),
                ("total_sequence_length", I32, []),
            ],
            ["output", "present_key", "present_value"],
            attrs=gqa_attrs,
            feeds={
                "seqlens_k": np.array([2], dtype=np.int32),
                "total_sequence_length": np.array(3, dtype=np.int32),
            },
            constants=gqa_constants,
        )
    )
    cases.append(
        ContribCase(
            "groupqueryattention_packed",
            "GroupQueryAttention",
            MICROSOFT,
            [
                ("query", F, [1, 3, 64]),
                None,
                None,
                ("past_key", F, [1, 2, 5, 8]),
                ("past_value", F, [1, 2, 5, 8]),
                ("seqlens_k", I32, [1]),
                ("total_sequence_length", I32, []),
            ],
            ["output", "present_key", "present_value"],
            attrs=gqa_attrs,
            feeds={
                "seqlens_k": np.array([7], dtype=np.int32),
                "total_sequence_length": np.array(8, dtype=np.int32),
            },
            constants=gqa_constants,
        )
    )
    cases.append(
        ContribCase(
            "groupqueryattention_symbolic",
            "GroupQueryAttention",
            MICROSOFT,
            [
                ("query", F, ["B", "S", 32]),
                ("key", F, ["B", "S", 16]),
                ("value", F, ["B", "S", 16]),
                ("past_key", F, ["B", 2, "P", 8]),
                ("past_value", F, ["B", 2, "P", 8]),
                ("seqlens_k", I32, ["B"]),
                ("total_sequence_length", I32, []),
            ],
            ["output", "present_key", "present_value"],
            attrs=gqa_attrs,
        )
    )
    cases.append(
        ContribCase(
            "groupqueryattention_output_only",
            "GroupQueryAttention",
            MICROSOFT,
            [
                ("query", F, ["B", "S", 32]),
                ("key", F, ["B", "S", 16]),
                ("value", F, ["B", "S", 16]),
                ("past_key", F, ["B", 2, "P", 8]),
                ("past_value", F, ["B", 2, "P", 8]),
                ("seqlens_k", I32, ["B"]),
                ("total_sequence_length", I32, []),
            ],
            ["output"],
            attrs=gqa_attrs,
        )
    )

    # MatMulNBits: K = 16, N = 8, 4 bits, one block of 16 per row.
    nbits_attrs = {"K": 16, "N": 8, "bits": 4, "block_size": 16}
    for suffix, shape in (("", [2, 3, 16]), ("_2d", [3, 16]), ("_symbolic", ["B", "S", 16])):
        cases.append(
            ContribCase(
                f"matmulnbits{suffix}",
                "MatMulNBits",
                MICROSOFT,
                [("a", F, shape), ("b", U8, [8, 1, 8]), ("scales", F, [8, 1])],
                ["y"],
                attrs=nbits_attrs,
            )
        )
    # A symbolic last dimension of A is not checked against K.
    cases.append(
        ContribCase(
            "matmulnbits_symbolic_k",
            "MatMulNBits",
            MICROSOFT,
            [("a", F, ["B", "S", "K"]), ("b", U8, [8, 1, 8]), ("scales", F, [8, 1])],
            ["y"],
            attrs=nbits_attrs,
        )
    )
    cases.append(
        ContribCase(
            "matmulnbits_bias",
            "MatMulNBits",
            MICROSOFT,
            [
                ("a", F, [2, 3, 16]),
                ("b", U8, [8, 1, 8]),
                ("scales", F, [8, 1]),
                None,
                None,
                ("bias", F, [8]),
            ],
            ["y"],
            attrs=nbits_attrs,
        )
    )

    # GatherBlockQuantized.
    indices = np.array([[0, 1, 2], [3, 4, 9]], dtype=np.int64)
    cases.append(
        ContribCase(
            "gatherblockquantized_uint8_4bit",
            "GatherBlockQuantized",
            MICROSOFT,
            [("data", U8, [10, 8]), ("indices", I64, [2, 3]), ("scales", F, [10, 1])],
            ["output"],
            attrs={"bits": 4, "block_size": 16},
            feeds={"indices": indices},
        )
    )
    cases.append(
        ContribCase(
            "gatherblockquantized_uint8_8bit",
            "GatherBlockQuantized",
            MICROSOFT,
            [("data", U8, [10, 16]), ("indices", I64, [2, 3]), ("scales", F16, [10, 1])],
            ["output"],
            attrs={"bits": 8, "block_size": 16},
            feeds={"indices": indices},
        )
    )
    cases.append(
        ContribCase(
            "gatherblockquantized_symbolic",
            "GatherBlockQuantized",
            MICROSOFT,
            [("data", U8, ["V", 8]), ("indices", I64, ["B", "S"]), ("scales", F, ["V", 1])],
            ["output"],
            attrs={"bits": 4, "block_size": 16},
        )
    )

    # DynamicQuantizeMatMul / MatMulIntegerToFloat: matmul shapes.
    for suffix, shape in (("", [2, 3, 4]), ("_symbolic", ["B", "S", 4])):
        cases.append(
            ContribCase(
                f"dynamicquantizematmul{suffix}",
                "DynamicQuantizeMatMul",
                MICROSOFT,
                [("a", F, shape), ("b", I8, [4, 5]), ("b_scale", F, [5])],
                ["y"],
            )
        )
        cases.append(
            ContribCase(
                f"matmulintegertofloat{suffix}",
                "MatMulIntegerToFloat",
                MICROSOFT,
                [
                    ("a", U8, shape),
                    ("b", U8, [4, 5]),
                    ("a_scale", F, [1]),
                    ("b_scale", F, [5]),
                ],
                ["y"],
            )
        )
    cases.append(
        ContribCase(
            "matmulintegertofloat_float16",
            "MatMulIntegerToFloat",
            MICROSOFT,
            [
                ("a", U8, [2, 3, 4]),
                ("b", I8, [4, 5]),
                ("a_scale", F16, [1]),
                ("b_scale", F16, [5]),
            ],
            ["y"],
        )
    )
    return cases


CASES: list[ContribCase] = _cases()
CASES_BY_NAME: dict[str, ContribCase] = {case.name: case for case in CASES}
assert len(CASES_BY_NAME) == len(CASES), "duplicate contrib case names"
