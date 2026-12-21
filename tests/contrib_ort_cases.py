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
I16 = TensorProto.INT16
U16 = TensorProto.UINT16
I32 = TensorProto.INT32
I64 = TensorProto.INT64
BOOL = TensorProto.BOOL
U32 = TensorProto.UINT32
STR = TensorProto.STRING

Shape = list[int | str]


@dataclass(frozen=True)
class ContribCase:
    """One node of *op_type* in *domain*.

    *inputs* lists ``(name, elem_type, shape)`` per node input; ``None``
    leaves an optional input out. *feeds* fixes input values for the
    ONNX Runtime run (other inputs get random values); the inputs named in
    *constants* are initializers with their *feeds* value instead of graph
    inputs, so the engines see their contents. With *ort_constants_as_inputs*
    ONNX Runtime gets them as graph inputs fed with the same values (for
    operators whose static inference crashes on an initializer).
    """

    name: str
    op_type: str
    domain: str
    inputs: list[tuple[str, int, Shape] | None]
    outputs: list[str]
    attrs: dict[str, Any] = field(default_factory=dict)
    feeds: dict[str, np.ndarray] = field(default_factory=dict)
    constants: frozenset[str] = frozenset()
    ort_constants_as_inputs: bool = False
    opset: int = 21

    @property
    def concrete(self) -> bool:
        """Whether every input shape is concrete (then the case is run)."""
        return all(
            isinstance(d, int) for inp in self.inputs if inp is not None for d in inp[2]
        )

    def model(self, *, constants_as_inputs: bool = False) -> onnx.ModelProto:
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
                if constants_as_inputs or name not in self.constants
            ],
            [onnx.ValueInfoProto(name=name) for name in self.outputs],
            initializer=[
                numpy_helper.from_array(self.feeds[name], name=name)
                for name, _, _ in present
                if not constants_as_inputs and name in self.constants
            ],
        )
        return helper.make_model(
            graph,
            opset_imports=[
                helper.make_opsetid("", self.opset),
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
    cases += _attention_cases()
    cases += _fused_cases()
    cases += _quantized_cases()
    cases += _tensor_cases()
    cases += _round3_attention_cases()
    cases += _round3_other_cases()
    return cases


def _case(name: str, op: str, inputs: list[Any], outputs: list[str], **kwargs: Any) -> ContribCase:
    return ContribCase(name, op, MICROSOFT, inputs, outputs, **kwargs)


def _scalar(value: Any, dtype: Any) -> np.ndarray:
    return np.array(value, dtype=dtype)


def _attention_cases() -> list[ContribCase]:
    """Attention, MultiHeadAttention, QAttention, EmbedLayerNormalization, RelativePositionBias.

    Two heads of size 4 (hidden size 8) unless noted.
    """
    cases: list[ContribCase] = []
    heads = {"num_heads": 2}
    for suffix, shape in (("", [2, 3, 8]), ("_symbolic", ["B", "S", 8])):
        cases.append(
            _case(
                f"attention{suffix}",
                "Attention",
                [("x", F, shape), ("w", F, [8, 24]), ("bias", F, [24])],
                ["y", "present"],
                attrs=heads,
            )
        )
    # A past of length 5: the present holds 5 + 3 positions.
    cases.append(
        _case(
            "attention_past",
            "Attention",
            [("x", F, [2, 3, 8]), ("w", F, [8, 24]), ("bias", F, [24]), None, ("past", F, [2, 2, 2, 5, 4])],
            ["y", "present"],
            attrs={**heads, "unidirectional": 1},
        )
    )
    # Value hidden size 4 (q, k: 8): the output has the value hidden size.
    cases.append(
        _case(
            "attention_qkv_hidden_sizes",
            "Attention",
            [("x", F, [2, 3, 8]), ("w", F, [8, 20]), ("bias", F, [20])],
            ["y"],
            attrs={**heads, "qkv_hidden_sizes": [8, 8, 4]},
        )
    )
    for suffix, q, kv in (("", [2, 3, 8], [2, 5, 8]), ("_symbolic", ["B", "S", 8], ["B", "L", 8])):
        cases.append(
            _case(
                f"multiheadattention{suffix}",
                "MultiHeadAttention",
                [("q", F, q), ("k", F, kv), ("v", F, kv)],
                ["y", "present_key", "present_value"],
                attrs=heads,
            )
        )
    # Past key and value of length 4 in BNSH: the present holds 4 + 5 positions.
    cases.append(
        _case(
            "multiheadattention_past",
            "MultiHeadAttention",
            [
                ("q", F, [2, 3, 8]),
                ("k", F, [2, 5, 8]),
                ("v", F, [2, 5, 8]),
                None,
                None,
                None,
                ("past_key", F, [2, 2, 4, 4]),
                ("past_value", F, [2, 2, 4, 4]),
            ],
            ["y", "present_key", "present_value"],
            attrs=heads,
        )
    )
    # With past_sequence_length past and present share one buffer of length 10.
    cases.append(
        _case(
            "multiheadattention_shared_buffer",
            "MultiHeadAttention",
            [
                ("q", F, [2, 1, 8]),
                ("k", F, [2, 1, 8]),
                ("v", F, [2, 1, 8]),
                None,
                None,
                None,
                ("past_key", F, [2, 2, 10, 4]),
                ("past_value", F, [2, 2, 10, 4]),
                ("past_sequence_length", I32, [1]),
            ],
            ["y", "present_key", "present_value"],
            attrs=heads,
            feeds={"past_sequence_length": np.array([4], np.int32)},
        )
    )
    # The value has its own hidden size (12, head size 6).
    cases.append(
        _case(
            "multiheadattention_value_hidden_size",
            "MultiHeadAttention",
            [("q", F, [2, 3, 8]), ("k", F, [2, 5, 8]), ("v", F, [2, 5, 12])],
            ["y", "present_key", "present_value"],
            attrs=heads,
        )
    )
    # Key and value already in BNSH (cross attention).
    cases.append(
        _case(
            "multiheadattention_bnsh_kv",
            "MultiHeadAttention",
            [("q", F, [2, 3, 8]), ("k", F, [2, 2, 5, 4]), ("v", F, [2, 2, 5, 4])],
            ["y", "present_key", "present_value"],
            attrs=heads,
        )
    )
    # Packed QKV: query (batch, sequence, heads, 3, head size). The CPU
    # provider has no kernel for the packed layouts, so the batch is symbolic
    # (no run, only static inference).
    cases.append(
        _case(
            "multiheadattention_packed_qkv",
            "MultiHeadAttention",
            [("q", F, ["B", 3, 2, 3, 4])],
            ["y"],
            attrs=heads,
        )
    )
    # Packed KV: key (batch, kv sequence, heads, 2, head size).
    cases.append(
        _case(
            "multiheadattention_packed_kv",
            "MultiHeadAttention",
            [("q", F, ["B", 3, 8]), ("k", F, ["B", 5, 2, 2, 4])],
            ["y"],
            attrs=heads,
        )
    )
    for suffix, shape in (("", [2, 3, 8]), ("_symbolic", ["B", "S", 8])):
        cases.append(
            _case(
                f"qattention{suffix}",
                "QAttention",
                [
                    ("x", U8, shape),
                    ("w", U8, [8, 24]),
                    ("bias", F, [24]),
                    ("x_scale", F, []),
                    ("w_scale", F, []),
                    None,
                    ("x_zero_point", U8, []),
                    ("w_zero_point", U8, []),
                ],
                ["y", "present"],
                attrs=heads,
            )
        )
    for suffix, shape, attrs in (
        ("", [2, 3], {}),
        ("_symbolic", ["B", "S"], {}),
        # mask_index_type 0 still gives a mask_index in ONNX Runtime.
        ("_mask_index_type_0", [2, 3], {"mask_index_type": 0}),
    ):
        ids = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32)
        cases.append(
            _case(
                f"embedlayernormalization{suffix}",
                "EmbedLayerNormalization",
                [
                    ("input_ids", I32, shape),
                    ("segment_ids", I32, shape),
                    ("word_embedding", F, [10, 8]),
                    ("position_embedding", F, [6, 8]),
                    ("segment_embedding", F, [2, 8]),
                    ("gamma", F, [8]),
                    ("beta", F, [8]),
                    ("mask", I32, shape),
                ],
                ["y", "mask_index", "embedding_sum"],
                attrs=attrs,
                feeds={"input_ids": ids, "segment_ids": ids % 2, "mask": np.ones((2, 3), np.int32)},
            )
        )
    cases.append(
        _case(
            "relativepositionbias",
            "RelativePositionBias",
            [("bias_table", F, [32, 2]), ("query_length", I64, []), ("key_length", I64, [])],
            ["y"],
            attrs={"max_distance": 16, "is_bidirectional": 1},
            feeds={"query_length": _scalar(3, np.int64), "key_length": _scalar(5, np.int64)},
            constants=frozenset({"query_length", "key_length"}),
        )
    )
    return cases


def _fused_cases() -> list[ContribCase]:
    """Fused convolutions, GEMMs and matmuls, bias activations, group norms."""
    cases: list[ContribCase] = []
    for suffix, shape in (("", [1, 2, 5, 5]), ("_symbolic", ["N", 2, "H", "W"])):
        cases.append(
            _case(
                f"fusedconv{suffix}",
                "FusedConv",
                [("x", F, shape), ("w", F, [4, 2, 3, 3]), ("b", F, [4])],
                ["y"],
                attrs={"activation": "Relu", "pads": [1, 0, 1, 0], "strides": [1, 2]},
            )
        )
    cases.append(
        _case(
            "nhwcconv",
            "NhwcConv",
            [("x", F, [1, 5, 5, 2]), ("w", F, [4, 3, 3, 2]), ("b", F, [4])],
            ["y"],
            attrs={"strides": [2, 1]},
        )
    )
    for suffix, a in (("", [3, 4]), ("_symbolic", ["M", 4])):
        cases.append(
            _case(
                f"fusedgemm{suffix}",
                "FusedGemm",
                [("a", F, a), ("b", F, [4, 5]), ("c", F, [5])],
                ["y"],
                attrs={"activation": "Relu"},
            )
        )
    cases.append(
        _case(
            "fusedgemm_trans",
            "FusedGemm",
            [("a", F, [4, 3]), ("b", F, [5, 4])],
            ["y"],
            attrs={"activation": "LeakyRelu", "activation_alpha": 0.1, "transA": 1, "transB": 1},
        )
    )
    for suffix, a in (("", [2, 3, 4]), ("_symbolic", ["B", "S", 4])):
        cases.append(
            _case(f"fusedmatmul{suffix}", "FusedMatMul", [("a", F, a), ("b", F, [4, 5])], ["y"], attrs={"alpha": 0.5})
        )
    cases.append(
        _case(
            "fusedmatmul_trans",
            "FusedMatMul",
            [("a", F, [2, 4, 3]), ("b", F, [2, 5, 4])],
            ["y"],
            attrs={"transA": 1, "transB": 1},
        )
    )
    # transBatchA moves the first dimension of A behind its batch dimensions:
    # A (3, 2, 6, 4) is used as (2, 6, 3, 4); B (5, 2, 6, 4) as (2, 6, 4, 5).
    cases.append(
        _case(
            "fusedmatmul_trans_batch",
            "FusedMatMul",
            [("a", F, [3, 2, 6, 4]), ("b", F, [5, 2, 6, 4])],
            ["y"],
            attrs={"transBatchA": 1, "transBatchB": 1, "transB": 1},
        )
    )
    cases.append(
        _case(
            "transposematmul",
            "TransposeMatMul",
            [("a", F, [2, 4, 3]), ("b", F, [2, 4, 5])],
            ["y"],
            attrs={"transA": 1},
        )
    )
    cases.append(
        _case(
            "biassoftmax",
            "BiasSoftmax",
            [("data", F, [2, 3, 4, 5]), ("bias", F, [2, 1, 4, 5])],
            ["y"],
            attrs={"axis": -1, "is_inner_broadcast": 0},
        )
    )
    cases.append(
        _case("biasdropout", "BiasDropout", [("data", F, [2, 3, 8]), ("bias", F, [8])], ["y", "mask"])
    )
    for suffix, shape in (("", [2, 4, 16]), ("_symbolic", ["N", "HW", 16])):
        cases.append(
            _case(f"biassplitgelu{suffix}", "BiasSplitGelu", [("x", F, shape), ("bias", F, [16])], ["y"])
        )
        cases.append(
            _case(
                f"gemmfastgelu{suffix}",
                "GemmFastGelu",
                [("x", F, shape), ("w", F, [16, 5]), ("bias", F, [5])],
                ["y"],
            )
        )
    norm_attrs = {"groups": 2, "activation": 0, "channels_last": 1}
    cases.append(
        _case(
            "groupnorm",
            "GroupNorm",
            [("x", F, [1, 4, 4, 8]), ("gamma", F, [8]), ("beta", F, [8])],
            ["y"],
            attrs=norm_attrs,
        )
    )
    cases.append(
        _case(
            "skipgroupnorm",
            "SkipGroupNorm",
            [("x", F, [1, 4, 4, 8]), ("gamma", F, [8]), ("beta", F, [8]), ("skip", F, [1, 4, 4, 8])],
            ["y", "s"],
            attrs=norm_attrs,
        )
    )
    return cases


def _quantized_cases() -> list[ContribCase]:
    """com.microsoft QuantizeLinear / DequantizeLinear and the QLinear operators."""
    cases: list[ContribCase] = []
    cases.append(
        _case("quantizelinear", "QuantizeLinear", [("x", F, [2, 3]), ("scale", F, []), ("zp", I8, [])], ["y"])
    )
    cases.append(_case("quantizelinear_no_zero_point", "QuantizeLinear", [("x", F, [2, 3]), ("scale", F, [])], ["y"]))
    cases.append(
        _case("dequantizelinear", "DequantizeLinear", [("x", I8, [2, 3]), ("scale", F, []), ("zp", I8, [])], ["y"])
    )
    for op in ("QLinearAdd", "QLinearMul"):
        for suffix, shape in (("", [2, 3, 4]), ("_symbolic", ["B", "S", 4])):
            cases.append(
                _case(
                    f"{op.lower()}{suffix}",
                    op,
                    [
                        ("a", U8, shape),
                        ("a_scale", F, []),
                        ("a_zp", U8, []),
                        ("b", U8, [4]),
                        ("b_scale", F, []),
                        ("b_zp", U8, []),
                        ("c_scale", F, []),
                        ("c_zp", U8, []),
                    ],
                    ["c"],
                )
            )
    for op, attrs in (
        ("QLinearSigmoid", {}),
        ("QLinearLeakyRelu", {"alpha": 0.2}),
        ("QLinearSoftmax", {"axis": -1, "opset": 13}),
    ):
        cases.append(
            _case(
                op.lower(),
                op,
                [("x", I8, [2, 3, 4]), ("x_scale", F, []), ("x_zp", I8, []), ("y_scale", F, []), ("y_zp", I8, [])],
                ["y"],
                attrs=attrs,
            )
        )
    pool_inputs = [("x_scale", F, []), ("x_zp", U8, []), ("y_scale", F, []), ("y_zp", U8, [])]
    for suffix, shape, channels_last in (("", [1, 2, 5, 5], 0), ("_channels_last", [1, 5, 5, 2], 1)):
        cases.append(
            _case(
                f"qlinearaveragepool{suffix}",
                "QLinearAveragePool",
                [("x", U8, shape), *pool_inputs],
                ["y"],
                attrs={"kernel_shape": [3, 2], "strides": [2, 1], "channels_last": channels_last},
            )
        )
        cases.append(
            _case(
                f"qlinearglobalaveragepool{suffix}",
                "QLinearGlobalAveragePool",
                [("x", U8, shape), *pool_inputs],
                ["y"],
                attrs={"channels_last": channels_last},
            )
        )
        cases.append(
            _case(
                f"qlinearconv{suffix}",
                "QLinearConv",
                [
                    ("x", U8, shape),
                    ("x_scale", F, []),
                    ("x_zp", U8, []),
                    ("w", I8, [4, 2, 3, 3]),
                    ("w_scale", F, []),
                    ("w_zp", I8, []),
                    ("y_scale", F, []),
                    ("y_zp", U8, []),
                    ("b", I32, [4]),
                ],
                ["y"],
                attrs={"pads": [1, 1, 1, 1], "strides": [2, 2], "channels_last": channels_last},
                feeds={"w_zp": _scalar(0, np.int8)},
                constants=frozenset({"w_zp"}),
            )
        )
    cases.append(
        _case(
            "nhwcmaxpool",
            "NhwcMaxPool",
            [("x", U8, [1, 5, 5, 2])],
            ["y"],
            attrs={"kernel_shape": [3, 2], "strides": [2, 1]},
        )
    )
    gemm_inputs = [
        ("a", U8, [3, 4]),
        ("a_scale", F, []),
        ("a_zp", U8, []),
        ("b", I8, [4, 5]),
        ("b_scale", F, []),
        ("b_zp", I8, []),
        ("c", I32, [5]),
    ]
    cases.append(
        _case("qgemm", "QGemm", [*gemm_inputs, ("y_scale", F, []), ("y_zp", U8, [])], ["y"])
    )
    # Without y_scale, or without y_zero_point, the output is float.
    cases.append(_case("qgemm_float", "QGemm", gemm_inputs, ["y"]))
    cases.append(_case("qgemm_no_y_zero_point", "QGemm", [*gemm_inputs, ("y_scale", F, [])], ["y"]))
    cases.append(
        _case(
            "qlinearwhere",
            "QLinearWhere",
            [
                ("cond", BOOL, [2, 3]),
                ("x", U8, [3]),
                ("x_scale", F, []),
                ("x_zp", U8, []),
                ("y", U8, [2, 1]),
                ("y_scale", F, []),
                ("y_zp", U8, []),
                ("z_scale", F, []),
                ("z_zp", U8, []),
            ],
            ["z"],
        )
    )
    cases.append(
        _case("matmulinteger16", "MatMulInteger16", [("a", I16, [2, 3, 4]), ("b", I16, [4, 5])], ["y"])
    )
    cases.append(
        _case("matmulinteger16_uint16", "MatMulInteger16", [("a", U16, [2, 3]), ("b", U16, [3, 4])], ["y"])
    )
    cases.append(
        _case(
            "mulinteger",
            "MulInteger",
            [("a", U8, [2, 3]), ("a_zp", U8, []), ("b", U8, [3]), ("b_zp", U8, [])],
            ["c"],
        )
    )
    return cases


def _tensor_cases() -> list[ContribCase]:
    """ExpandDims, Inverse, Trilu, Range, GatherND, Pad of com.microsoft."""
    cases: list[ContribCase] = []
    for suffix, axis in (("", -1), ("_front", 0)):
        cases.append(
            _case(
                f"expanddims{suffix}",
                "ExpandDims",
                [("x", F, [2, 3]), ("axis", I32, [])],
                ["y"],
                feeds={"axis": _scalar(axis, np.int32)},
                constants=frozenset({"axis"}),
                # ONNX Runtime 1.27 crashes on an initializer axis.
                ort_constants_as_inputs=True,
            )
        )
    cases.append(_case("inverse", "Inverse", [("x", F, [2, 3, 3])], ["y"]))
    cases.append(
        _case(
            "trilu",
            "Trilu",
            [("x", F, [2, 3, 4]), ("k", I64, [])],
            ["y"],
            attrs={"upper": 0},
            feeds={"k": _scalar(1, np.int64)},
            constants=frozenset({"k"}),
        )
    )
    cases.append(
        _case(
            "range",
            "Range",
            [("start", I64, []), ("limit", I64, []), ("delta", I64, [])],
            ["y"],
            feeds={
                "start": _scalar(1, np.int64),
                "limit": _scalar(10, np.int64),
                "delta": _scalar(3, np.int64),
            },
            constants=frozenset({"start", "limit", "delta"}),
        )
    )
    # Without delta the step is 1.
    cases.append(
        _case(
            "range_no_delta",
            "Range",
            [("start", F, []), ("limit", F, [])],
            ["y"],
            feeds={"start": _scalar(0.5, np.float32), "limit": _scalar(4.0, np.float32)},
            constants=frozenset({"start", "limit"}),
        )
    )
    cases.append(
        _case(
            "gathernd",
            "GatherND",
            [("data", F, [2, 3, 4]), ("indices", I64, [5, 2])],
            ["y"],
            feeds={"indices": np.array([[0, 1], [1, 2], [0, 0], [1, 0], [0, 2]], np.int64)},
        )
    )
    for suffix, pads in (("", np.array([0, 1, 0, 2], np.int64)), ("_2d_pads", np.array([[1, 0, 0, 1]], np.int64))):
        cases.append(
            _case(
                f"pad{suffix}",
                "Pad",
                [("data", F, [2, 3]), ("pads", I64, list(pads.shape))],
                ["y"],
                feeds={"pads": pads},
                constants=frozenset({"pads"}),
            )
        )
    return cases


def _round3_attention_cases() -> list[ContribCase]:
    """Packed, sparse, Longformer and decoder attention; padding removal."""
    cases: list[ContribCase] = []
    heads = {"num_heads": 2}
    offsets = np.array([[0, 1, 2, 4], [5, 6, 7, 3]], np.int32)
    cumulative = np.array([0, 3, 5], np.int32)
    # Five tokens of two sequences (lengths 3 and 2) padded to 4.
    cases.append(
        _case(
            "packedattention",
            "PackedAttention",
            [
                ("x", F, [5, 8]),
                ("w", F, [8, 24]),
                ("bias", F, [24]),
                ("token_offset", I32, [2, 4]),
                ("cumulative_sequence_length", I32, [3]),
            ],
            ["y"],
            attrs=heads,
            feeds={"token_offset": offsets, "cumulative_sequence_length": cumulative},
        )
    )
    cases.append(
        _case(
            "packedmultiheadattention",
            "PackedMultiHeadAttention",
            [
                ("q", F, [5, 8]),
                ("k", F, [5, 8]),
                ("v", F, [5, 8]),
                None,
                ("token_offset", I32, [2, 4]),
                ("cumulative_sequence_length", I32, [3]),
            ],
            ["y"],
            attrs=heads,
            feeds={"token_offset": offsets, "cumulative_sequence_length": cumulative},
        )
    )
    cases.append(
        _case(
            "packedmultiheadattention_packed_qkv",
            "PackedMultiHeadAttention",
            [
                ("q", F, [5, 2, 3, 4]),
                None,
                None,
                None,
                ("token_offset", I32, [2, 4]),
                ("cumulative_sequence_length", I32, [3]),
            ],
            ["y"],
            attrs=heads,
            feeds={"token_offset": offsets, "cumulative_sequence_length": cumulative},
        )
    )
    cases.append(
        _case(
            "removepadding",
            "RemovePadding",
            [("x", F, [2, 4, 8]), ("sequence_token_count", I32, [2])],
            ["y", "token_offset", "cumulated_seq_len", "max_seq_len"],
            feeds={"sequence_token_count": np.array([3, 2], np.int32)},
        )
    )
    cases.append(
        _case(
            "restorepadding",
            "RestorePadding",
            [("x", F, [5, 8]), ("token_offset", I32, [2, 4])],
            ["y"],
            feeds={"token_offset": offsets},
        )
    )
    cases.append(
        _case(
            "longformerattention",
            "LongformerAttention",
            [
                ("x", F, [1, 4, 8]),
                ("w", F, [8, 24]),
                ("bias", F, [24]),
                ("mask", F, [1, 4]),
                ("global_weight", F, [8, 24]),
                ("global_bias", F, [24]),
                ("global", I32, [1, 4]),
            ],
            ["y"],
            attrs={**heads, "window": 2},
            feeds={"global": np.zeros((1, 4), np.int32)},
        )
    )
    # A shared cache buffer of length 10 (decoding one token).
    cases.append(
        _case(
            "decodermaskedselfattention",
            "DecoderMaskedSelfAttention",
            [
                ("x", F, [2, 1, 8]),
                ("w", F, [8, 24]),
                ("bias", F, [24]),
                None,
                ("past", F, [2, 2, 2, 10, 4]),
                None,
                ("past_sequence_length", I32, [1]),
            ],
            ["y", "present"],
            attrs={**heads, "past_present_share_buffer": 1},
            feeds={"past_sequence_length": np.array([4], np.int32)},
        )
    )
    # Head size 8, a cache buffer of 16. The CPU kernel only runs with past and
    # present bound to one buffer, so the batch is symbolic (static inference
    # only).
    for suffix, q, kv in (("", ["B", 3, 16], ["B", 3, 16]), ("_packed_qkv", ["B", 3, 48], None)):
        cases.append(
            _case(
                f"sparseattention{suffix}",
                "SparseAttention",
                [
                    ("q", F, q),
                    ("k", F, kv) if kv else None,
                    ("v", F, kv) if kv else None,
                    ("past_key", F, ["B", 2, 16, 8]),
                    ("past_value", F, ["B", 2, 16, 8]),
                    ("block_row_indices", I32, [1, 5]),
                    ("block_col_indices", I32, [1, 10]),
                    ("total_sequence_length", I32, []),
                    ("key_total_sequence_lengths", I32, ["B"]),
                ],
                ["y", "present_key", "present_value"],
                attrs={**heads, "kv_num_heads": 2, "sparse_block_size": 4},
                feeds={
                    "block_row_indices": np.array([[0, 1, 3, 6, 10]], np.int32),
                    "block_col_indices": np.array([[0, 0, 1, 0, 1, 2, 0, 1, 2, 3]], np.int32),
                    "total_sequence_length": np.array(3, np.int32),
                    "key_total_sequence_lengths": np.array([3], np.int32),
                },
            )
        )
    return cases


def _round3_other_cases() -> list[ContribCase]:
    """Reductions, embeddings, convolutions, matmuls and elementwise operators."""
    cases: list[ContribCase] = []
    qparams = [("data_scale", F, []), ("data_zp", U8, []), ("reduced_scale", F, []), ("reduced_zp", U8, [])]
    for keepdims in (0, 1):
        cases.append(
            _case(
                f"qlinearreducemean_keepdims_{keepdims}",
                "QLinearReduceMean",
                [("data", U8, [2, 3, 4]), *qparams],
                ["y"],
                attrs={"axes": [1], "keepdims": keepdims},
            )
        )
    ids = np.array([[1, 2, 3], [4, 5, 6]], np.int32)
    cases.append(
        _case(
            "qembedlayernormalization",
            "QEmbedLayerNormalization",
            [
                ("input_ids", I32, [2, 3]),
                ("segment_ids", I32, [2, 3]),
                ("word_embedding", U8, [10, 8]),
                ("position_embedding", U8, [6, 8]),
                ("segment_embedding", U8, [2, 8]),
                ("gamma", U8, [8]),
                ("beta", U8, [8]),
                ("mask", I32, [2, 3]),
                ("word_embedding_scale", F, []),
                ("position_embedding_scale", F, []),
                ("segment_embedding_scale", F, []),
                ("gamma_scale", F, []),
                ("beta_scale", F, []),
                ("word_embedding_zero_point", U8, []),
                ("position_embedding_zero_point", U8, []),
                ("segment_embedding_zero_point", U8, []),
                ("gamma_zero_point", U8, []),
                ("beta_zero_point", U8, []),
            ],
            ["y", "mask_index"],
            feeds={"input_ids": ids, "segment_ids": ids % 2, "mask": np.ones((2, 3), np.int32)},
        )
    )
    cases.append(
        _case(
            "moe",
            "MoE",
            [
                ("x", F, [4, 8]),
                ("router_probs", F, [4, 2]),
                ("fc1", F, [2, 16, 8]),
                None,
                ("fc2", F, [2, 8, 16]),
            ],
            ["y"],
        )
    )
    cases.append(_case("cdist", "CDist", [("a", F, [3, 4]), ("b", F, [5, 4])], ["c"]))
    for op in ("ComplexMul", "ComplexMulConj"):
        cases.append(_case(op.lower(), op, [("a", F, [2, 3, 2]), ("b", F, [3, 2])], ["c"]))
    cases.append(
        _case(
            "convtransposewithdynamicpads",
            "ConvTransposeWithDynamicPads",
            [("x", F, [1, 2, 3, 3]), ("w", F, [2, 4, 3, 3]), ("pads", I64, [4])],
            ["y"],
            attrs={"strides": [2, 2]},
            feeds={"pads": np.array([1, 1, 1, 1], np.int64)},
            constants=frozenset({"pads"}),
        )
    )
    cases.append(
        _case(
            "cropandresize",
            "CropAndResize",
            [("x", F, [1, 2, 8, 8]), ("rois", F, [3, 4]), ("batch_indices", I32, [3]), ("crop_size", I32, [2])],
            ["y"],
            feeds={
                "rois": np.array([[0, 0, 0.5, 0.5], [0.1, 0.1, 0.9, 0.9], [0, 0, 1, 1]], np.float32),
                "batch_indices": np.zeros(3, np.int32),
                "crop_size": np.array([4, 5], np.int32),
            },
            constants=frozenset({"crop_size"}),
        )
    )
    cases.append(_case("gridsample", "GridSample", [("x", F, [1, 2, 4, 5]), ("grid", F, [1, 3, 6, 2])], ["y"]))
    cases.append(
        _case(
            "maxpoolwithmask",
            "MaxpoolWithMask",
            [("x", F, [1, 2, 5, 5]), ("m", I32, [1, 2, 5, 5])],
            ["y"],
            attrs={"kernel_shape": [3, 2], "strides": [2, 1]},
        )
    )
    for positive in (1, 0):
        cases.append(
            _case(
                f"murmurhash3_positive_{positive}",
                "MurmurHash3",
                [("x", I32, [2, 3])],
                ["y"],
                attrs={"positive": positive},
            )
        )
    cases.append(
        _case(
            "unique",
            "Unique",
            [("x", F, [6])],
            ["y", "idx", "counts"],
            feeds={"x": np.array([1, 2, 2, 3, 3, 3], np.float32)},
        )
    )
    cases.append(
        _case(
            "fusedmatmulactivation",
            "FusedMatMulActivation",
            [("a", F, [2, 3, 4]), ("b", F, [4, 5])],
            ["y"],
            attrs={"activation": "Relu"},
        )
    )
    cases.append(
        _case(
            "nhwcfusedconv",
            "NhwcFusedConv",
            [("x", F, [1, 5, 5, 2]), ("w", F, [4, 3, 3, 2]), ("b", F, [4])],
            ["y"],
            attrs={"activation": "Relu", "strides": [2, 1]},
        )
    )
    cases.append(
        _case(
            "matmulbnb4",
            "MatMulBnb4",
            [("a", F, [2, 3, 16]), ("b", U8, [64]), ("absmax", F, [8])],
            ["y"],
            attrs={"K": 16, "N": 8, "block_size": 16, "quant_type": 0},
        )
    )
    cases.append(
        _case("gemmfloat8", "GemmFloat8", [("a", F, [3, 4]), ("b", F, [4, 5])], ["y"], attrs={"dtype": 1})
    )
    cases.append(
        _case(
            "gemmarotaryembedding",
            "GemmaRotaryEmbedding",
            [("emb", F, [2, 3, 4]), ("q", F16, [2, 2, 3, 4]), ("q_rot", F16, [2, 2, 3, 4]),
             ("k", F16, [2, 2, 3, 4]), ("k_rot", F16, [2, 2, 3, 4])],
            ["output1", "output2"],
        )
    )
    cases.append(
        _case(
            "torchembedding",
            "TorchEmbedding",
            [("weight", F, [10, 4]), ("indices", I64, [2, 3])],
            ["y"],
            feeds={"indices": np.array([[1, 2, 3], [4, 5, 6]], np.int64)},
        )
    )
    cases.append(
        _case(
            "ngramrepeatblock",
            "NGramRepeatBlock",
            [("input_ids", I64, [2, 5]), ("scores", F, [2, 10])],
            ["y"],
            attrs={"ngram_size": 2},
            feeds={"input_ids": np.array([[1, 2, 3, 1, 2], [4, 5, 6, 7, 8]], np.int64)},
        )
    )
    cases.append(_case("isallfinite", "IsAllFinite", [("a", F, [2, 3]), ("b", F, [4])], ["y"]))
    cases.append(
        _case(
            "unfoldtensor",
            "UnfoldTensor",
            [("x", F, [2, 10, 3])],
            ["y"],
            attrs={"dim": 1, "size": 4, "step": 2},
        )
    )
    cases.append(
        _case(
            "dynamicquantizelstm",
            "DynamicQuantizeLSTM",
            [
                ("x", F, [5, 2, 3]),
                ("w", I8, [1, 3, 16]),
                ("r", I8, [1, 4, 16]),
                None,
                None,
                None,
                None,
                None,
                ("w_scale", F, [1]),
                ("w_zero_point", I8, [1]),
                ("r_scale", F, [1]),
                ("r_zero_point", I8, [1]),
            ],
            ["y", "y_h", "y_c"],
            attrs={"hidden_size": 4},
            feeds={"w_zero_point": np.zeros(1, np.int8), "r_zero_point": np.zeros(1, np.int8)},
        )
    )
    order = {"order_input": 1, "order_output": 1}
    cases.append(
        _case("quantizewithorder", "QuantizeWithOrder", [("x", F, [2, 3]), ("scale", F, [])], ["y"], attrs=order)
    )
    cases.append(
        _case(
            "dequantizewithorder",
            "DequantizeWithOrder",
            [("x", I8, [2, 3]), ("scale", F, [])],
            ["y"],
            attrs={**order, "to": TensorProto.FLOAT},
        )
    )
    return cases


def _decoder(vocab: int, heads: int, head_size: int, *, encoder_decoder: bool = False) -> onnx.GraphProto:
    """The smallest decoder subgraph the generation loops of ONNX Runtime run.

    One layer with past and present ``[2, batch, heads, length, head_size]``;
    the scores of the next token depend on the last token only.
    """
    past = [2, "batch", heads, "past", head_size]
    present = [2, "batch", heads, "total", head_size]
    table = np.random.default_rng(0).standard_normal((vocab, vocab)).astype(np.float32)
    return helper.make_graph(
        [
            helper.make_node("Gather", ["table", "input_ids"], ["logits"]),
            helper.make_node("Shape", ["input_ids"], ["ids_shape"]),
            helper.make_node("Split", ["ids_shape"], ["batch", "length"], num_outputs=2),
            helper.make_node("Concat", ["two", "batch", "heads", "length", "head_size"], ["new_shape"], axis=0),
            helper.make_node("ConstantOfShape", ["new_shape"], ["new"]),
            helper.make_node("Concat", ["past_0", "new"], ["present_0"], axis=3),
        ],
        "decoder",
        [
            helper.make_tensor_value_info("input_ids", I32, ["batch", "length"]),
            helper.make_tensor_value_info("position_ids", I32, ["batch", "length"]),
            helper.make_tensor_value_info("attention_mask", I32, ["batch", "total"]),
            helper.make_tensor_value_info("past_0", F, past),
        ],
        [
            helper.make_tensor_value_info("logits", F, ["batch", "length", vocab]),
            helper.make_tensor_value_info("present_0", F, present),
        ],
        initializer=[
            numpy_helper.from_array(table, "table"),
            numpy_helper.from_array(np.array([2], np.int64), "two"),
            numpy_helper.from_array(np.array([heads], np.int64), "heads"),
            numpy_helper.from_array(np.array([head_size], np.int64), "head_size"),
        ],
    )


def _generation_cases() -> list[ContribCase]:
    """The generation loops, with a small decoder subgraph."""
    cases = []
    attrs = {"eos_token_id": 9, "pad_token_id": 0, "decoder": _decoder(10, 2, 4)}
    scalars = {
        "max_length": np.array([7], np.int32),
        "min_length": np.array([1], np.int32),
        "num_beams": np.array([4], np.int32),
        "num_return_sequences": np.array([3], np.int32),
    }
    for suffix, batch, constants in (
        ("", 2, frozenset(scalars)),
        ("_unknown_length", 2, frozenset()),
        ("_symbolic", "B", frozenset(scalars)),
    ):
        ids = ("input_ids", I32, [batch, 3])
        feeds = {"input_ids": np.array([[1, 2, 3], [4, 5, 6]], np.int32), **scalars}
        feeds |= {name: np.array([1.0], np.float32) for name in ("length_penalty", "repetition_penalty")}
        beam = [
            ids,
            *((name, I32, [1]) for name in scalars),
            ("length_penalty", F, [1]),
            ("repetition_penalty", F, [1]),
        ]
        greedy = beam[:3]
        for name, op_type, inputs, outputs in (
            ("beamsearch", "BeamSearch", beam, ["sequences", "sequences_scores", "scores"]),
            ("greedysearch", "GreedySearch", greedy, ["sequences"]),
            ("sampling", "Sampling", greedy, ["sequences", "filtered_logits"]),
        ):
            used = {i[0] for i in inputs}
            cases.append(
                _case(
                    name + suffix,
                    op_type,
                    inputs,
                    outputs,
                    attrs=attrs,
                    feeds={k: v for k, v in feeds.items() if k in used},
                    constants=frozenset(constants & used),
                )
            )
    return cases


def _legacy(name: str, op: str, inputs: list[Any], **kwargs: Any) -> ContribCase:
    return ContribCase(name, op, "", inputs, ["y"], opset=9, **kwargs)


def _legacy_cases() -> list[ContribCase]:
    """Operators onnx has dropped; ONNX Runtime has them up to opset 9."""
    cases = []
    for suffix, batch in (("", 2), ("_symbolic", "N")):
        x = ("x", F, [batch, 3, 8, 10])
        for op, attrs in (
            ("Affine", {"alpha": 2.0, "beta": 1.0}),
            ("ParametricSoftplus", {"alpha": 2.0, "beta": 1.0}),
            ("Scale", {"scale": 2.0}),
            ("ScaledTanh", {"alpha": 2.0, "beta": 1.0}),
            ("ImageScaler", {"scale": 2.0, "bias": [1.0, 2.0, 3.0]}),
        ):
            cases.append(_legacy(op.lower() + suffix, op, [x], attrs=attrs))
        cases.append(_legacy("crop" + suffix, "Crop", [x], attrs={"border": [1, 2, 3, 4]}))
        cases.append(
            _legacy(
                "crop_scale" + suffix, "Crop", [x], attrs={"border": [1, 2, 3, 4], "scale": [5, 4]}
            )
        )
        starts, ends = np.array([1, 0], np.int64), np.array([-1, 100], np.int64)
        for name, axes in (("dynamicslice", None), ("dynamicslice_axes", np.array([1, -1], np.int64))):
            shape = [8, 10] if axes is None else [batch, 8, 10]
            cases.append(
                _legacy(
                    name + suffix,
                    "DynamicSlice",
                    [("x", F, shape), ("starts", I64, [2]), ("ends", I64, [2])]
                    + ([] if axes is None else [("axes", I64, [2])]),
                    feeds={"starts": starts, "ends": ends, **({} if axes is None else {"axes": axes})},
                    constants=frozenset({"starts", "ends", "axes"}),
                )
            )
    cases.append(
        _legacy(
            "dynamicslice_unknown", "DynamicSlice",
            [("x", F, ["N", 8]), ("starts", I64, [1]), ("ends", I64, [1]), ("axes", I64, [1])],
        )
    )
    cases.append(
        _legacy("giventensorfill", "GivenTensorFill", [], attrs={"shape": [2, 3], "values": [1.0] * 6})
    )
    cases.append(
        _legacy(
            "giventensorfill_like", "GivenTensorFill", [("shape", F, [2, 3])],
            attrs={"extra_shape": [4], "values": [1.0] * 24},
        )
    )
    cases.append(
        _legacy(
            "gruunit", "GRUUnit",
            [("hidden", F, [2, 4]), ("gates", F, [2, 12]), ("lengths", F, [2]), ("t", F, [1])],
        )
    )
    return cases


def _further_cases() -> list[ContribCase]:
    cases = []
    for suffix, b, s in (("", 2, 3), ("_symbolic", "B", "S")):
        cases.append(_case("bitmaskdropout" + suffix, "BitmaskDropout", [("x", F, [b, 7, 5])], ["y", "mask"]))
        cases.append(
            _case(
                "bitmaskbiasdropout" + suffix, "BitmaskBiasDropout",
                [("x", F, [b, 7, 5]), ("bias", F, [5]), ("residual", F, [b, 7, 5])], ["y", "mask"],
            )
        )
        cases.append(
            _case(
                "causalconvwithstate" + suffix, "CausalConvWithState",
                [("x", F, [b, 4, s]), ("w", F, [4, 1, 3])], ["y", "present"],
            )
        )
        cases.append(
            _case(
                "causalconvwithstate_past" + suffix, "CausalConvWithState",
                [("x", F, [b, 4, s]), ("w", F, [4, 1, 3]), None, ("past", F, [b, 4, 2])], ["y", "present"],
            )
        )
        cases.append(
            _case(
                "linearattention_past" + suffix, "LinearAttention",
                [("q", F, [b, s, 16]), ("k", F, [b, s, 16]), ("v", F, [b, s, 12]), ("past", F, [b, 2, 8, 6])],
                ["y", "present"], attrs={"q_num_heads": 2, "kv_num_heads": 2, "update_rule": "linear"},
            )
        )
        cases.append(
            _case(
                "decodermaskedmultiheadattention_cross" + suffix, "DecoderMaskedMultiHeadAttention",
                [("q", F, [b, 1, 8]), ("k", F, [b, 2, 6, 4]), ("v", F, [b, 2, 6, 4])],
                ["y"], attrs={"num_heads": 2},
            )
        )
        cases.append(
            _case(
                "decodermaskedmultiheadattention_shared" + suffix, "DecoderMaskedMultiHeadAttention",
                [("q", F, [b, 1, 8]), ("k", F, [b, 1, 8]), ("v", F, [b, 1, 8]), None, None,
                 ("past_key", F, [b, 2, 9, 4]), ("past_value", F, [b, 2, 9, 4]), ("past_length", I32, [1])],
                ["y", "present_key", "present_value"],
                attrs={"num_heads": 2, "past_present_share_buffer": 1},
                feeds={"past_length": np.array([4], np.int32)},
            )
        )
        cases.append(
            _case(
                "decoderattention" + suffix, "DecoderAttention",
                [("q", F, [s, b, 8]), ("k", F, [s, b, 8]), ("qw", F, [8, 8]), ("kvw", F, [8, 16]), ("bias", F, [24]),
                 None, None, None, ("static_kv", BOOL, [1]), ("use_past", BOOL, [1]), ("has_state", BOOL, [1]),
                 ("has_mask", BOOL, [1])],
                ["y", "key_cache", "value_cache"], attrs={"num_heads": 2},
            )
        )
        cases.append(
            _case(
                "gatedrelativepositionbias" + suffix, "GatedRelativePositionBias",
                [("q", F, [b, s, 8]), ("qb", F, [8]), ("rel", F, [1, 2, s, s]), ("w", F, [4, 6]), ("bias", F, [6]),
                 ("eco", F, [1, 2, 1, 1])],
                ["y"], attrs={"num_heads": 2},
            )
        )
        cases.append(
            _case(
                "qlinearconcat" + suffix, "QLinearConcat",
                [("ys", F, []), ("yz", U8, []), ("a", U8, [b, 3]), ("a_scale", F, []), ("az", U8, []),
                 ("b", U8, [b, 4]), ("b_scale", F, []), ("bz", U8, [])],
                ["y"], attrs={"axis": 1}, constants=frozenset({"ys", "yz", "a_scale", "az", "b_scale", "bz"}),
                feeds={k: np.array(0.5, np.float32) for k in ("ys", "a_scale", "b_scale")}
                | {k: np.array(3, np.uint8) for k in ("yz", "az", "bz")},
            )
        )
        cases.append(_case("qorderedgelu" + suffix, "QOrderedGelu", [("x", I8, [b, s, 8]), ("sx", F, []), ("sy", F, [])], ["y"]))
        cases.append(
            _case(
                "qorderedlayernormalization" + suffix, "QOrderedLayerNormalization",
                [("x", I8, [b, s, 8]), ("sx", F, []), ("scale", F, [8]), ("bias", F, [8]), ("sy", F, [])], ["y"],
            )
        )
        cases.append(
            _case(
                "qorderedmatmul" + suffix, "QOrderedMatMul",
                [("a", I8, [b, s, 8]), ("sa", F, []), ("b", I8, [8, 5]), ("sb", F, []), ("sy", F, [])], ["y"],
                attrs={"order_A": 1, "order_B": 1, "order_Y": 1},
            )
        )
        cases.append(_case("sampleop" + suffix, "SampleOp", [("x", F, [b, 3])], ["y"]))
        cases.append(_case("rfft" + suffix, "Rfft", [("x", F, [b, 8])], ["y"], attrs={"signal_ndim": 1}))
        cases.append(_case("irfft" + suffix, "Irfft", [("x", F, [b, 5, 2])], ["y"], attrs={"signal_ndim": 1}))
    cases.append(_case("bitmaskdropout_mask_size", "BitmaskDropout", [("x", F, [65])], ["y", "mask"]))
    cases.append(_case("bitmaskdropout_empty", "BitmaskDropout", [("x", F, [0, 3])], ["y", "mask"]))
    cases.append(
        _case(
            "gatedrelativepositionbias_packed", "GatedRelativePositionBias",
            [("q", F, [5, 8]), ("qb", F, [8]), ("rel", F, [1, 2, 3, 3]), ("w", F, [4, 6]), ("bias", F, [6]),
             ("eco", F, [1, 2, 1, 1]), ("offset", I32, [2, 3])],
            ["y"], attrs={"num_heads": 2},
        )
    )
    cases.append(
        _case(
            "causalconvwithstate_2d", "CausalConvWithState",
            [("x", F, [2, 4, 6, 7]), ("w", F, [4, 1, 3, 2])], ["y", "present"], attrs={"ndim": 2},
        )
    )
    cases.append(
        _case(
            "attnlstm", "AttnLSTM",
            [("x", F, [5, 2, 3]), ("w", F, [1, 16, 9]), ("r", F, [1, 16, 4]), None, None, None, None, None,
             ("qw", F, [1, 4, 7]), ("mw", F, [1, 6, 7]), ("v", F, [1, 7]), ("m", F, [2, 8, 6])],
            ["y", "y_h", "y_c"], attrs={"hidden_size": 4},
        )
    )
    cases.append(
        _case(
            "bifurcationdetector", "BifurcationDetector",
            [("src", I64, [4]), ("cur", I64, [5]), ("prev", I64, []), ("pred", I64, [4])], ["tokens", "idx"],
            feeds={"prev": np.array(1, np.int64)},
        )
    )
    cases.append(
        _case(
            "bifurcationdetector_no_prediction", "BifurcationDetector",
            [("src", I64, [4]), ("cur", I64, [5]), ("prev", I64, [])], ["tokens", "idx"],
            feeds={"prev": np.array(1, np.int64)},
        )
    )
    cases.append(_case("dynamictimewarping", "DynamicTimeWarping", [("x", F, [4, 6])], ["y"]))
    cases.append(
        _case(
            "dequantizebfp", "DequantizeBFP", [("x", U8, [10]), ("shape", I64, [2]), ("strides", I64, [2])], ["y"],
            attrs={"bfp_type": 1}, feeds={"shape": np.array([2, 3], np.int64), "strides": np.array([3, 1], np.int64)},
            constants=frozenset({"shape", "strides"}),
        )
    )
    cases.append(_case("quantizebfp", "QuantizeBFP", [("x", F, [2, 3])], ["y", "shape", "strides"], attrs={"bfp_type": 1}))
    b_shape = np.array([8, 5], np.int64)
    cases.append(
        _case(
            "matmulfpq4", "MatMulFpQ4", [("a", F, [2, 3, 8]), ("b", U8, [100]), ("b_shape", I64, [2])], ["y"],
            feeds={"b_shape": b_shape, "b": np.zeros(100, np.uint8)}, constants=frozenset({"b_shape", "b"}),
        )
    )
    cases.append(
        _case(
            "matmulfpq4_unknown", "MatMulFpQ4", [("a", F, ["B", 3, 8]), ("b", U8, [100]), ("b_shape", I64, [2])], ["y"],
        )
    )
    mlp = {"K": 8, "N": 5, "block_size": 32, "activation": "Silu"}
    weight = [("B", U8, [5, 1, 16]), ("scales", F, [5, 1])]
    gate, up = ([(p + n, t, s) for n, t, s in weight] for p in ("gate_", "up_"))
    cases.append(_case("matmulnbitsmlp", "MatMulNBitsMlp", [("a", F, [2, 3, 8]), None, None, *gate, None, *up], ["y"], attrs=mlp))
    cases.append(
        _case(
            "matmulnbitsmlp_skip", "MatMulNBitsMlp",
            [("a", F, ["B", "S", 8]), ("skip", F, ["B", "S", 8]), ("norm", F, [8]), *gate, None, *up],
            ["y", "sum"], attrs=mlp,
        )
    )
    q, k, v = (
        [(p + "B", U8, [n, 1, 16]), (p + "scales", F, [n, 1]), None] for p, n in (("q_", 8), ("k_", 4), ("v_", 4))
    )
    cases.append(
        _case(
            "matmulnbitsqkv", "MatMulNBitsQkv",
            [("a", F, ["B", 3, 8]), ("skip", F, ["B", 3, 8]), ("norm", F, [8]), *q, *k, *v[:2]],
            ["q", "k", "v", "sum"], attrs={"K": 8, "Nq": 8, "Nkv": 4, "block_size": 32},
        )
    )
    paged = [
        ("key_cache", F16, [16, 4, 2, 4]), ("value_cache", F16, [16, 4, 2, 4]), ("lengths", I32, [3]),
        ("past", I32, [2]), ("table", I32, [2, 4]),
    ]
    paged_attrs = {"num_heads": 4, "kv_num_heads": 2}
    cases.append(
        _case(
            "pagedattention", "PagedAttention",
            [("q", F16, ["T", 16]), ("k", F16, ["T", 8]), ("v", F16, ["T", 8]), *paged],
            ["y", "key_out", "value_out"], attrs=paged_attrs,
        )
    )
    cases.append(
        _case(
            "pagedattention_packed", "PagedAttention", [("q", F16, [6, 32]), None, None, *paged],
            ["y", "key_out", "value_out"], attrs=paged_attrs,
        )
    )
    # Two experts, eight bits, hidden size 8, inter size 6.
    cases.append(
        _case(
            "qmoe", "QMoE",
            [("x", F, [5, 8]), ("probs", F, [5, 2]), ("w1", U8, [2, 6, 8]), ("s1", F, [2, 6]), None,
             ("w2", U8, [2, 8, 6]), ("s2", F, [2, 8])],
            ["y"], attrs={"expert_weight_bits": 8, "k": 1},
        )
    )
    cases.append(
        _case(
            "qmoe_symbolic", "QMoE",
            [("x", F, ["B", "S", 8]), ("probs", F, ["T", 2]), ("w1", U8, [2, 6, 8]), ("s1", F, [2, 6]), None,
             ("w2", U8, [2, 8, 6]), ("s2", F, [2, 8])],
            ["y"], attrs={"expert_weight_bits": 8, "k": 1},
        )
    )
    weights = [(f"{p}_weight", I8, [16, n]) for p, n in (("q", 16), ("k", 16), ("v", 8))]
    ordered = {"order_input": 1, "order_weight": 1, "order_output": 1}
    cases.append(
        _case(
            "qorderedattention", "QOrderedAttention",
            [("x", I8, ["B", 3, 16]), *((f"s{i}", F, []) for i in range(4)), *weights,
             *((f"sw{i}", F, []) for i in range(3)), ("qb", F, [16]), ("kb", F, [16]), ("vb", F, [8]),
             ("sqk", F, []), ("ssm", F, []), ("sv", F, [])],
            ["y"], attrs={**ordered, "num_heads": 2, "qkv_hidden_sizes": [16, 16, 8]},
        )
    )
    cases.append(
        _case(
            "qorderedlongformerattention", "QOrderedLongformerAttention",
            [("x", I8, ["B", 8, 16]), ("s0", F, []), ("w", I8, [16, 48]), ("s1", F, []), ("bias", F, [48]),
             ("s2", F, []), ("s3", F, []), ("mask", F16, ["B", 8]), ("gw", I8, [16, 48]), ("s4", F, []),
             ("gb", F, [48]), ("s5", F, []), ("global", I32, ["B", 8]), ("s6", F, [])],
            ["y"], attrs={**ordered, "order_global_weight": 1, "num_heads": 2, "window": 2},
        )
    )
    for keepdims in (0, 1):
        cases.append(
            _case(
                f"reducesuminteger_keepdims_{keepdims}", "ReduceSumInteger", [("x", U8, [2, 3, 4])], ["y"],
                attrs={"axes": [1], "keepdims": keepdims},
            )
        )
    for name, shape in (("tokenizer", [2, 3]), ("tokenizer_1d", [3])):
        cases.append(
            _case(
                name, "Tokenizer", [("x", STR, shape)], ["y"],
                attrs={"mark": 0, "mincharnum": 1, "pad_value": "#", "separators": [" "]},
                feeds={"x": np.full(shape, "one two three", object)},
            )
        )
    cases.append(
        _case(
            "wordconvembedding", "WordConvEmbedding",
            [("x", I32, [2, 3, 6]), ("w", F, [5, 1, 2, 4]), ("b", F, [5]), ("c", F, [9, 4])], ["y"],
            feeds={"x": np.ones([2, 3, 6], np.int32)},
        )
    )
    cases.append(
        _case(
            "wordconvembedding_attributes", "WordConvEmbedding",
            [("x", I32, [2, 6]), ("w", F, [5, 1, 2, 4]), ("b", F, [5]), ("c", F, [9, 4])], ["y"],
            attrs={"embedding_size": 5, "conv_window_size": 2, "char_embedding_size": 4},
            feeds={"x": np.ones([2, 6], np.int32)},
        )
    )
    return cases


def _single_cases() -> list[ContribCase]:
    """Cases with one form only, most of them of operators without a kernel."""
    maps = [(f"f{i}", F, [2, 3, 16, 16]) for i in range(4)]
    boxes = ("boxes", F, [2, 50, 4])
    nms = {
        "background_class": 0, "box_coding": 0, "iou_threshold": 0.5, "max_output_boxes": 7,
        "plugin_version": "1", "score_activation": 0, "score_threshold": 0.1,
    }
    scalars = {"max_length": 7, "min_length": 1, "num_beams": 4, "num_return_sequences": 3}
    return [
        # With symbolic shapes only ONNX Runtime's static inference would answer,
        # which takes the last dimension of v without looking at the head counts.
        _case(
            "linearattention", "LinearAttention",
            [("q", F, [2, 3, 32]), ("k", F, [2, 3, 16]), ("v", F, [2, 3, 12])], ["y", "present"],
            attrs={"q_num_heads": 4, "kv_num_heads": 2, "update_rule": "linear"},
        ),
        # The CPU kernel only runs with a shared cache buffer.
        _case(
            "decodermaskedmultiheadattention_symbolic", "DecoderMaskedMultiHeadAttention",
            [("q", F, ["B", 1, 8]), ("k", F, ["B", 1, 8]), ("v", F, ["B", 1, 8]), None, None,
             ("past_key", F, ["B", 2, 5, 4]), ("past_value", F, ["B", 2, 5, 4])],
            ["y", "present_key", "present_value"], attrs={"num_heads": 2},
        ),
        _case(
            "whisperbeamsearch", "WhisperBeamSearch",
            [("input_features", F, ["B", 80, 3000]), *((name, I32, [1]) for name in scalars),
             ("length_penalty", F, [1]), ("repetition_penalty", F, [1]), None, None, None, None, None,
             ("cross_qk_layer_head", I32, [6, 2])],
            ["sequences", "sequences_scores", "scores", "cross_qk", "non_speech_probs"],
            attrs={"eos_token_id": 9, "pad_token_id": 0, "decoder_start_token_id": 1, "vocab_size": 10,
                   "decoder": _decoder(10, 2, 4)},
            feeds={name: np.array([value], np.int32) for name, value in scalars.items()},
            constants=frozenset(scalars),
        ),
        ContribCase(
            "efficientnms_trt", "EfficientNMS_TRT", "", [boxes, ("scores", F, [2, 50, 9])],
            ["count", "detections", "detection_scores", "classes"], attrs=nms,
        ),
        ContribCase(
            "multilevelcropandresize_trt", "MultilevelCropAndResize_TRT", "", [boxes, *maps], ["y"],
            attrs={"image_size": [8, 8], "plugin_version": "1", "pooled_size": 5},
        ),
        ContribCase(
            "pyramidroialign_trt", "PyramidROIAlign_TRT", "", [boxes, *maps], ["y"],
            attrs={"plugin_version": "1", "pooled_size": 5},
        ),
        ContribCase(
            "disentangledattention_trt", "DisentangledAttention_TRT", "",
            [("a", F, [2, "S", 4]), ("b", F, [2, "S", 5]), ("c", F, [2, "S", 6])], ["y"],
            attrs={"factor": 0.1, "span": 2},
        ),
    ]


CASES: list[ContribCase] = [
    *_cases(), *_generation_cases(), *_legacy_cases(), *_further_cases(), *_single_cases()
]
CASES_BY_NAME: dict[str, ContribCase] = {case.name: case for case in CASES}
assert len(CASES_BY_NAME) == len(CASES), "duplicate contrib case names"
