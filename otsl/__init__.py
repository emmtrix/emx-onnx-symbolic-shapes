"""OTSL - ONNX Type and Shape Language reference implementation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .embedding import embed_spec, embedded_specs, remove_spec
from .loader import load_all_specs, load_spec
from .parser import parse, parse_rules

if TYPE_CHECKING:
    from onnx import ModelProto

__all__ = [
    "parse",
    "parse_rules",
    "load_spec",
    "load_all_specs",
    "embed_spec",
    "embedded_specs",
    "remove_spec",
    "infer_shapes",
]


def infer_shapes(model: ModelProto) -> ModelProto:
    """Infer shapes for *model* with the reference engine (the sympy engine).

    Replacement for ``onnx.shape_inference.infer_shapes(model)`` (without
    its keyword arguments).  The engines
    are imported on first use, so parsing and loading specs needs neither
    onnx, numpy nor sympy.  The numerical engine, which keeps no dimension
    expressions, is ``otsl.numerical_engine.infer_shapes``.
    """
    from .sympy_engine import infer_shapes as sympy_infer_shapes

    return sympy_infer_shapes(model)
