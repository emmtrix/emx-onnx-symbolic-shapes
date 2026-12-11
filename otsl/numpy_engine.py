"""OTSL-based numpy shape inference engine for ONNX models.

This module provides an :func:`infer_shapes` function whose interface mirrors
``onnx.shape_inference.infer_shapes``.  Unlike the numerical engine which works
with plain Python ints, this engine represents shape dimensions as numpy
scalars (``np.int64``) so that all internal arithmetic is performed by numpy.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from onnx import ModelProto

from .numerical_engine import DimValue, OtslNumericalShapeInferenceEngine

__all__ = ["infer_shapes", "OtslNumpyShapeInferenceEngine"]


_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1


def _to_numpy_shape(shape: list[DimValue]) -> list[Any]:
    """Convert a shape list so that concrete integer dims are ``np.int64``."""
    return [
        np.int64(d) if isinstance(d, int) and not isinstance(d, bool) else d
        for d in shape
    ]


def _numpy_int_values(values: list[Any]) -> list[Any]:
    """Convert integer values in a list to ``np.int64``."""
    return [
        np.int64(v) if isinstance(v, int) and not isinstance(v, bool) else v
        for v in values
    ]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class OtslNumpyShapeInferenceEngine(OtslNumericalShapeInferenceEngine):
    """Numpy-based shape inference engine backed by OTSL operator specifications.

    Identical in interface to
    :class:`~otsl.numerical_engine.OtslNumericalShapeInferenceEngine` but
    dimensions are represented as ``np.int64`` scalars internally so that all
    shape arithmetic is carried out by numpy rather than plain Python.

    Usage::

        engine = OtslNumpyShapeInferenceEngine()
        inferred_model = engine.infer_shapes(model)
    """

    def _shape(self, shape: list[DimValue]) -> list[Any]:
        return _to_numpy_shape(shape)

    def _values(self, values: list[Any]) -> list[Any]:
        return _numpy_int_values(values)

    def _float_initializer_value(self, value: float) -> Any:
        if value == int(value) and _INT64_MIN <= value <= _INT64_MAX:
            return np.int64(int(value))
        return value


# Module-level convenience function matching ``onnx.shape_inference.infer_shapes``.
_DEFAULT_ENGINE: OtslNumpyShapeInferenceEngine | None = None


def infer_shapes(model: ModelProto) -> ModelProto:
    """Infer shapes for *model* using OTSL specifications with numpy arithmetic.

    Drop-in replacement for ``onnx.shape_inference.infer_shapes``.
    """
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = OtslNumpyShapeInferenceEngine()
    return _DEFAULT_ENGINE.infer_shapes(model)
