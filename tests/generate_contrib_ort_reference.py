"""Record what ONNX Runtime infers for the contrib cases.

Usage (needs ``onnxruntime`` in addition to the test dependencies)::

    python -m tests.generate_contrib_ort_reference

Writes ``tests/data/contrib_ort_reference.json``. For every case of
``tests.contrib_ort_cases`` it stores, per output:

- ``static``: the type and shape from ONNX Runtime's own type and shape
  inference (``InferenceSession.get_outputs()`` on the untyped graph outputs).
  A dimension is an ``int``, a name (``str``) or ``null`` for unknown; a
  shape is ``null`` when the rank is unknown (ONNX Runtime reports it as
  ``[]``, so the cases have no scalar outputs).
- ``runtime``: for cases with concrete input shapes, the element type and
  shape of each output of a real run on the CPU provider (random inputs,
  fixed ones from the case's ``feeds``; ``null`` for an optional output the
  kernel does not produce), or the error of that run.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import onnxruntime as ort
from onnx import helper

from tests.contrib_ort_cases import CASES, REFERENCE_PATH, ContribCase

_TYPE_NAMES = {
    "tensor(float)": "FLOAT",
    "tensor(float16)": "FLOAT16",
    "tensor(bfloat16)": "BFLOAT16",
    "tensor(double)": "DOUBLE",
    "tensor(bool)": "BOOL",
    "tensor(int8)": "INT8",
    "tensor(int16)": "INT16",
    "tensor(uint16)": "UINT16",
    "tensor(uint32)": "UINT32",
    "tensor(string)": "STRING",
    "tensor(uint8)": "UINT8",
    "tensor(int32)": "INT32",
    "tensor(int64)": "INT64",
}


def _session(case: ContribCase) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.log_severity_level = 3
    return ort.InferenceSession(
        case.model(constants_as_inputs=case.ort_constants_as_inputs).SerializeToString(), options, providers=["CPUExecutionProvider"]
    )


def _static(session: ort.InferenceSession) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for out in session.get_outputs():
        shape = out.shape
        # ONNX Runtime reports an unknown shape as []; no case has a scalar output.
        result[out.name] = {
            "type": _TYPE_NAMES.get(out.type, out.type),
            "shape": [d if isinstance(d, (int, str)) else None for d in shape] if shape else None,
        }
    return result


def _feed(case: ContribCase, rng: np.random.Generator) -> dict[str, np.ndarray]:
    feeds: dict[str, np.ndarray] = {}
    for inp in case.inputs:
        if inp is None or (inp[0] in case.constants and not case.ort_constants_as_inputs):
            continue
        name, elem_type, shape = inp
        if name in case.feeds:
            feeds[name] = case.feeds[name]
            continue
        dtype = helper.tensor_dtype_to_np_dtype(elem_type)
        if np.issubdtype(dtype, np.integer):
            info = np.iinfo(dtype)
            feeds[name] = np.asarray(rng.integers(max(info.min, -8), min(info.max, 8), size=shape)).astype(dtype)
        elif "scale" in name:
            # Quantization scales must be positive.
            feeds[name] = np.asarray(np.abs(rng.standard_normal(size=shape)) + 0.1).astype(dtype)
        else:
            feeds[name] = np.asarray(rng.standard_normal(size=shape)).astype(dtype)
    return feeds


def _runtime(case: ContribCase, session: ort.InferenceSession) -> dict[str, Any]:
    rng = np.random.default_rng(0)
    try:
        values = session.run(None, _feed(case, rng))
    except Exception as exc:  # noqa: BLE001 - recorded, not raised
        return {"error": str(exc).splitlines()[0][:300]}
    outputs = {}
    for out, value in zip(session.get_outputs(), values):
        if value is None:
            # An optional output the kernel does not produce.
            outputs[out.name] = None
            continue
        array = np.asarray(value)
        outputs[out.name] = {
            "type": helper.tensor_dtype_to_string(helper.np_dtype_to_tensor_dtype(array.dtype)).removeprefix("TensorProto."),
            "shape": list(array.shape),
        }
    return {"outputs": outputs}


def build_reference() -> dict[str, Any]:
    cases: dict[str, Any] = {}
    for case in CASES:
        entry: dict[str, Any] = {}
        try:
            session = _session(case)
        except Exception as exc:  # noqa: BLE001 - recorded, not raised
            entry["load_error"] = str(exc).splitlines()[0][:300]
            cases[case.name] = entry
            continue
        entry["static"] = _static(session)
        if case.concrete:
            entry["runtime"] = _runtime(case, session)
        cases[case.name] = entry
    return {"onnxruntime_version": ort.__version__, "cases": cases}


def main() -> None:
    reference = build_reference()
    REFERENCE_PATH.write_text(json.dumps(reference, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {REFERENCE_PATH} ({len(reference['cases'])} cases)")


if __name__ == "__main__":
    main()
