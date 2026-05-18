"""Helpers for running the C shape-inference executable from pytest."""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import onnx
from onnx import ModelProto
from onnx import shape_inference

from otsl.numerical_engine import OtslNumericalShapeInferenceEngine
from tests.official_numerical_engine_suite import OfficialTestCase
from tests.test_numerical_engine import (
    _first_output_mismatch,
    _get_output_signatures,
    _inject_constant_inputs,
    _load_first_input_data_set,
    _resolve_model_path,
)

ROOT = Path(__file__).resolve().parent.parent
OTSL_C_DIR = ROOT / "otsl-c"
OTSL_C_BUILD_DIR = OTSL_C_DIR / "build"
OTSL_C_BUILD_LOCK_DIR = OTSL_C_BUILD_DIR / ".build.lock"


@dataclass(frozen=True)
class CEngineOfficialComparison:
    """Comparison results for one official ONNX case."""

    c_vs_onnx: str
    c_vs_numerical: str


def _find_c_engine_executable() -> Path:
    candidates = (
        OTSL_C_BUILD_DIR / "otsl-c-test-runner.exe",
        OTSL_C_BUILD_DIR / "otsl-c-test-runner",
        OTSL_C_BUILD_DIR / "Debug" / "otsl-c-test-runner.exe",
        OTSL_C_BUILD_DIR / "Release" / "otsl-c-test-runner.exe",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def build_c_engine(*, force: bool = False) -> Path:
    """Configure and build the C engine, returning the executable path."""
    if shutil.which("cmake") is None:
        raise RuntimeError("cmake is not available")

    executable = _find_c_engine_executable()
    if executable.exists() and not force:
        return executable

    with _c_engine_build_lock():
        executable = _find_c_engine_executable()
        if executable.exists() and not force:
            return executable

        subprocess.run(
            ["cmake", "-S", str(OTSL_C_DIR), "-B", str(OTSL_C_BUILD_DIR)],
            check=True,
            cwd=ROOT,
        )
        subprocess.run(
            ["cmake", "--build", str(OTSL_C_BUILD_DIR)],
            check=True,
            cwd=ROOT,
        )

        executable = _find_c_engine_executable()
    if not executable.exists():
        raise FileNotFoundError(f"C engine executable not found at {executable}")
    return executable


@contextmanager
def _c_engine_build_lock(timeout_seconds: float = 120.0):
    """Serialize CMake builds across pytest-xdist workers."""
    OTSL_C_BUILD_DIR.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            os.mkdir(OTSL_C_BUILD_LOCK_DIR)
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for the C engine build lock")
            time.sleep(0.1)

    try:
        yield
    finally:
        try:
            OTSL_C_BUILD_LOCK_DIR.rmdir()
        except FileNotFoundError:
            pass


def run_c_engine(executable: Path, model: ModelProto, tmp_path: Path) -> dict[str, Any]:
    """Serialize *model*, run the C executable, and return decoded JSON."""
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(model.SerializeToString())
    completed = subprocess.run(
        [str(executable), str(model_path)],
        check=True,
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    return json.loads(completed.stdout)


def compare_c_engine_with_numerical(
    executable: Path,
    model: ModelProto,
    tmp_path: Path,
) -> str:
    """Return ``OK`` or a deterministic mismatch string for the C engine."""
    numerical_outputs = _get_output_signatures(
        OtslNumericalShapeInferenceEngine().infer_shapes(copy.deepcopy(model))
    )
    c_outputs = run_c_engine(executable, model, tmp_path)
    return _first_output_mismatch(numerical_outputs, c_outputs) or "OK"


def compare_official_case_with_reference_engines(
    executable: Path,
    case: OfficialTestCase,
    tmp_path: Path,
) -> CEngineOfficialComparison:
    """Compare C output with both ONNX and the Python numerical engine."""
    try:
        model = onnx.load(_resolve_model_path(case))
        enriched_model = _inject_constant_inputs(
            model,
            _load_first_input_data_set(model, case),
        )
        c_outputs = run_c_engine(executable, enriched_model, tmp_path)
    except Exception as exc:  # noqa: BLE001
        result = f"{type(exc).__name__}: {exc}"
        return CEngineOfficialComparison(c_vs_onnx=result, c_vs_numerical=result)

    try:
        onnx_outputs = _get_output_signatures(
            shape_inference.infer_shapes(copy.deepcopy(enriched_model))
        )
        c_vs_onnx = _first_output_mismatch(onnx_outputs, c_outputs) or "OK"
    except Exception as exc:  # noqa: BLE001
        c_vs_onnx = f"{type(exc).__name__}: {exc}"

    try:
        numerical_outputs = _get_output_signatures(
            OtslNumericalShapeInferenceEngine().infer_shapes(
                copy.deepcopy(enriched_model)
            )
        )
        c_vs_numerical = _first_output_mismatch(numerical_outputs, c_outputs) or "OK"
    except Exception as exc:  # noqa: BLE001
        c_vs_numerical = f"{type(exc).__name__}: {exc}"

    return CEngineOfficialComparison(
        c_vs_onnx=c_vs_onnx,
        c_vs_numerical=c_vs_numerical,
    )
