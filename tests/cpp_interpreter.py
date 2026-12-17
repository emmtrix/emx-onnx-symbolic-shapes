"""Run the C++ OTSL interpreter (``cpp/``) on the official ONNX backend tests.

The interpreter is built separately (``cpp/README.md``); the environment
variable ``OTSL_CPP_INFER`` names its ``otsl_infer`` binary.  The binary runs
onnx's own C++ ``InferShapes`` with the bundled OTSL specs as the inference
functions of the operators.

Every case is compared with its shape reference exactly as the Python engines
are (``tests/shape_reference.py``).  The C++ interpreter is expected to give
the result of the numerical engine; where it does not, the difference is
frozen in ``tests/data/cpp_interpreter_status.json``
(``python -m tests.generate_cpp_interpreter_status``).
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import onnx

from tests.official_numerical_engine_suite import OfficialTestCase
from tests.shape_reference import (
    Result,
    build_probe_model,
    build_report,
    compare_reports,
    fixed_dim_params,
    load_reference,
    reference_path,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SPECS_DIR = REPO_ROOT / "otsl" / "specs"
CPP_STATUS_PATH = Path(__file__).resolve().parent / "data" / "cpp_interpreter_status.json"
BINARY_ENV = "OTSL_CPP_INFER"


def cpp_binary() -> Path | None:
    """The ``otsl_infer`` binary named by ``OTSL_CPP_INFER``, if it exists."""
    value = os.environ.get(BINARY_ENV)
    if not value:
        return None
    path = Path(value)
    return path if path.is_file() else None


def run_batch(binary: Path, pairs: list[tuple[Path, Path]], *args: str) -> dict[str, dict[str, Any]]:
    """Run ``otsl_infer`` on (input, output) model paths; return its JSON lines by input path."""
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as batch:
        batch.write("\n".join(f"{src}\t{dst}" for src, dst in pairs))
    try:
        proc = subprocess.run(
            [str(binary), "--specs", str(SPECS_DIR), *args, "--batch", batch.name],
            capture_output=True,
            text=True,
            check=True,
        )
    finally:
        os.unlink(batch.name)
    lines = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    return {line["model"]: line for line in lines}


def compare_cases_with_reference(
    binary: Path, cases: list[OfficialTestCase], workdir: Path
) -> dict[str, Result]:
    """Return the reference comparison result of the C++ interpreter per case.

    A model the interpreter fails on is reported as ``{"error": ["cpp"]}``.
    """
    probes: dict[str, tuple[onnx.ModelProto, Path, Path]] = {}
    for index, case in enumerate(cases):
        probe = build_probe_model(case)
        src = workdir / f"{index}.onnx"
        dst = workdir / f"{index}.out.onnx"
        onnx.save(probe, src)
        probes[case.case_id] = (probe, src, dst)
    lines = run_batch(binary, [(src, dst) for _, src, dst in probes.values()])
    results: dict[str, Result] = {}
    for case in cases:
        probe, src, dst = probes[case.case_id]
        line = lines.get(str(src), {"error": "no output"})
        if "error" in line:
            results[case.case_id] = {"error": ["cpp"]}
            continue
        reference = load_reference(reference_path(case))
        actual = build_report(probe, onnx.load(dst))
        results[case.case_id] = compare_reports(reference, actual, fixed_dim_params(probe))
    return results


def load_cpp_status(path: Path = CPP_STATUS_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
