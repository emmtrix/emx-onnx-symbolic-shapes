"""Freeze where the C++ interpreter differs from the numerical engine.

Needs the ``otsl_infer`` binary in ``OTSL_CPP_INFER`` (see ``cpp/README.md``)::

    python -m tests.generate_cpp_interpreter_status
"""

from __future__ import annotations

import json
import sys
import tempfile
import warnings
from pathlib import Path

import onnx

from tests.cpp_interpreter import (
    BINARY_ENV,
    CPP_STATUS_PATH,
    compare_cases_with_reference,
    cpp_binary,
)
from tests.official_numerical_engine_suite import collect_official_test_cases
from tests.shape_reference import load_reference_status


def build_status_document(binary: Path) -> dict[str, object]:
    cases = collect_official_test_cases()
    numerical = {
        case_id: results["numerical"]
        for case_id, results in load_reference_status()["cases"].items()
    }
    with tempfile.TemporaryDirectory() as workdir, warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        results = compare_cases_with_reference(binary, cases, Path(workdir))
    deviations = {
        case_id: result
        for case_id, result in results.items()
        if result != numerical[case_id]
    }
    return {
        "schema_version": 1,
        "onnx_version": onnx.__version__,
        "case_count": len(cases),
        "deviations": deviations,
    }


def main() -> None:
    binary = cpp_binary()
    if binary is None:
        sys.exit(f"{BINARY_ENV} must name the otsl_infer binary")
    CPP_STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    CPP_STATUS_PATH.write_text(
        json.dumps(build_status_document(binary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {CPP_STATUS_PATH}")


if __name__ == "__main__":
    main()
