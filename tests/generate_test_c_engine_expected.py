"""Generate expected comparison results for ``tests/test_c_engine.py``."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import onnx
from tests.c_engine_runner import (
    CEngineOfficialComparison,
    build_c_engine,
    compare_official_case_with_reference_engines,
)
from tests.official_numerical_engine_suite import (
    C_EXPECTED_RESULTS_PATH,
    OFFICIAL_TEST_KINDS,
    OfficialTestCase,
    collect_official_test_cases,
)


def build_expected_results_document() -> dict[str, object]:
    """Build an extensible JSON document for the current C engine state."""
    executable = build_c_engine(force=True)
    cases = collect_official_test_cases()
    tests: dict[str, object] = {}

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        for case in cases:
            tests[case.case_id] = _build_expected_test_entry(
                case,
                compare_official_case_with_reference_engines(
                    executable,
                    case,
                    tmp_path,
                ),
            )

    return {
        "schema_version": 1,
        "suite": {
            "source": "onnx.backend.test",
            "onnx_version": onnx.__version__,
            "case_count": len(cases),
            "kinds": list(OFFICIAL_TEST_KINDS),
        },
        "tests": tests,
    }


def _build_expected_test_entry(
    case: OfficialTestCase,
    comparison: CEngineOfficialComparison,
) -> dict[str, object]:
    return {
        "kind": case.kind,
        "name": case.name,
        "model_name": case.model_name,
        "expected": {
            "c_vs_onnx": comparison.c_vs_onnx,
            "status": _status(comparison.c_vs_onnx),
        },
    }


def _status(*results: str) -> str:
    return "passing" if all(result == "OK" for result in results) else "failing"


def main() -> None:
    C_EXPECTED_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    document = build_expected_results_document()
    C_EXPECTED_RESULTS_PATH.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
