"""Generate expected comparison results for ``tests/test_sympy_engine.py``."""

from __future__ import annotations

import json

import onnx
from tests.official_numerical_engine_suite import (
    OFFICIAL_TEST_KINDS,
    collect_official_test_cases,
)
from tests.test_sympy_engine import (
    EXPECTED_RESULTS_PATH,
    compare_official_case_with_onnx_sympy,
)


def build_expected_results_document() -> dict[str, object]:
    """Build the expected-results document for all official ONNX tests."""
    cases = collect_official_test_cases()
    return {
        "schema_version": 1,
        "suite": {
            "source": "onnx.backend.test",
            "onnx_version": onnx.__version__,
            "case_count": len(cases),
            "kinds": list(OFFICIAL_TEST_KINDS),
        },
        "tests": {
            case.case_id: {
                "kind": case.kind,
                "name": case.name,
                "model_name": case.model_name,
                "expected": {
                    "comparison_result": compare_official_case_with_onnx_sympy(case),
                },
            }
            for case in cases
        },
    }


def main() -> None:
    EXPECTED_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    document = build_expected_results_document()
    EXPECTED_RESULTS_PATH.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
