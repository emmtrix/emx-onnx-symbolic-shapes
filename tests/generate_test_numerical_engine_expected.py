"""Generate expected comparison results for ``tests/test_numerical_engine.py``.

Writes the results with the test's input data injected and the results for
the model as-is (``compare_official_case_without_inputs``).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import onnx
from tests.official_numerical_engine_suite import (
    EXPECTED_RESULTS_PATH,
    OFFICIAL_TEST_KINDS,
    WITHOUT_INPUTS_EXPECTED_RESULTS_PATH,
    OfficialTestCase,
    collect_official_test_cases,
)
from tests.test_numerical_engine import (
    NUMERICAL_ENGINE,
    compare_official_case_with_onnx,
    compare_official_case_without_inputs,
)


def build_expected_results_document(
    compare: Callable[[OfficialTestCase], str] = compare_official_case_with_onnx,
) -> dict[str, object]:
    """Build an extensible JSON document for all official ONNX tests."""
    cases = collect_official_test_cases()
    tests: dict[str, object] = {}
    for case in cases:
        tests[case.case_id] = _build_expected_test_entry(case, compare)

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
    case: OfficialTestCase, compare: Callable[[OfficialTestCase], str]
) -> dict[str, object]:
    return {
        "kind": case.kind,
        "name": case.name,
        "model_name": case.model_name,
        "expected": {
            "comparison_result": compare(case),
        },
    }


def _write(path: Path, document: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    _write(EXPECTED_RESULTS_PATH, build_expected_results_document())
    _write(
        WITHOUT_INPUTS_EXPECTED_RESULTS_PATH,
        build_expected_results_document(
            lambda case: compare_official_case_without_inputs(case, NUMERICAL_ENGINE)
        ),
    )


if __name__ == "__main__":
    main()
