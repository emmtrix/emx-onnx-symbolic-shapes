"""Pipeline tests for the C OTSL shape-inference executable."""

from __future__ import annotations

import pytest

from tests.c_engine_runner import (
    build_c_engine,
    compare_official_case_with_reference_engines,
)
from tests.official_numerical_engine_suite import (
    C_EXPECTED_RESULTS_PATH,
    collect_official_test_cases,
    load_expected_results,
)

_OFFICIAL_CASES = collect_official_test_cases()
_EXPECTED_RESULTS = load_expected_results(C_EXPECTED_RESULTS_PATH)
_EXPECTED_TESTS = _EXPECTED_RESULTS["tests"]
_OFFICIAL_CASE_PARAMS = [
    pytest.param(case, id=case.case_id)
    for case in _OFFICIAL_CASES
    if case.case_id in _EXPECTED_TESTS
]


@pytest.fixture(scope="session")
def c_engine_executable():
    try:
        return build_c_engine()
    except RuntimeError as exc:
        pytest.skip(str(exc))


@pytest.mark.parametrize("case", _OFFICIAL_CASE_PARAMS)
def test_c_engine_runs_against_expected_official_cases(
    c_engine_executable,
    case,
    tmp_path,
) -> None:
    comparison = compare_official_case_with_reference_engines(
        c_engine_executable,
        case,
        tmp_path,
    )
    expected = _EXPECTED_TESTS[case.case_id]["expected"]

    assert comparison.c_vs_onnx == expected["c_vs_onnx"]
    assert comparison.c_vs_numerical == expected["c_vs_numerical"]
