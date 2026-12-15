"""Snapshot test for the generated markdown status page."""

from __future__ import annotations

from tests.official_numerical_engine_suite import (
    STATUS_PAGE_PATH,
    SYMPY_EXPECTED_RESULTS_PATH,
    load_expected_results,
    render_status_page,
)
from tests.shape_reference import REFERENCE_STATUS_PATH, load_reference_status


def test_generated_status_page_matches_snapshot() -> None:
    expected = STATUS_PAGE_PATH.read_text(encoding="utf-8")
    sympy_document = (
        load_expected_results(SYMPY_EXPECTED_RESULTS_PATH)
        if SYMPY_EXPECTED_RESULTS_PATH.exists()
        else None
    )
    actual = render_status_page(
        load_expected_results(),
        load_reference_status() if REFERENCE_STATUS_PATH.exists() else None,
        sympy_document,
    )
    assert actual == expected
