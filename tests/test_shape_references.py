"""Compare both OTSL engines against the per-test-case shape references.

The reference files in ``tests/reference`` state what shape inference should
produce for every official ONNX backend test (see ``tests/shape_reference.py``).
Where an engine does not reach the reference yet, the difference is frozen in
``tests/data/shape_reference_status.json``, so any change, improvement or
regression, shows up as a test failure.

After an intentional change:

* engine result changed, reference still right:
  ``python -m tests.generate_shape_reference_status``
* reference itself was wrong or the expected result changed:
  ``python -m tests.update_shape_references <case pattern>`` and review the diff.
"""

from __future__ import annotations

import pytest

from tests.official_numerical_engine_suite import (
    OfficialTestCase,
    collect_official_test_cases,
)
from tests.shape_reference import (
    ENGINE_NAMES,
    REFERENCE_DIR,
    REFERENCE_STATUS_PATH,
    compare_case_with_reference,
    load_reference_status,
    reference_path,
)

_CASES = collect_official_test_cases()
_STATUS = (
    load_reference_status()["cases"] if REFERENCE_STATUS_PATH.exists() else {}
)
_PARAMS = [
    pytest.param(case, engine, id=f"{engine}::{case.case_id}")
    for case in _CASES
    for engine in ENGINE_NAMES
    if case.case_id in _STATUS
]


def test_every_official_case_has_a_reference() -> None:
    expected = {reference_path(case) for case in _CASES}
    present = set(REFERENCE_DIR.glob("*/*.json"))
    assert sorted(map(str, expected - present)) == [], "missing reference files"
    assert sorted(map(str, present - expected)) == [], "orphaned reference files"


def test_status_covers_every_official_case() -> None:
    assert set(_STATUS) == {case.case_id for case in _CASES}


@pytest.mark.parametrize(("case", "engine"), _PARAMS)
def test_engine_matches_reference(case: OfficialTestCase, engine: str) -> None:
    expected = _STATUS[case.case_id][engine]
    actual = compare_case_with_reference(case, engine)
    assert actual == expected, (
        f"{case.case_id} ({engine}): frozen {expected!r}, now {actual!r}"
    )
