"""Freeze the reference comparison results for ``tests/test_shape_references.py``."""

from __future__ import annotations

import json
import warnings

import onnx

from tests.official_numerical_engine_suite import collect_official_test_cases
from tests.shape_reference import (
    ENGINE_NAMES,
    REFERENCE_STATUS_PATH,
    compare_case_with_reference,
)


def build_status_document() -> dict[str, object]:
    cases = collect_official_test_cases()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        results = {
            case.case_id: {
                engine: compare_case_with_reference(case, engine)
                for engine in ENGINE_NAMES
            }
            for case in cases
        }
    return {
        "schema_version": 1,
        "onnx_version": onnx.__version__,
        "case_count": len(cases),
        "cases": results,
    }


def main() -> None:
    REFERENCE_STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    REFERENCE_STATUS_PATH.write_text(
        json.dumps(build_status_document(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
