"""Write shape reference files from an inference result.

Usage::

    python -m tests.update_shape_references [--source numerical|numpy|onnx]
                                            [--missing-only] [PATTERN ...]

``PATTERN`` is an ``fnmatch`` pattern on the case id, e.g.
``'node::test_unique*'``.  Without a pattern only ``--missing-only`` is
allowed, which creates references for new official cases (for example after an
onnx upgrade) and leaves every existing file alone.

The reference states what *should* come out, so overwriting it with the
current engine result is only right after checking that result.  Review the
diff of ``tests/reference`` before committing, then rerun
``python -m tests.generate_shape_reference_status``.
"""

from __future__ import annotations

import argparse
import copy
import fnmatch
import sys
import warnings

from onnx import ModelProto, shape_inference

from tests.official_numerical_engine_suite import collect_official_test_cases
from tests.shape_reference import (
    build_probe_model,
    build_report,
    engine_infer,
    reference_path,
    write_reference,
)


def _infer(source: str, probe: ModelProto) -> ModelProto:
    if source == "onnx":
        return shape_inference.infer_shapes(copy.deepcopy(probe), data_prop=True)
    return engine_infer(source)(copy.deepcopy(probe))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--source", choices=("numerical", "numpy", "onnx"), default="numerical"
    )
    parser.add_argument("--missing-only", action="store_true")
    parser.add_argument("patterns", nargs="*")
    args = parser.parse_args(argv)
    if not args.patterns and not args.missing_only:
        parser.error("give a case pattern or --missing-only")

    written = failed = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for case in collect_official_test_cases():
            if args.patterns and not any(
                fnmatch.fnmatchcase(case.case_id, p) for p in args.patterns
            ):
                continue
            if args.missing_only and reference_path(case).exists():
                continue
            probe = build_probe_model(case)
            try:
                inferred = _infer(args.source, probe)
            except Exception as exc:  # noqa: BLE001
                print(f"{case.case_id}: {args.source} failed ({exc}); "
                      "reference left unchanged", file=sys.stderr)
                failed += 1
                continue
            path = write_reference(case, build_report(probe, inferred))
            print(path)
            written += 1
    print(f"{written} reference file(s) written, {failed} failed", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
