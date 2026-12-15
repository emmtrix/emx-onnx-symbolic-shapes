"""Shared helpers for official ONNX engine test assets."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from onnx.backend.test.loader import load_model_tests

OFFICIAL_TEST_KINDS = (
    "node",
    "real",
    "simple",
    "pytorch-converted",
    "pytorch-operator",
)
EXPECTED_RESULTS_PATH = (
    Path(__file__).resolve().parent / "data" / "test_numerical_engine_expected.json"
)
NUMPY_EXPECTED_RESULTS_PATH = (
    Path(__file__).resolve().parent / "data" / "test_numpy_engine_expected.json"
)
STATUS_PAGE_PATH = (
    Path(__file__).resolve().parent.parent / "docs" / "test-engine-status.md"
)


@dataclass(frozen=True)
class OfficialTestCase:
    """Minimal metadata needed to load one official ONNX test."""

    case_id: str
    kind: str
    name: str
    model_name: str
    model_dir: str | None
    url: str | None
    # In-memory model and first input data set.  Since onnx 1.23 the ``node``
    # tests are no longer shipped as files but generated from their Python
    # case definitions, so ``model_dir`` and ``url`` are both ``None`` there.
    model: Any = field(default=None, compare=False, repr=False)
    input_values: tuple[Any, ...] | None = field(
        default=None, compare=False, repr=False
    )


def collect_official_test_cases() -> list[OfficialTestCase]:
    """Return the full official ONNX backend test suite.

    File-based kinds are loaded from on-disk data; ``node`` tests may be
    provided in memory (``model`` / ``data_sets``) by newer onnx releases.
    """
    cases: list[OfficialTestCase] = []
    for kind in OFFICIAL_TEST_KINDS:
        with warnings.catch_warnings():
            # onnx >= 1.23 builds the ``node`` cases in memory with numpy;
            # that generation emits overflow/deprecation warnings unrelated
            # to the engines under test.  Only those are silenced.
            for category in (RuntimeWarning, DeprecationWarning):
                warnings.filterwarnings(
                    "ignore",
                    category=category,
                    module=r"onnx\.backend\.test\.case\.",
                )
            kind_cases = load_model_tests(kind=kind)
        for case in sorted(kind_cases, key=lambda c: c.name):
            cases.append(
                OfficialTestCase(
                    case_id=f"{kind}::{case.name}",
                    kind=kind,
                    name=case.name,
                    model_name=(
                        Path(case.model_dir).name
                        if case.model_dir is not None
                        else case.model_name
                    ),
                    model_dir=case.model_dir,
                    url=case.url,
                    model=getattr(case, "model", None),
                    input_values=_first_input_values(case),
                )
            )
    return cases


def _first_input_values(case: Any) -> tuple[Any, ...] | None:
    """Return the inputs of the first in-memory data set, if any."""
    data_sets = getattr(case, "data_sets", None)
    if not data_sets:
        return None
    inputs, _outputs = data_sets[0]
    return tuple(inputs)


def declared_dim_params(model: Any) -> frozenset[str]:
    """Return the dimension names the model itself declares.

    These are the ``dim_param`` values of the inputs, outputs and
    ``value_info`` entries of the graph and of all its subgraphs (control
    flow bodies) before inference.  Any other name in an inferred type is
    *generated* by the inference (for example ``unk__0``).
    """
    names: set[str] = set()

    def visit(type_proto: Any) -> None:
        kind = type_proto.WhichOneof("value")
        if kind in ("tensor_type", "sparse_tensor_type"):
            inner = getattr(type_proto, kind)
            if inner.HasField("shape"):
                names.update(d.dim_param for d in inner.shape.dim if d.dim_param)
        elif kind == "sequence_type":
            visit(type_proto.sequence_type.elem_type)
        elif kind == "optional_type":
            visit(type_proto.optional_type.elem_type)
        elif kind == "map_type":
            visit(type_proto.map_type.value_type)

    def visit_graph(graph: Any) -> None:
        for value in [*graph.input, *graph.output, *graph.value_info]:
            visit(value.type)
        for node in graph.node:
            for attribute in node.attribute:
                if attribute.HasField("g"):
                    visit_graph(attribute.g)
                for subgraph in attribute.graphs:
                    visit_graph(subgraph)

    visit_graph(model.graph)
    return frozenset(names)


def first_output_mismatch(
    onnx_outputs: dict[str, dict[str, Any]],
    otsl_outputs: dict[str, dict[str, Any]],
    declared: frozenset[str] = frozenset(),
) -> str | None:
    """Return the first output whose type signatures differ, or ``None``.

    A dimension name that ``onnx.shape_inference`` generates (a name not in
    *declared*) only says that the dimension is unknown.  The engine may
    give a name, a different generated name or a known value in its place,
    as long as every occurrence of the onnx name gets the same one across
    all outputs.  So the engine may use one name where onnx uses several (it
    knows that the dimensions are equal), but not several for one onnx name,
    and not an anonymous ``?``.  Everything else is compared literally, so an
    anonymous onnx dimension or a missing onnx shape must also be missing in
    the engine result.
    """
    if set(onnx_outputs) != set(otsl_outputs):
        return (
            "output names differ: "
            f"OTSL={sorted(otsl_outputs)} ONNX={sorted(onnx_outputs)}"
        )

    renaming: dict[str, int | str] = {}
    for out_name in sorted(onnx_outputs):
        onnx_sig = onnx_outputs[out_name]
        otsl_sig = otsl_outputs[out_name]
        if not _signatures_match(onnx_sig, otsl_sig, declared, renaming):
            return (
                f"output {out_name!r} mismatch: "
                f"OTSL={json.dumps(otsl_sig, sort_keys=True)} "
                f"ONNX={json.dumps(onnx_sig, sort_keys=True)}"
            )
    return None


def _signatures_match(
    onnx_sig: Any, otsl_sig: Any, declared: frozenset[str], renaming: dict[str, int | str]
) -> bool:
    if isinstance(onnx_sig, dict) and isinstance(otsl_sig, dict):
        if set(onnx_sig) != set(otsl_sig):
            return False
        for key, onnx_value in onnx_sig.items():
            otsl_value = otsl_sig[key]
            if key == "shape":
                if len(onnx_value) != len(otsl_value):
                    return False
                if not all(
                    _dims_match(o, a, declared, renaming)
                    for o, a in zip(onnx_value, otsl_value)
                ):
                    return False
            elif not _signatures_match(onnx_value, otsl_value, declared, renaming):
                return False
        return True
    return onnx_sig == otsl_sig


def _dims_match(
    onnx_dim: int | str,
    otsl_dim: int | str,
    declared: frozenset[str],
    renaming: dict[str, int | str],
) -> bool:
    # "?" marks a dimension without value or name.
    if _is_generated(onnx_dim, declared) and otsl_dim != "?":
        return renaming.setdefault(onnx_dim, otsl_dim) == otsl_dim
    return onnx_dim == otsl_dim


def _is_generated(dim: int | str, declared: frozenset[str]) -> bool:
    return isinstance(dim, str) and dim != "?" and dim not in declared


def load_expected_results(path: Path = EXPECTED_RESULTS_PATH) -> dict[str, Any]:
    """Load the JSON document containing expected comparison results."""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def render_status_page(
    document: dict[str, Any],
    numpy_document: dict[str, Any] | None = None,
    reference_status: dict[str, Any] | None = None,
) -> str:
    """Render a markdown status page from the expected-results JSON documents.

    When *numpy_document* is provided, a third column for the numpy engine
    results is included.  When *reference_status* (the frozen shape reference
    comparison) is provided, a shape reference section is added.
    """
    tests = document["tests"]
    numpy_tests = numpy_document["tests"] if numpy_document is not None else None

    histogram: dict[str, int] = {}
    for entry in tests.values():
        result = entry["expected"]["comparison_result"]
        if result != "OK":
            histogram[result] = histogram.get(result, 0) + 1

    numpy_histogram: dict[str, int] = {}
    if numpy_tests is not None:
        for entry in numpy_tests.values():
            result = entry["expected"]["comparison_result"]
            if result != "OK":
                numpy_histogram[result] = numpy_histogram.get(result, 0) + 1

    lines = [
        "# Engine Status",
        "",
        "> This file is automatically generated and verified by `pytest tests/test_engine_status.py`.",
        "",
        f"- Source: `{document['suite']['source']}`",
        f"- ONNX version: `{document['suite']['onnx_version']}`",
        f"- Case count: `{document['suite']['case_count']}`",
        "",
        "## Error Histogram (Numerical Engine)",
        "",
        "| Count | Result |",
        "| ---: | --- |",
    ]

    if histogram:
        for result, count in sorted(
            histogram.items(),
            key=lambda item: (-item[1], item[0]),
        ):
            lines.append(f"| {count} | {_markdown_cell(result)} |")
    else:
        lines.append("| 0 | _No error results_ |")

    if numpy_tests is not None:
        lines += [
            "",
            "## Error Histogram (Numpy Engine)",
            "",
            "| Count | Result |",
            "| ---: | --- |",
        ]
        if numpy_histogram:
            for result, count in sorted(
                numpy_histogram.items(),
                key=lambda item: (-item[1], item[0]),
            ):
                lines.append(f"| {count} | {_markdown_cell(result)} |")
        else:
            lines.append("| 0 | _No error results_ |")

    if reference_status is not None:
        lines += _render_reference_section(reference_status)

    lines += [
        "",
        "## Test Cases",
        "",
    ]

    if numpy_tests is not None:
        lines += [
            "| Case ID | Numerical | Numpy |",
            "| --- | --- | --- |",
        ]
        for case_id, entry in sorted(tests.items()):
            numerical_result = _markdown_cell(entry["expected"]["comparison_result"])
            numpy_entry = numpy_tests.get(case_id, {})
            numpy_result = _markdown_cell(
                numpy_entry.get("expected", {}).get("comparison_result", "?")
            )
            lines.append(
                f"| {_markdown_cell(case_id)} | {numerical_result} | {numpy_result} |"
            )
    else:
        lines += [
            "| Case ID | Result |",
            "| --- | --- |",
        ]
        for case_id, entry in sorted(tests.items()):
            comparison_result = _markdown_cell(entry["expected"]["comparison_result"])
            lines.append(f"| {_markdown_cell(case_id)} | {comparison_result} |")

    return "\n".join(lines) + "\n"


_REFERENCE_CATEGORIES = (
    "missing",
    "extra",
    "type",
    "dtype",
    "rank",
    "conflict",
    "less_precise",
    "more_precise",
    "naming",
)


def _reference_counts(result: Any) -> dict[str, int]:
    """Count mismatches per category in one frozen reference result."""
    if result == "OK":
        return {}
    return {category: len(names) for category, names in result.items()}


def _format_counts(counts: dict[str, int]) -> str:
    if not counts:
        return "OK"
    order = (*_REFERENCE_CATEGORIES, "error")
    return ", ".join(f"{c} {counts[c]}" for c in order if c in counts)


def _render_reference_section(reference_status: dict[str, Any]) -> list[str]:
    cases = reference_status["cases"]
    engines = sorted({engine for entry in cases.values() for engine in entry})
    header = ["Engine", "Cases OK", *_REFERENCE_CATEGORIES, "error"]
    lines = [
        "",
        "## Shape References",
        "",
        "Every named tensor compared against `tests/reference` "
        "(see `tests/reference/README.md`). The category columns count "
        "mismatching tensors; *error* counts cases whose comparison failed.",
        "",
        "| " + " | ".join(header) + " |",
        "| --- | " + " | ".join("---:" for _ in header[1:]) + " |",
    ]
    for engine in engines:
        totals: dict[str, int] = {}
        ok = 0
        for entry in cases.values():
            counts = _reference_counts(entry[engine])
            ok += not counts
            for category, count in counts.items():
                totals[category] = totals.get(category, 0) + count
        cells = [engine, f"{ok} / {len(cases)}"]
        cells += [str(totals.get(c, 0)) for c in header[2:]]
        lines.append("| " + " | ".join(cells) + " |")

    lines += [
        "",
        "### Reference Mismatches",
        "",
        "| Case ID | " + " | ".join(engines) + " |",
        "| --- | " + " | ".join("---" for _ in engines) + " |",
    ]
    for case_id, entry in sorted(cases.items()):
        if all(entry[engine] == "OK" for engine in engines):
            continue
        cells = [_markdown_cell(_format_counts(_reference_counts(entry[e]))) for e in engines]
        lines.append(f"| {_markdown_cell(case_id)} | " + " | ".join(cells) + " |")
    return lines


def _markdown_cell(value: Any) -> str:
    text = str(value)
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>")
