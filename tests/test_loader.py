"""Tests for the OTSL spec loader."""

import dataclasses
from collections.abc import Iterator

from otsl.ast import Identifier, LetStmt, ShapeSpec
from otsl.loader import (
    load_all_spec_blocks,
    load_all_specs,
    load_spec,
    load_spec_blocks,
    normalize_domain,
    spec_domains,
)
import pytest

from otsl.numerical_engine import _TYPE_NAME_CONSTANTS


class TestLoadSpec:
    def test_load_matmul(self) -> None:
        spec = load_spec("matmul")
        assert isinstance(spec, ShapeSpec)
        assert len(spec.inputs) == 2
        assert spec.outputs == ["Y"]

    def test_load_concat(self) -> None:
        spec = load_spec("concat")
        assert isinstance(spec, ShapeSpec)
        assert spec.inputs[0].variadic is True

    def test_load_relu(self) -> None:
        spec = load_spec("relu")
        assert isinstance(spec, ShapeSpec)

    def test_load_nonexistent(self) -> None:
        with pytest.raises(FileNotFoundError):
            load_spec("nonexistent_operator")


class TestLoadAllSpecs:
    def test_load_all(self) -> None:
        specs = load_all_specs()
        assert isinstance(specs, dict)
        expected_names = {
            "add", "concat", "flatten", "gather", "gemm",
            "matmul", "nonzero", "relu", "reshape", "softmax",
            "squeeze", "transpose", "unsqueeze",
        }
        assert expected_names.issubset(specs.keys())
        for name, spec in specs.items():
            assert isinstance(spec, ShapeSpec), f"{name} did not parse to ShapeSpec"

    def test_all_specs_have_outputs(self) -> None:
        specs = load_all_specs()
        for name, spec in specs.items():
            assert len(spec.outputs) >= 1, f"{name} has no outputs"


class TestDomains:
    def test_default_domain_spellings(self) -> None:
        assert normalize_domain("") == ""
        assert normalize_domain("ai.onnx") == ""
        assert normalize_domain("ai.onnx.ml") == "ai.onnx.ml"

    def test_spec_domains(self) -> None:
        domains = spec_domains()
        assert domains[0] == ""
        assert {"ai.onnx.ml", "ai.onnx.preview", "ai.onnx.preview.training"} <= set(
            domains
        )

    def test_load_spec_of_a_domain(self) -> None:
        spec = load_spec("treeensemble", domain="ai.onnx.ml")
        assert isinstance(spec, ShapeSpec)
        with pytest.raises(FileNotFoundError):
            load_spec("treeensemble")

    def test_load_all_specs_of_a_domain(self) -> None:
        assert set(load_all_specs("ai.onnx.preview.training")) == {
            "adagrad", "adam", "gradient", "momentum",
        }
        assert "treeensemble" not in load_all_specs()
        assert load_all_specs("ai.onnx") == load_all_specs()
        assert load_all_specs("com.example.nonexistent") == {}

    def test_load_spec_by_opset(self) -> None:
        old, new = load_spec_blocks("dropout")
        assert load_spec("dropout", opset=7) is not None
        assert load_spec("dropout", opset=9) == old
        assert load_spec("dropout", opset=10) == new
        assert load_spec("dropout") == new
        assert load_all_specs(opset=9)["dropout"] == old
        assert load_all_specs()["dropout"] == new

    def test_load_spec_without_a_matching_block(self, tmp_path, monkeypatch) -> None:
        import otsl.loader as loader

        (tmp_path / "onlyold.otsl").write_text(
            "rules opset < 5 { inputs X; outputs Y; }", encoding="utf-8"
        )
        monkeypatch.setattr(loader, "_SPECS_DIR", tmp_path)
        with pytest.raises(LookupError):
            load_spec("onlyold", opset=5)
        assert "onlyold" in load_all_specs(opset=4)
        assert "onlyold" not in load_all_specs()

    def test_invalid_domain(self) -> None:
        for domain in ("..", "a/b", "a\\b", "C:", "C:x"):
            with pytest.raises(ValueError):
                load_spec("relu", domain=domain)


def _names(node: object) -> Iterator[str]:
    if isinstance(node, Identifier):
        yield node.name
    elif isinstance(node, (list, tuple)):
        for item in node:
            yield from _names(item)
    elif dataclasses.is_dataclass(node):
        for field in dataclasses.fields(node):
            yield from _names(getattr(node, field.name))


@pytest.mark.parametrize("domain", spec_domains())
def test_specs_only_use_declared_names(domain: str) -> None:
    """``type(X)`` of an undeclared name is an unknown type, not an error."""
    for op_type, blocks in load_all_spec_blocks(domain).items():
        for spec in blocks:
            declared = {*_TYPE_NAME_CONSTANTS, *(i.name for i in spec.inputs), *spec.outputs, *spec.attributes}
            for statement in spec.statements:
                assert not set(_names(statement)) - declared, op_type
                if isinstance(statement, LetStmt):
                    declared.add(statement.name)
