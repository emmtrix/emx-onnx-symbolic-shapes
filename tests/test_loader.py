"""Tests for the OTSL spec loader."""

from otsl.ast import ShapeSpec
from otsl.loader import load_all_specs, load_spec, normalize_domain, spec_domains
import pytest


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

    def test_invalid_domain(self) -> None:
        for domain in ("..", "a/b", "a\\b", "C:", "C:x"):
            with pytest.raises(ValueError):
                load_spec("relu", domain=domain)
