"""Utilities for loading ``.otsl`` spec files shipped with the package.

Specs of the default ONNX domain live in ``otsl/specs/<op>.otsl``; specs of
another operator domain live in a subdirectory named after the domain, e.g.
``otsl/specs/ai.onnx.ml/treeensemble.otsl``.  File names are the lowercase
``op_type``.
"""

from __future__ import annotations

from pathlib import Path

from .ast import ShapeSpec
from .parser import parse

__all__ = ["load_spec", "load_all_specs", "spec_domains", "normalize_domain"]

_SPECS_DIR = Path(__file__).resolve().parent / "specs"

#: Spellings of the default ONNX operator domain.
_DEFAULT_DOMAINS = frozenset({"", "ai.onnx"})


def normalize_domain(domain: str) -> str:
    """Return the canonical spelling of an operator domain.

    ``""`` and ``"ai.onnx"`` both name the default ONNX domain; both map to ``""``.
    """
    return "" if domain in _DEFAULT_DOMAINS else domain


def _domain_dir(domain: str) -> Path:
    domain = normalize_domain(domain)
    if not domain:
        return _SPECS_DIR
    # A domain names a directory below the specs directory; no separators,
    # drive letters (``C:``) or parent references.
    if domain in {".", ".."} or any(ch in domain for ch in ("/", "\\", ":")):
        raise ValueError(f"Invalid operator domain {domain!r}")
    return _SPECS_DIR / domain


def load_spec(name: str, domain: str = "") -> ShapeSpec:
    """Load a single operator spec by name (without extension).

    *domain* is the operator domain; the default is the ONNX domain.

    Example::

        spec = load_spec("matmul")
        spec = load_spec("treeensemble", domain="ai.onnx.ml")
    """
    path = _domain_dir(domain) / f"{name}.otsl"
    if not path.exists():
        raise FileNotFoundError(f"No spec file found for {name!r} at {path}")
    return parse(path.read_text(encoding="utf-8"))


def load_all_specs(domain: str = "") -> dict[str, ShapeSpec]:
    """Load every ``.otsl`` file of one operator domain.

    Returns a mapping from operator name (stem of the filename) to the
    parsed :class:`ShapeSpec`.  *domain* defaults to the ONNX domain; a
    domain without specs gives an empty mapping.
    """
    return {
        p.stem: parse(p.read_text(encoding="utf-8"))
        for p in sorted(_domain_dir(domain).glob("*.otsl"))
    }


def spec_domains() -> list[str]:
    """Return every operator domain with bundled specs, the default (``""``) first."""
    others = sorted(
        p.name for p in _SPECS_DIR.iterdir() if p.is_dir() and any(p.glob("*.otsl"))
    )
    return ["", *others]
