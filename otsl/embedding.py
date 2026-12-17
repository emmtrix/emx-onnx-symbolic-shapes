"""OTSL specs embedded in an ONNX model, for the model's custom operators.

A model carries the spec of a custom operator in ``ModelProto.metadata_props``
under the key ``otsl/<domain>/<op_type>``, the value being the OTSL source (one
or more rule blocks).  The layout follows the spec files
(``otsl/specs/<domain>/<op_type>.otsl``).  Specs can be embedded for operators
of any domain except the standard ONNX domains, whose operators the bundled
specs define; for that (domain, op_type) the embedded spec takes the place of a
bundled one.

OTSL is not Turing-complete and evaluating it runs no host code, so a spec read
from a model cannot execute code; its use of time and memory is not bounded.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

from .ast import ShapeSpec
from .lexer import LexError
from .loader import normalize_domain
from .parser import ParseError, parse_rules

if TYPE_CHECKING:
    from onnx import ModelProto

__all__ = [
    "METADATA_PREFIX",
    "STANDARD_DOMAINS",
    "embed_spec",
    "embedded_specs",
    "remove_spec",
]

#: Prefix of the ``metadata_props`` keys that hold embedded specs.
METADATA_PREFIX = "otsl/"

#: The standard ONNX domains (normalized): their operators cannot be embedded.
STANDARD_DOMAINS = frozenset(
    {"", "ai.onnx.ml", "ai.onnx.preview.training", "ai.onnx.training"}
)


def _key(domain: str, op_type: str) -> str:
    domain = normalize_domain(domain)
    if domain in STANDARD_DOMAINS:
        raise ValueError(
            f"Specs of the standard ONNX domain {domain or 'ai.onnx'!r} cannot be "
            "embedded; the bundled specs define its operators"
        )
    if "/" in domain or not op_type or "/" in op_type:
        raise ValueError(f"Invalid domain or op_type: {domain!r}, {op_type!r}")
    return f"{METADATA_PREFIX}{domain}/{op_type}"


def _parse_key(key: str) -> tuple[str, str]:
    """``otsl/<domain>/<op_type>`` -> (normalized domain, op_type)."""
    parts = key[len(METADATA_PREFIX):].split("/")
    if len(parts) != 2 or not parts[1]:
        raise ValueError(f"Invalid embedded spec key {key!r}; expected otsl/<domain>/<op_type>")
    domain, op_type = parts
    _key(domain, op_type)  # validates
    return normalize_domain(domain), op_type


def embed_spec(model: ModelProto, domain: str, op_type: str, source: str) -> None:
    """Store the OTSL *source* of operator (*domain*, *op_type*) in *model*.

    The source is parsed first, so a spec with errors is not stored
    (``ParseError`` / ``LexError``, ``ValueError`` when it nests too deeply).
    An earlier spec of the operator is replaced.
    """
    key = _key(domain, op_type)
    try:
        parse_rules(source)
    except RecursionError:
        raise ValueError("the spec nests too deeply") from None
    remove_spec(model, domain, op_type)
    entry = model.metadata_props.add()
    entry.key = key
    entry.value = source


def remove_spec(model: ModelProto, domain: str, op_type: str) -> None:
    """Remove the embedded spec of (*domain*, *op_type*) from *model*, if any.

    Like the spec lookup, the op_type is matched case-insensitively.
    """
    _key(domain, op_type)  # validates
    target = (normalize_domain(domain), op_type.lower())

    def matches(key: str) -> bool:
        if not key.startswith(METADATA_PREFIX):
            return False
        try:
            entry_domain, entry_op = _parse_key(key)
        except ValueError:
            return False
        return (entry_domain, entry_op.lower()) == target

    keep = [(p.key, p.value) for p in model.metadata_props if not matches(p.key)]
    del model.metadata_props[:]
    for k, v in keep:
        entry = model.metadata_props.add()
        entry.key = k
        entry.value = v


def embedded_specs(
    model: ModelProto, strict: bool = True
) -> dict[str, dict[str, list[ShapeSpec]]]:
    """Return the specs embedded in *model*: domain -> lowercase op_type -> blocks.

    With *strict*, an invalid entry (a malformed key, an operator of a
    standard ONNX domain, a spec that does not parse or nests too deeply, two
    entries for one operator) raises ``ValueError``, ``ParseError`` or
    ``LexError``; otherwise it is skipped with a warning.
    """
    specs: dict[str, dict[str, list[ShapeSpec]]] = {}
    for prop in model.metadata_props:
        if not prop.key.startswith(METADATA_PREFIX):
            continue
        try:
            domain, op_type = _parse_key(prop.key)
            op = op_type.lower()
            if op in specs.get(domain, {}):
                raise ValueError(f"Two embedded specs for {domain}/{op_type}")
            try:
                blocks = parse_rules(prop.value)
            except RecursionError:
                raise ValueError("the spec nests too deeply") from None
            specs.setdefault(domain, {})[op] = blocks
        except (ValueError, ParseError, LexError) as exc:
            if strict:
                raise
            warnings.warn(
                f"Ignoring embedded spec {prop.key!r}: {exc}", stacklevel=2
            )
    return specs
