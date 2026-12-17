"""Conditions of rule blocks: which block of a spec applies to a node.

A spec file may hold several rule blocks, each with a condition between
``rules`` and ``{``::

    rules opset < 10 { ... }
    rules opset >= 10 { ... }

A condition compares a condition variable with an integer literal and combines
such comparisons with ``and`` / ``or``; a range is a chained comparison
(``7 <= opset < 10``), which the parser splits into ``7 <= opset and opset <
10``.  The only condition variable is
``opset``, the opset version the model imports for the node's domain.  A block
without a condition applies to every node; no two blocks of one spec may apply
to the same node, so the choice is unambiguous.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from .ast import BinOp, Expr, Identifier, NumberLit, ShapeSpec

__all__ = [
    "CONDITION_VARIABLES",
    "validate_condition",
    "eval_condition",
    "check_disjoint",
    "select_spec",
]

#: Names a condition may test.
CONDITION_VARIABLES = frozenset({"opset"})

_COMPARISONS = {
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
}

# The opset of a node whose model does not import its domain: the block for
# the latest opset applies.
_LATEST = math.inf


def validate_condition(expr: Expr) -> None:
    """Raise ``ValueError`` unless *expr* is a valid rule block condition."""
    if isinstance(expr, BinOp) and expr.op in ("and", "or"):
        validate_condition(expr.left)
        validate_condition(expr.right)
        return
    if isinstance(expr, BinOp) and expr.op in _COMPARISONS:
        operands = (expr.left, expr.right)
        names = [o for o in operands if isinstance(o, Identifier)]
        numbers = [o for o in operands if isinstance(o, NumberLit)]
        if len(names) == 1 and len(numbers) == 1:
            if names[0].name not in CONDITION_VARIABLES:
                raise ValueError(
                    f"Unknown condition variable {names[0].name!r}; "
                    f"expected one of {sorted(CONDITION_VARIABLES)}"
                )
            return
    raise ValueError(
        "A rule block condition compares a condition variable with an integer "
        "(opset >= 13, 7 <= opset < 10), combined with 'and' / 'or'"
    )


def eval_condition(expr: Expr | None, env: Mapping[str, float]) -> bool:
    """Evaluate a validated condition; ``None`` (no condition) is true."""
    if expr is None:
        return True
    assert isinstance(expr, BinOp)
    if expr.op == "and":
        return eval_condition(expr.left, env) and eval_condition(expr.right, env)
    if expr.op == "or":
        return eval_condition(expr.left, env) or eval_condition(expr.right, env)

    def value(operand: Expr) -> float:
        if isinstance(operand, NumberLit):
            return operand.value
        assert isinstance(operand, Identifier)
        return env[operand.name]

    return _COMPARISONS[expr.op](value(expr.left), value(expr.right))


def _literals(expr: Expr | None) -> list[int]:
    if isinstance(expr, NumberLit):
        return [expr.value]
    if isinstance(expr, BinOp):
        return _literals(expr.left) + _literals(expr.right)
    return []


def check_disjoint(blocks: list[ShapeSpec]) -> tuple[int, str] | None:
    """Find a block that applies to the same node as an earlier block.

    Returns the index of that block and a message, or ``None`` when the blocks
    are disjoint.  A comparison with an integer n only changes its value at
    n, so between the integers the conditions compare with every condition
    keeps its value: testing 1 and each n - 1, n and n + 1 covers all opsets
    (above the largest n also the latest opset).
    """
    if len(blocks) < 2:
        return None
    bounds = {n for b in blocks for n in _literals(b.condition)}
    candidates = sorted({1} | {m for n in bounds for m in (n - 1, n, n + 1) if m >= 1})
    for opset in candidates:
        env = {"opset": opset}
        matching = [i for i, b in enumerate(blocks) if eval_condition(b.condition, env)]
        if len(matching) > 1:
            return (
                matching[1],
                f"Rule blocks {matching[0] + 1} and {matching[1] + 1} both apply to opset {opset}",
            )
    return None


def select_spec(
    blocks: ShapeSpec | list[ShapeSpec] | None, opset: int | None
) -> ShapeSpec | None:
    """Return the block of *blocks* that applies to a node of *opset*.

    *opset* is the version the model imports for the node's domain, ``None``
    when it imports none (then the block for the latest opset applies).  A
    single :class:`ShapeSpec` stands for itself.  Returns ``None`` when no
    block applies.
    """
    if blocks is None:
        return None
    if isinstance(blocks, ShapeSpec):
        blocks = [blocks]
    env = {"opset": _LATEST if opset is None else opset}
    for block in blocks:
        if eval_condition(block.condition, env):
            return block
    return None
