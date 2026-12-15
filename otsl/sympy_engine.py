"""OTSL shape inference engine with symbolic dimension expressions (sympy).

The engine evaluates the same OTSL specifications as
:mod:`otsl.numerical_engine`, but with the :class:`SympyDimAlgebra`:
arithmetic on named dimensions builds sympy expressions instead of giving up
(``N + 1``, ``2*N``, ``floor(N/2)``), and comparisons are decided where sympy
can prove them (``N + 1 > N``).  Expressions are written to ONNX as
``dim_param`` strings in sympy's printed form (RFC sections 5, 8 and 21).

Reading a ``dim_param`` never evaluates code: :func:`parse_dim_param` is a
small recursive-descent parser for the printed form.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import sympy
from onnx import ModelProto

from .dim_algebra import DimAlgebra, NumericalDimAlgebra
from .numerical_engine import OtslNumericalShapeInferenceEngine

__all__ = [
    "infer_shapes",
    "parse_dim_param",
    "OtslSympyShapeInferenceEngine",
    "SympyDimAlgebra",
    "SYMPY_ALGEBRA",
    "UndecidableComparison",
]


def dim_symbol(name: str) -> sympy.Symbol:
    """Return the symbol of the dimension name *name* (a non-negative integer)."""
    return sympy.Symbol(name, integer=True, nonnegative=True)


# ---------------------------------------------------------------------------
# dim_param parser
# ---------------------------------------------------------------------------

_TOKEN = re.compile(
    r"\s*(?:(?P<num>\d+)|(?P<ident>[A-Za-z_][A-Za-z0-9_]*)|(?P<op>\*\*|[-+*/(),]))"
)

# Functions that appear in sympy's printed form of dimension expressions.
_FUNCTIONS: dict[str, Any] = {
    "floor": sympy.floor,
    "ceiling": sympy.ceiling,
    "Max": sympy.Max,
    "Min": sympy.Min,
    "Mod": sympy.Mod,
}

# Exponents above this bound are not parsed, so a hostile ``dim_param`` such
# as ``N**99999999`` cannot make sympy expand a huge term.
_MAX_EXPONENT = 64

# Longer ``dim_param`` strings are opaque names.  This also bounds the nesting
# depth, and so the recursion of the parser.
_MAX_TEXT_LENGTH = 256


class _ParseError(ValueError):
    pass


def _tokenize(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(text):
        if text[pos:].isspace():
            break
        match = _TOKEN.match(text, pos)
        if match is None:
            raise _ParseError(f"unexpected character at {pos}")
        kind = match.lastgroup
        assert kind is not None
        tokens.append((kind, match.group(kind)))
        pos = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser for sympy's printed form of an expression.

    Grammar::

        expr    -> term (('+' | '-') term)*
        term    -> unary (('*' | '/') unary)*
        unary   -> '-' unary | power
        power   -> primary ('**' unary)?
        primary -> NUMBER | NAME | FUNC '(' expr (',' expr)* ')' | '(' expr ')'
    """

    def __init__(self, text: str) -> None:
        self.tokens = _tokenize(text)
        self.pos = 0

    def _peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _accept(self, op: str) -> bool:
        token = self._peek()
        if token == ("op", op):
            self.pos += 1
            return True
        return False

    def _expect(self, op: str) -> None:
        if not self._accept(op):
            raise _ParseError(f"expected {op!r}")

    def parse(self) -> sympy.Expr:
        expr = self._expr()
        if self._peek() is not None:
            raise _ParseError("trailing input")
        return expr

    def _expr(self) -> sympy.Expr:
        result = self._term()
        while True:
            if self._accept("+"):
                result = result + self._term()
            elif self._accept("-"):
                result = result - self._term()
            else:
                return result

    def _term(self) -> sympy.Expr:
        result = self._unary()
        while True:
            if self._accept("*"):
                result = result * self._unary()
            elif self._accept("/"):
                divisor = self._unary()
                if divisor == 0:
                    raise _ParseError("division by zero")
                result = result / divisor
            else:
                return result

    def _unary(self) -> sympy.Expr:
        if self._accept("-"):
            return -self._unary()
        return self._power()

    def _power(self) -> sympy.Expr:
        base = self._primary()
        if self._accept("**"):
            exponent = self._unary()
            # Printed forms raise only names to a power; a constant base would
            # let nested powers build huge integers.
            if not (
                base.free_symbols
                and exponent.is_Integer
                and 0 <= exponent <= _MAX_EXPONENT
            ):
                raise _ParseError("unsupported power")
            return base**exponent
        return base

    def _primary(self) -> sympy.Expr:
        token = self._peek()
        if token is None:
            raise _ParseError("unexpected end")
        kind, text = token
        self.pos += 1
        if kind == "num":
            return sympy.Integer(int(text))
        if kind == "ident":
            if self._peek() == ("op", "("):
                function = _FUNCTIONS.get(text)
                if function is None:
                    raise _ParseError(f"unknown function {text!r}")
                self.pos += 1
                args = [self._expr()]
                while self._accept(","):
                    args.append(self._expr())
                self._expect(")")
                return function(*args)
            return dim_symbol(text)
        if (kind, text) == ("op", "("):
            expr = self._expr()
            self._expect(")")
            return expr
        raise _ParseError(f"unexpected {text!r}")


def parse_dim_param(text: str) -> sympy.Expr:
    """Return the dimension expression of the ``dim_param`` *text*.

    *text* is read as an expression only if it is exactly sympy's printed
    form of an integer-valued expression over names (``N + 1``, ``2*N``,
    ``floor(N/2)``), i.e. the form this engine writes.  Any other text
    (``batch``, ``N+1``, ``batch-size``, ``3``) is one opaque name, so a
    ``dim_param`` that is passed through unchanged keeps its spelling.
    Texts longer than 256 characters are always opaque names.
    """
    if len(text) > _MAX_TEXT_LENGTH:
        return dim_symbol(text)
    try:
        expr = _Parser(text).parse()
        if expr.free_symbols and expr.is_integer and str(expr) == text:
            return expr
    except (_ParseError, ArithmeticError, RecursionError, TypeError, ValueError):
        pass
    return dim_symbol(text)


# ---------------------------------------------------------------------------
# Dimension algebra
# ---------------------------------------------------------------------------


class UndecidableComparison(TypeError):
    """An ordering comparison of dimension expressions is not decidable.

    A ``TypeError``, like comparing a name with ``<`` in the numerical
    algebra, so the statement fails node-locally (RFC sections 12, 17).
    """


_RELATIONS: dict[str, Any] = {
    "<": sympy.Lt,
    ">": sympy.Gt,
    "<=": sympy.Le,
    ">=": sympy.Ge,
}


class SympyDimAlgebra(DimAlgebra):
    """Dimensions as sympy expressions over non-negative integer names.

    * Concrete dimensions are integers (``sympy.Integer`` for ``dim_value``,
      Python ``int`` from literals and attributes).
    * Named dimensions are integer-valued sympy expressions with at least one
      symbol; a ``dim_param`` is parsed with :func:`parse_dim_param`.
    * ``None`` is the anonymous unknown dimension.  Arithmetic with ``None``
      follows the numerical algebra (exact identities only).
    * ``==`` / ``!=`` compare structurally, after sympy's canonicalisation;
      two dimensions are also equal when their difference is provably zero.
      An undecided equality is false, as in the numerical algebra.
    * ``<``, ``>``, ``<=``, ``>=`` on dimensions are decided by sympy under
      the assumption that every name is a non-negative integer; an undecided
      ordering raises :class:`UndecidableComparison`, which fails the
      statement (like comparing a name with ``<`` in the numerical algebra).
    """

    label = "sympy"

    _numerical = NumericalDimAlgebra()

    def is_known(self, value: Any) -> bool:
        if isinstance(value, sympy.Basic):
            return bool(value.is_Integer)
        return isinstance(value, (int, np.integer)) and not isinstance(value, bool)

    def is_name(self, value: Any) -> bool:
        # A constant that is not an integer (``Float``, ``Rational``) is
        # neither a known dimension nor a name.
        return isinstance(value, sympy.Expr) and bool(value.free_symbols)

    def _is_dim(self, value: Any) -> bool:
        return self.is_known(value) or self.is_name(value)

    def known(self, value: int) -> Any:
        return sympy.Integer(value)

    def name(self, text: str) -> Any:
        return parse_dim_param(text)

    def names_in(self, text: str) -> frozenset[str]:
        symbols = parse_dim_param(text).free_symbols
        return frozenset((text, *(symbol.name for symbol in symbols)))

    def to_onnx(self, value: Any) -> int | str | None:
        if self.is_known(value):
            return int(value)
        if self.is_name(value):
            return str(value)
        return None

    # -- arithmetic --------------------------------------------------------

    def add(self, a: Any, b: Any) -> Any:
        if a is None or b is None:
            return self._numerical.add(a, b)
        return a + b

    def sub(self, a: Any, b: Any) -> Any:
        if a is None or b is None:
            return self._numerical.sub(a, b)
        return a - b

    def mul(self, a: Any, b: Any) -> Any:
        if a is None or b is None:
            return self._numerical.mul(a, b)
        return a * b

    def floordiv(self, a: Any, b: Any) -> Any:
        if a is None or b is None:
            return self._numerical.floordiv(a, b)
        if self.is_known(a) and self.is_known(b):
            return a // b
        if self.is_known(b) and b == 0:
            raise ZeroDivisionError("floordiv by zero")
        return sympy.floor(sympy.Integer(a) / b if self.is_known(a) else a / b)

    # -- comparison --------------------------------------------------------

    def _equal(self, a: Any, b: Any) -> bool:
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            return len(a) == len(b) and all(self._equal(x, y) for x, y in zip(a, b))
        if self._is_dim(a) and self._is_dim(b) and (self.is_name(a) or self.is_name(b)):
            return a == b or sympy.expand(a - b) == 0
        return bool(a == b)

    def compare(self, op: str, a: Any, b: Any) -> Any:
        if op == "==":
            return self._equal(a, b)
        if op == "!=":
            return not self._equal(a, b)
        if self._is_dim(a) and self._is_dim(b) and (self.is_name(a) or self.is_name(b)):
            decided = _RELATIONS[op](a, b)
            if decided is sympy.true:
                return True
            if decided is sympy.false:
                return False
            raise UndecidableComparison(f"cannot decide {a} {op} {b}")
        return self._numerical.compare(op, a, b)

    def truth(self, value: Any) -> bool:
        return bool(value)


SYMPY_ALGEBRA = SympyDimAlgebra()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class OtslSympyShapeInferenceEngine(OtslNumericalShapeInferenceEngine):
    """Shape inference engine that keeps symbolic dimension expressions.

    Identical in interface to
    :class:`~otsl.numerical_engine.OtslNumericalShapeInferenceEngine`; it
    only evaluates with :data:`SYMPY_ALGEBRA`.

    Usage::

        engine = OtslSympyShapeInferenceEngine()
        inferred_model = engine.infer_shapes(model)
    """

    dim_algebra: DimAlgebra = SYMPY_ALGEBRA


_DEFAULT_ENGINE: OtslSympyShapeInferenceEngine | None = None


def infer_shapes(model: ModelProto) -> ModelProto:
    """Infer shapes for *model* with symbolic dimension expressions.

    Drop-in replacement for ``onnx.shape_inference.infer_shapes``.
    """
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = OtslSympyShapeInferenceEngine()
    return _DEFAULT_ENGINE.infer_shapes(model)
