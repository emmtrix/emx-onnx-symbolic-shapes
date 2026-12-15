"""Dimension algebras: how dimension values are represented and combined.

An engine evaluates OTSL with one *dimension algebra*.  The algebra decides

* which values are concrete dimensions (``is_known``) and which are
  dimension names (``is_name``),
* how a ``dim_value`` or ``dim_param`` read from a model and a fresh ``?``
  name become values (``known``, ``name``) and how a value is written back
  (``to_onnx``),
* how dimensions are added, subtracted, multiplied and floor-divided, and
* how the comparison operators of OTSL evaluate and what counts as true in
  ``require``, ``if`` and ``and``/``or`` (``compare``, ``truth``).

Anonymous unknown dimensions are ``None`` in every algebra.

:class:`NumericalDimAlgebra` is the algebra of the reference implementation
(RFC sections 5 and 8): concrete dimensions are Python or numpy integers,
names are ``str``, and arithmetic with a name or an unknown operand only
applies exact identities (``d + 0``, ``d * 1``, ``d * 0``, ``N - N``,
``floordiv(d, 1)``); everything else yields ``None``.

The algebra in effect is held in a context variable, so module-level helpers
and built-ins use the algebra of the engine that is running
(:func:`use_algebra`, :func:`current_algebra`).
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import numpy as np

__all__ = [
    "DimAlgebra",
    "NumericalDimAlgebra",
    "NUMERICAL_ALGEBRA",
    "current_algebra",
    "use_algebra",
]


_COMPARISONS: dict[str, Callable[[Any, Any], Any]] = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    ">": operator.gt,
    "<=": operator.le,
    ">=": operator.ge,
}
_ORDERINGS = frozenset({"<", ">", "<=", ">="})


class DimAlgebra:
    """Representation of and arithmetic on dimension values.

    Subclasses define :meth:`is_known`, :meth:`is_name`, :meth:`known`,
    :meth:`name`, :meth:`to_onnx`, the arithmetic, :meth:`compare` and
    :meth:`truth`.
    """

    #: Short name of the algebra, e.g. for diagnostics.
    label = "abstract"

    # -- classification ----------------------------------------------------

    def is_known(self, value: Any) -> bool:
        """Return whether *value* is a concrete integer dimension."""
        raise NotImplementedError

    def is_name(self, value: Any) -> bool:
        """Return whether *value* is a dimension name (a ``dim_param``)."""
        raise NotImplementedError

    def is_symbolic_or_unknown(self, value: Any) -> bool:
        """Return whether *value* is a dimension name or ``None``."""
        return value is None or self.is_name(value)

    # -- conversion --------------------------------------------------------

    def known(self, value: int) -> Any:
        """Return the dimension for the ``dim_value`` *value*."""
        raise NotImplementedError

    def name(self, text: str) -> Any:
        """Return the dimension for the ``dim_param`` (or fresh name) *text*."""
        raise NotImplementedError

    def names_in(self, text: str) -> frozenset[str]:
        """Return the dimension names the ``dim_param`` *text* uses.

        Fresh ``?`` names avoid them.  By default the whole text is one name.
        """
        return frozenset((text,))

    def to_onnx(self, value: Any) -> int | str | None:
        """Return the ``dim_value`` (``int``) or ``dim_param`` (``str``) of *value*.

        ``None`` means the dimension is written without value or name.
        """
        raise NotImplementedError

    # -- arithmetic --------------------------------------------------------

    def add(self, a: Any, b: Any) -> Any:
        raise NotImplementedError

    def sub(self, a: Any, b: Any) -> Any:
        raise NotImplementedError

    def mul(self, a: Any, b: Any) -> Any:
        raise NotImplementedError

    def floordiv(self, a: Any, b: Any) -> Any:
        raise NotImplementedError

    # -- comparison --------------------------------------------------------

    def compare(self, op: str, a: Any, b: Any) -> Any:
        """Evaluate the OTSL comparison *op* (``==``, ``<``, ...) on *a*, *b*.

        The operands are any OTSL values, not only dimensions (e.g. strings
        from ``attribute``).
        """
        raise NotImplementedError

    def truth(self, value: Any) -> bool:
        """Return whether *value* counts as true in ``require``, ``if``,
        ``and`` and ``or``.

        An algebra whose comparisons can be undecidable raises an exception
        here; model-level inference treats it as a node-local failure.
        """
        raise NotImplementedError


class NumericalDimAlgebra(DimAlgebra):
    """Integers, ``str`` names and ``None``; only exact identities on names."""

    label = "numerical"

    def is_known(self, value: Any) -> bool:
        return isinstance(value, (int, np.integer)) and not isinstance(value, bool)

    def is_name(self, value: Any) -> bool:
        return isinstance(value, str)

    def known(self, value: int) -> Any:
        return value

    def name(self, text: str) -> Any:
        return text

    def to_onnx(self, value: Any) -> int | str | None:
        if self.is_known(value):
            return int(value)
        if self.is_name(value):
            return value
        return None

    def _is_const(self, value: Any, const: int) -> bool:
        return self.is_known(value) and value == const

    def add(self, a: Any, b: Any) -> Any:
        if not (self.is_symbolic_or_unknown(a) or self.is_symbolic_or_unknown(b)):
            return a + b
        if self._is_const(a, 0):
            return b
        if self._is_const(b, 0):
            return a
        return None

    def sub(self, a: Any, b: Any) -> Any:
        if not (self.is_symbolic_or_unknown(a) or self.is_symbolic_or_unknown(b)):
            return a - b
        if self._is_const(b, 0):
            return a
        if self.is_name(a) and a == b:
            return 0
        return None

    def mul(self, a: Any, b: Any) -> Any:
        if not (self.is_symbolic_or_unknown(a) or self.is_symbolic_or_unknown(b)):
            return a * b
        if self._is_const(a, 0) or self._is_const(b, 0):
            return 0
        if self._is_const(a, 1):
            return b
        if self._is_const(b, 1):
            return a
        return None

    def floordiv(self, a: Any, b: Any) -> Any:
        if not (self.is_symbolic_or_unknown(a) or self.is_symbolic_or_unknown(b)):
            return a // b
        if self._is_const(b, 1):
            return a
        return None

    def compare(self, op: str, a: Any, b: Any) -> Any:
        if op in _ORDERINGS and (self.is_name(a) or self.is_name(b)):
            # A name is an unknown size: it is only ordered against itself.
            # Python would order two names lexicographically ("P" >= "P + S").
            if a == b:
                return op in ("<=", ">=")
            raise TypeError(f"cannot order {a!r} and {b!r}")
        return _COMPARISONS[op](a, b)

    def truth(self, value: Any) -> bool:
        return bool(value)


NUMERICAL_ALGEBRA = NumericalDimAlgebra()

_CURRENT: ContextVar[DimAlgebra] = ContextVar(
    "otsl_dim_algebra", default=NUMERICAL_ALGEBRA
)


def current_algebra() -> DimAlgebra:
    """Return the dimension algebra in effect (numerical by default)."""
    return _CURRENT.get()


@contextmanager
def use_algebra(algebra: DimAlgebra) -> Iterator[DimAlgebra]:
    """Evaluate with *algebra* inside the ``with`` block."""
    token = _CURRENT.set(algebra)
    try:
        yield algebra
    finally:
        _CURRENT.reset(token)
