"""Provider abstraction and the ``NoData`` sentinel.

Providers supply *external facts* (opening hours, routing minutes, ticket
prices, ...) to constraint checkers. Checkers pull from providers; providers
never push.

Contract — ``NoData`` is the sole legitimate source of ``UNDECIDABLE``
=====================================================================

A provider that cannot answer a query **must return the module-level
``NoData`` sentinel**. It must **not** raise an exception to express "I have no
data", and it must not return ``None``, ``0``, ``""`` or any other in-band
placeholder.

The reason is semantic, not stylistic. The verdict kernel distinguishes five
states, and two of them are easy to conflate:

* ``UNDECIDABLE`` — the question is well-posed, the checker ran correctly, but
  the facts needed to answer it are unavailable. This is a *property of the
  data*. It is reported honestly and must never be silently folded into
  ``SATISFIED`` or ``VIOLATED``.
* ``ERROR``       — something went wrong: a bug, a malformed input, a network
  fault, a crashed dependency. This is a *property of the run*. The constraint
  framework isolates every exception escaping a checker — including exceptions
  escaping a provider call made by that checker — and classifies it as
  ``ERROR``.

Therefore a provider that raises on missing data causes a genuine
``UNDECIDABLE`` case to be misreported as ``ERROR``, inflating the error rate
(which gates run validity at 1%) and removing the case from every pass-rate
denominator. Conversely, a provider that swallows a real fault and returns
``NoData`` hides a bug behind a legitimate-looking ``UNDECIDABLE``.

Rule of thumb for implementors:

* no data for this entity/field, or the entity is unknown  -> ``return NoData``
* the data source itself is broken (I/O failure, corrupt   -> ``raise``
  extract, programming error)

Every successful answer is wrapped in :class:`ProviderValue`, which carries the
originating ``source`` and ``version`` so that evidence tuples can record
exactly which snapshot of which dataset produced a verdict.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, Final

__all__ = ["NoData", "NoDataType", "Provider", "ProviderValue"]


class NoDataType:
    """Type of the :data:`NoData` sentinel.

    A singleton: instantiating it always yields the same object, so that
    identity comparison (``result is NoData``) is the canonical and only
    reliable test. It is falsy, which makes ``if not result:`` work, but
    identity remains preferred because a legitimately falsy
    :class:`ProviderValue` (e.g. ``value=0``) stays truthy.
    """

    __slots__ = ()
    _instance: NoDataType | None = None

    def __new__(cls) -> NoDataType:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __bool__(self) -> bool:
        return False

    def __repr__(self) -> str:
        return "NoData"

    def __copy__(self) -> NoDataType:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> NoDataType:
        return self

    def __reduce__(self) -> str:
        # Survives pickling as the same singleton.
        return "NoData"


#: The sole legitimate source of ``UNDECIDABLE``. See module docstring.
NoData: Final[NoDataType] = NoDataType()


@dataclass(frozen=True, slots=True)
class ProviderValue:
    """A fact retrieved from a provider, tagged with its provenance.

    Always truthy, including when ``value`` is itself falsy (``0``, ``""``,
    ``False``) — "known to be zero" is not "unknown".
    """

    value: Any
    source: str
    version: str

    def __bool__(self) -> bool:
        return True


class Provider(abc.ABC):
    """Abstract base class for external fact sources.

    Subclasses must implement :meth:`lookup` and declare :attr:`version`
    (either as a concrete ``@property`` or as a plain class attribute).
    """

    @property
    @abc.abstractmethod
    def version(self) -> str:
        """Immutable identifier of the data snapshot, e.g. ``"osm@2026-12-01"``.

        Recorded in ``Evidence.provider_version`` so that a verdict can be
        traced back to the exact dataset that produced it.
        """

    @abc.abstractmethod
    def lookup(self, entity: str, field: str) -> ProviderValue | NoDataType:
        """Return the value of ``field`` for ``entity``.

        Return :data:`NoData` when the answer is unavailable. Do **not** raise
        to signal absence — raising is classified as ``ERROR`` upstream, not
        ``UNDECIDABLE``. See the module docstring for the full contract.
        """
