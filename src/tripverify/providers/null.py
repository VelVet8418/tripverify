"""The null provider: answers every query with :data:`NoData`.

Used for pure-kernel mode (no external data, no network at all). Every
constraint that depends on external facts therefore resolves to
``UNDECIDABLE`` rather than guessing — which is exactly the honest baseline the
five-state semantics is built around.
"""

from __future__ import annotations

from tripverify.providers.base import NoData, NoDataType, Provider

__all__ = ["NullProvider"]


class NullProvider(Provider):
    """A provider that never has data. Never raises, never guesses."""

    version: str = "null@v1"

    def lookup(self, entity: str, field: str) -> NoDataType:
        return NoData
