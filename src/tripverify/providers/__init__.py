"""Provider layer: external fact sources for constraint checkers.

``NoData`` is the sole legitimate source of ``UNDECIDABLE``; providers signal
absence by returning it, never by raising. See :mod:`tripverify.providers.base`
for the full contract.
"""

from tripverify.providers.base import NoData, NoDataType, Provider, ProviderValue
from tripverify.providers.null import NullProvider
from tripverify.providers.table import TableProvider

__all__ = [
    "NoData",
    "NoDataType",
    "NullProvider",
    "Provider",
    "ProviderValue",
    "TableProvider",
]
