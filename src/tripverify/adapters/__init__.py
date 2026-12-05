"""Format adapters: foreign plan formats -> canonical :class:`Plan`.

Every adapter exposes the same entry point::

    to_canonical(raw: dict) -> tuple[Plan, list[str]]

The second element is the **lost-field list**: the dotted paths of source keys
that the canonical model has no slot for. A lossy conversion must never be
silent, so the list is empty *only* when the conversion was lossless. Paths are
index free, de-duplicated and sorted (``"accommodation.room_type"``, not
``"plan[2].accommodation.room_type"``).
"""

from __future__ import annotations

from types import ModuleType

from . import chinatravel, travelplanner

__all__ = ["chinatravel", "travelplanner", "ADAPTERS", "get_adapter"]

#: Registry of adapter modules by format name.
ADAPTERS: dict[str, ModuleType] = {
    "chinatravel": chinatravel,
    "travelplanner": travelplanner,
}


def get_adapter(name: str) -> ModuleType:
    """Return the adapter module for ``name``; raise ``KeyError`` if unknown."""
    try:
        return ADAPTERS[name]
    except KeyError:
        known = ", ".join(sorted(ADAPTERS))
        raise KeyError(f"unknown plan format {name!r}; known formats: {known}") from None
