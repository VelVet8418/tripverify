"""Canonical plan data model.

The canonical internal representation is aligned with the ChinaTravel plan
format. Three distinctions are load-bearing throughout the library
(Review Focus #4):

* **absent field** -- the producer never spoke about it; defaults to ``None``
  and downstream constraints treat it as "not provided" (``UNDECIDABLE``).
* **explicit ``null``** -- the producer spoke and said "unknown"; semantically
  identical to absent, and deliberately parses to the same ``None``.
* **empty string** -- malformed input. ``poi_name=""`` is rejected at the model
  boundary with a ``ValidationError`` and never reaches a constraint checker.

An empty itinerary (``activities=[]``) is a *valid* plan: rejecting it here
would hide the omission attack surface that the constraint layer must judge.
"""

from __future__ import annotations

from datetime import time
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator

__all__ = ["Money", "Activity", "Plan"]

TransportMode = str  # "walk" | "metro" | "taxi" | "drive" | None


class _Base(BaseModel):
    """Shared strictness policy for every canonical model."""

    model_config = ConfigDict(
        extra="forbid",  # unmapped keys are a conversion bug, not a silent pass
        frozen=False,
        validate_assignment=True,
        str_strip_whitespace=False,  # stripping is explicit where it matters
    )


class Money(_Base):
    """A monetary amount. ``amount is None`` means "not provided"."""

    amount: Decimal | None = None
    currency: str = "CNY"

    @field_validator("currency")
    @classmethod
    def _currency_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("currency must not be empty or whitespace-only")
        return v


class Activity(_Base):
    """One scheduled visit within a plan."""

    poi_name: str = Field(min_length=1)
    day: int = Field(ge=1)  # 1-indexed
    start: time | None = None
    end: time | None = None
    cost: Money | None = None
    transport_mode: TransportMode | None = None
    transport_minutes: int | None = Field(default=None, ge=0)

    @field_validator("poi_name")
    @classmethod
    def _poi_name_not_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            # Empty / whitespace-only is malformed input, NOT "unknown".
            raise ValueError("poi_name must not be empty or whitespace-only")
        return stripped

    @field_validator("transport_mode")
    @classmethod
    def _transport_mode_not_blank(cls, v: str | None) -> str | None:
        if v is None:
            return None
        stripped = v.strip()
        if not stripped:
            raise ValueError("transport_mode must be null, not an empty string")
        return stripped


class Plan(_Base):
    """A complete itinerary. ``activities`` may legitimately be empty."""

    activities: list[Activity] = Field(default_factory=list)
    days: int = Field(ge=1)
    budget: Money | None = None

    # -- JSON round trip ----------------------------------------------------

    @classmethod
    def from_json(cls, s: str) -> "Plan":
        """Parse a canonical plan from a JSON string.

        Raises ``pydantic.ValidationError`` (a subclass of ``ValueError``) for
        both malformed JSON and schema violations.
        """
        return cls.model_validate_json(s)

    def to_json(self) -> str:
        """Serialise to canonical JSON.

        Every field is emitted, including the ones holding ``None``, so that a
        round trip is field-for-field lossless. ``Decimal`` is emitted as a
        JSON string to preserve exact precision (no float detour).
        """
        return self.model_dump_json()
