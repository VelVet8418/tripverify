"""TravelPlanner plan format -> canonical :class:`~tripverify.models.Plan`.

TravelPlanner emits one dict per day whose values are free-form English
sentences (``"Catfish Charlie's, Myrtle Beach; Cost: 14"``). Converting that
into the structured canonical model is inherently lossy: city annotations,
flight numbers, nightly-rate notes, room types and the plan-level budget
bookkeeping have no canonical slot. Every dropped key is reported in the
``lost`` list; paths are index free, de-duplicated and sorted.

Only the *structured* part of a value is parsed. No free-text semantic
matching is attempted (spec SS5.2) -- an unrecognised fragment is reported as
lost rather than guessed at.

Source format reference: ``tests/fixtures/tp_sample.json`` (real sample, see
``tests/fixtures/SOURCES.md``).
"""

from __future__ import annotations

import re
from datetime import time
from decimal import Decimal, InvalidOperation
from typing import Any, TypeGuard

from ..models import Activity, Money, Plan

__all__ = ["to_canonical"]

#: Top-level keys of an evaluation record that map onto the canonical model.
_RECORD_CONSUMED = frozenset({"plan", "budget"})

#: Per-day keys that map onto the canonical model.
_DAY_CONSUMED = frozenset(
    {
        "day",
        "days",
        "attraction",
        "breakfast",
        "lunch",
        "dinner",
        "accommodation",
        "transportation",
    }
)

#: Deterministic within-day ordering (TravelPlanner supplies no clock times).
_POI_FIELDS = ("breakfast", "attraction", "lunch", "dinner", "accommodation")

#: Accommodation keys consumed when the value is given as a nested object.
_ACCOMMODATION_CONSUMED = frozenset({"name", "cost", "price"})

#: Placeholder values meaning "nothing happened here" -- not a loss.
_EMPTY_VALUES = frozenset({"", "-", "--", "n/a", "na", "none", "null"})

_COST_RE = re.compile(r"^\s*cost\s*:\s*(?P<num>[-+]?[\d,]*\.?\d+)(?P<rest>.*)$", re.I)
_LABELLED_RE = re.compile(r"^\s*(?P<label>[A-Za-z][A-Za-z ./-]*?)\s*:\s*(?P<value>.*)$")
_TIME_RE = re.compile(r"(?P<h>\d{1,2}):(?P<m>\d{2})")

_MODE_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("self-driving", "drive"),
    ("self driving", "drive"),
    ("rental car", "drive"),
    ("rental van", "drive"),
    ("driving", "drive"),
    ("drive", "drive"),
    ("flight", "flight"),
    ("airplane", "flight"),
    ("taxi", "taxi"),
    ("subway", "metro"),
    ("metro", "metro"),
    ("train", "train"),
    ("bus", "bus"),
    ("walk", "walk"),
)


def _is_nonempty_str(value: Any) -> TypeGuard[str]:
    """Narrowing counterpart of :func:`_is_empty`.

    Carries the same rule, but as a ``TypeGuard`` so that call sites which
    skip empty values are statically known to hold a ``str`` afterwards.
    """
    return isinstance(value, str) and value.strip().lower() not in _EMPTY_VALUES


def _is_empty(value: Any) -> bool:
    return not _is_nonempty_str(value)


def _to_decimal(raw: Any) -> Decimal | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return Decimal(str(raw))
    if isinstance(raw, str):
        try:
            return Decimal(raw.replace(",", "").strip())
        except (InvalidOperation, ValueError):
            return None
    return None


def _slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.strip().lower()).strip("_")


def _parse_time(text: str) -> time | None:
    m = _TIME_RE.search(text)
    if not m:
        return None
    hh, mm = int(m.group("h")), int(m.group("m"))
    if "pm" in text.lower() and hh < 12:
        hh += 12
    elif "am" in text.lower() and hh == 12:
        hh = 0
    if not (0 <= hh < 24 and 0 <= mm < 60):
        return None
    return time(hh, mm)


def _split_entities(value: str) -> list[tuple[str, Money | None, str | None]]:
    """Split ``"A, City; Cost: 14;B, City"`` into ``(name, cost, note)`` tuples.

    A ``Cost:`` segment attaches to the entity that precedes it. ``note`` holds
    trailing text that the ``Money`` model cannot carry (e.g. ``"for 3
    nights"``) so the caller can report it as lost.
    """
    entities: list[tuple[str, Money | None, str | None]] = []
    for segment in value.split(";"):
        chunk = segment.strip()
        if not chunk or chunk.lower() in _EMPTY_VALUES:
            continue
        cost_match = _COST_RE.match(chunk)
        if cost_match and entities:
            amount = _to_decimal(cost_match.group("num"))
            note = cost_match.group("rest").strip() or None
            name, _, prev_note = entities[-1]
            money = Money(amount=amount) if amount is not None else None
            entities[-1] = (name, money, note or prev_note)
        else:
            entities.append((chunk, None, None))
    return entities


def _parse_transportation(
    value: str, lost: set[str]
) -> tuple[str | None, int | None]:
    """Extract ``(mode, minutes)``; report every fragment that does not fit."""
    lowered = value.lower()
    mode: str | None = None
    for keyword, canonical in _MODE_KEYWORDS:
        if keyword in lowered:
            mode = canonical
            break
    if mode is None:
        lost.add("transportation.mode")

    departure: time | None = None
    arrival: time | None = None
    for segment in re.split(r"[;,]", value):
        chunk = segment.strip()
        if not chunk:
            continue
        labelled = _LABELLED_RE.match(chunk)
        if labelled:
            label = _slug(labelled.group("label"))
            if label in ("departure_time", "departure"):
                departure = _parse_time(labelled.group("value"))
                continue
            if label in ("arrival_time", "arrival"):
                arrival = _parse_time(labelled.group("value"))
                continue
            lost.add(f"transportation.{label}")
            continue
        if mode is not None and any(k in chunk.lower() for k, _ in _MODE_KEYWORDS):
            continue  # this fragment is the mode phrase itself
        lost.add("transportation.detail")

    minutes: int | None = None
    if departure is not None and arrival is not None:
        start = departure.hour * 60 + departure.minute
        end = arrival.hour * 60 + arrival.minute
        if end < start:
            end += 24 * 60
        minutes = end - start
    elif departure is not None or arrival is not None:
        lost.add("transportation.detail")
    return mode, minutes


def _accommodation_object(
    value: dict[str, Any], lost: set[str]
) -> tuple[str, Money | None] | None:
    """Handle the object form ``{"name": ..., "room_type": ..., "cost": ...}``."""
    for key in value:
        if key not in _ACCOMMODATION_CONSUMED:
            lost.add(f"accommodation.{key}")
    name = value.get("name")
    if not (isinstance(name, str) and name.strip()):
        lost.add("accommodation.name")
        return None
    amount = _to_decimal(value.get("cost"))
    if amount is None:
        amount = _to_decimal(value.get("price"))
    elif _to_decimal(value.get("price")) not in (None, amount):
        lost.add("accommodation.price")
    return name.strip(), (Money(amount=amount) if amount is not None else None)


def to_canonical(raw: dict[str, Any]) -> tuple[Plan, list[str]]:
    """Convert a TravelPlanner record to ``(Plan, lost_fields)``.

    ``raw`` may be a full evaluation record (``{"idx", "query", "plan"}``) or
    any dict carrying a ``"plan"`` list. ``lost_fields`` is sorted and empty
    exactly when the conversion was lossless.
    """
    if not isinstance(raw, dict):
        raise TypeError(f"TravelPlanner record must be a dict, got {type(raw).__name__}")
    if "plan" not in raw:
        raise ValueError("TravelPlanner record has no 'plan' key")

    lost: set[str] = set()
    for key in raw:
        if key not in _RECORD_CONSUMED:
            lost.add(key)

    budget: Money | None = None
    if "budget" in raw:
        amount = _to_decimal(raw.get("budget"))
        if amount is None:
            lost.add("budget")
        else:
            budget = Money(amount=amount)

    steps = raw.get("plan") or []
    if not isinstance(steps, list):
        raise TypeError("TravelPlanner 'plan' must be a list")

    activities: list[Activity] = []
    max_day = 0

    for step_index, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            lost.add("plan")
            continue
        for key in step:
            if key not in _DAY_CONSUMED:
                lost.add(key)

        day_no = step.get("days", step.get("day"))
        if isinstance(day_no, str):
            day_no = _to_decimal(day_no)
            day_no = int(day_no) if day_no is not None else None
        if not isinstance(day_no, int) or isinstance(day_no, bool) or day_no < 1:
            day_no = step_index
        max_day = max(max_day, day_no)

        day_start = len(activities)
        for field in _POI_FIELDS:
            value = step.get(field)
            if isinstance(value, dict) and field == "accommodation":
                parsed = _accommodation_object(value, lost)
                if parsed is not None:
                    name, money = parsed
                    activities.append(
                        Activity(poi_name=name, day=day_no, cost=money)
                    )
                continue
            if not _is_nonempty_str(value):
                if value is not None and not isinstance(value, str):
                    lost.add(field)
                continue
            for name, money, note in _split_entities(value):
                if note:
                    lost.add(f"{field}.cost_note")
                activities.append(Activity(poi_name=name, day=day_no, cost=money))

        transportation = step.get("transportation")
        if _is_nonempty_str(transportation):
            if len(activities) > day_start:
                mode, minutes = _parse_transportation(transportation, lost)
                first = activities[day_start]
                first.transport_mode = mode
                first.transport_minutes = minutes
            else:
                # No activity on this day to hang the transport leg on.
                lost.add("transportation")

    plan = Plan(activities=activities, days=max(max_day, 1), budget=budget)
    return plan, sorted(lost)
