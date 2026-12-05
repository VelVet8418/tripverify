"""ChinaTravel plan format -> canonical :class:`~tripverify.models.Plan`.

The canonical representation is *modelled on* ChinaTravel, but it is a strict
subset: ChinaTravel carries per-leg transport detail, ticket counts, intercity
vehicle identifiers and run-level telemetry that the canonical model has no
slot for. Every such key is reported in the ``lost`` list returned alongside
the plan -- a lossy conversion must never be silent.

Lost-field paths are **index free and de-duplicated**, e.g.
``itinerary.activities.transports.distance`` rather than one entry per
occurrence; the list answers "which fields were dropped", not "how often".

Source format reference: ``tests/fixtures/ct_sample.json`` (real sample, see
``tests/fixtures/SOURCES.md``).
"""

from __future__ import annotations

from datetime import time
from decimal import Decimal, InvalidOperation
from typing import Any

from ..models import Activity, Money, Plan

__all__ = ["to_canonical"]

#: Top-level keys that map onto the canonical model.
_PLAN_CONSUMED = frozenset({"itinerary", "budget"})

#: Per-day keys that map onto the canonical model.
_DAY_CONSUMED = frozenset({"day", "activities"})

#: Activity keys that map onto the canonical model.
_ACTIVITY_CONSUMED = frozenset(
    {"position", "start_time", "end_time", "cost", "price", "transports"}
)

#: Transport-leg keys consumed while deriving ``transport_mode`` / minutes.
_TRANSPORT_CONSUMED = frozenset({"mode", "start_time", "end_time"})


def _parse_time(raw: Any) -> time | None:
    """Parse ``"HH:MM"`` / ``"HH:MM:SS"``; return ``None`` if unparsable.

    ChinaTravel writes end-of-day as ``"24:00"`` (seen on `accommodation`
    activities). ``datetime.time`` cannot hold hour 24, but midnight is the
    same instant, so it maps to ``00:00`` -- no information is lost, and the
    temporal checker's cross-midnight rule reconstructs the duration.
    """
    if not isinstance(raw, str):
        return None
    parts = raw.strip().split(":")
    if len(parts) not in (2, 3):
        return None
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return None
    hh, mm = nums[0], nums[1]
    ss = nums[2] if len(nums) == 3 else 0
    if hh == 24 and mm == 0 and ss == 0:
        return time(0, 0)
    if not (0 <= hh < 24 and 0 <= mm < 60 and 0 <= ss < 60):
        return None
    return time(hh, mm, ss)


def _to_decimal(raw: Any) -> Decimal | None:
    """Coerce a JSON number / numeric string to ``Decimal``; else ``None``."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return Decimal(str(raw))
    if isinstance(raw, str):
        try:
            return Decimal(raw.strip())
        except (InvalidOperation, ValueError):
            return None
    return None


def _minutes_between(start: time | None, end: time | None) -> int | None:
    if start is None or end is None:
        return None
    s = start.hour * 60 + start.minute
    e = end.hour * 60 + end.minute
    if e < s:  # crossed midnight
        e += 24 * 60
    return e - s


def _activity_cost(src: dict[str, Any], lost: set[str], prefix: str) -> Money | None:
    """Fold ChinaTravel's ``cost`` / ``price`` pair into one canonical slot.

    They are aliases in practice (identical in the reference sample). When both
    are present *and disagree*, the unused one is genuine information loss and
    is reported.
    """
    cost = _to_decimal(src.get("cost")) if "cost" in src else None
    price = _to_decimal(src.get("price")) if "price" in src else None
    if "cost" in src and cost is None:
        lost.add(f"{prefix}.cost")
    if "price" in src and price is None and "cost" not in src:
        lost.add(f"{prefix}.price")
    chosen = cost if cost is not None else price
    if cost is not None and price is not None and cost != price:
        lost.add(f"{prefix}.price")
    if chosen is None:
        return None
    return Money(amount=chosen)


def _transports(
    legs: Any, lost: set[str], prefix: str
) -> tuple[str | None, int | None]:
    """Collapse a leg list into ``(transport_mode, transport_minutes)``.

    Minutes are the sum over legs; the mode is that of the longest leg (first
    one wins a tie). Anything that does not survive the collapse is reported.
    """
    if not isinstance(legs, list) or not legs:
        return None, None

    total = 0
    have_minutes = False
    best_mode: str | None = None
    best_len = -1
    modes: set[str] = set()

    for leg in legs:
        if not isinstance(leg, dict):
            lost.add(f"{prefix}.transports")
            continue
        for key in leg:
            if key not in _TRANSPORT_CONSUMED:
                lost.add(f"{prefix}.transports.{key}")
        mins = _minutes_between(
            _parse_time(leg.get("start_time")), _parse_time(leg.get("end_time"))
        )
        if mins is not None:
            total += mins
            have_minutes = True
        mode = leg.get("mode")
        if isinstance(mode, str) and mode.strip():
            modes.add(mode.strip())
            weight = mins if mins is not None else 0
            if weight > best_len:
                best_len, best_mode = weight, mode.strip()

    if len(modes) > 1:
        # Only one mode fits the canonical slot; the others are dropped.
        lost.add(f"{prefix}.transports.mode")
    return best_mode, (total if have_minutes else None)


def to_canonical(raw: dict[str, Any]) -> tuple[Plan, list[str]]:
    """Convert a ChinaTravel plan dict to ``(Plan, lost_fields)``.

    ``lost_fields`` is sorted and empty exactly when the conversion was
    lossless.
    """
    if not isinstance(raw, dict):
        raise TypeError(f"ChinaTravel plan must be a dict, got {type(raw).__name__}")

    lost: set[str] = set()
    for key in raw:
        if key not in _PLAN_CONSUMED:
            lost.add(key)

    budget: Money | None = None
    if "budget" in raw:
        amount = _to_decimal(raw.get("budget"))
        if amount is None:
            lost.add("budget")
        else:
            budget = Money(amount=amount)

    itinerary = raw.get("itinerary")
    if itinerary is None:
        itinerary = []
    elif not isinstance(itinerary, list):
        raise TypeError("ChinaTravel 'itinerary' must be a list")

    activities: list[Activity] = []
    max_day = 0

    for day_index, day_entry in enumerate(itinerary, start=1):
        if not isinstance(day_entry, dict):
            lost.add("itinerary")
            continue
        for key in day_entry:
            if key not in _DAY_CONSUMED:
                lost.add(f"itinerary.{key}")

        day_no = day_entry.get("day")
        if not isinstance(day_no, int) or isinstance(day_no, bool) or day_no < 1:
            day_no = day_index
        max_day = max(max_day, day_no)

        raw_activities = day_entry.get("activities") or []
        if not isinstance(raw_activities, list):
            lost.add("itinerary.activities")
            continue

        for item in raw_activities:
            if not isinstance(item, dict):
                lost.add("itinerary.activities")
                continue
            prefix = "itinerary.activities"

            name = item.get("position")
            if not (isinstance(name, str) and name.strip()):
                # Intercity legs (train / airplane) carry no `position`; the
                # arrival endpoint is the closest canonical POI.
                name = item.get("end")
                if isinstance(name, str) and name.strip():
                    # `end` was consumed as the POI name, `start` is dropped.
                    if "start" in item:
                        lost.add(f"{prefix}.start")
                else:
                    name = None

            for key in item:
                if key in _ACTIVITY_CONSUMED:
                    continue
                if key == "end" and name is not None and "position" not in item:
                    continue  # consumed as poi_name above
                lost.add(f"{prefix}.{key}")

            if name is None:
                # No usable POI name at all: the whole entry cannot be carried.
                lost.add(f"{prefix}.position")
                continue

            start = _parse_time(item.get("start_time"))
            end = _parse_time(item.get("end_time"))
            if item.get("start_time") is not None and start is None:
                lost.add(f"{prefix}.start_time")
            if item.get("end_time") is not None and end is None:
                lost.add(f"{prefix}.end_time")

            mode, minutes = _transports(item.get("transports"), lost, prefix)

            activities.append(
                Activity(
                    poi_name=name,
                    day=day_no,
                    start=start,
                    end=end,
                    cost=_activity_cost(item, lost, prefix),
                    transport_mode=mode,
                    transport_minutes=minutes,
                )
            )

    plan = Plan(activities=activities, days=max(max_day, 1), budget=budget)
    return plan, sorted(lost)
