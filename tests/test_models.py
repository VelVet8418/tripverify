"""Tests for the canonical plan data model (Task 1).

Review Focus #4 is the centre of gravity here: a missing field, an explicit
null, and an empty string are three different things and must not be conflated.
"""

from __future__ import annotations

import json
from datetime import time
from decimal import Decimal

import pytest
from pydantic import ValidationError

from tripverify.models import Activity, Money, Plan


# --- Plan spec tests (verbatim from the plan) --------------------------------


def test_plan_roundtrip_preserves_all_fields():
    p = Plan(
        days=1,
        budget=Money(amount=Decimal("500")),
        activities=[
            Activity(
                poi_name="鼓浪屿",
                day=1,
                start=time(9, 0),
                end=time(12, 0),
                cost=Money(amount=Decimal("35")),
            )
        ],
    )
    assert Plan.from_json(p.to_json()) == p


def test_empty_plan_is_valid():
    p = Plan(days=1, activities=[], budget=None)
    assert p.activities == []


def test_empty_string_poi_name_rejected():
    with pytest.raises(ValidationError):
        Activity(poi_name="", day=1)


# --- Money -------------------------------------------------------------------


def test_money_defaults_to_cny():
    assert Money(amount=Decimal("10")).currency == "CNY"


def test_money_amount_none_means_not_provided():
    assert Money(amount=None).amount is None


def test_money_amount_is_decimal_not_float():
    m = Money(amount=Decimal("0.1"))
    assert isinstance(m.amount, Decimal)
    assert m.amount == Decimal("0.1")


def test_money_decimal_precision_survives_roundtrip():
    p = Plan(
        days=1,
        budget=Money(amount=Decimal("1234.56")),
        activities=[
            Activity(poi_name="x", day=1, cost=Money(amount=Decimal("0.07")))
        ],
    )
    back = Plan.from_json(p.to_json())
    assert back.budget is not None and back.budget.amount == Decimal("1234.56")
    assert back.activities[0].cost is not None
    assert back.activities[0].cost.amount == Decimal("0.07")


# --- Review Focus #4: missing vs null vs empty string ------------------------


def test_missing_optional_fields_default_to_none():
    a = Activity(poi_name="南普陀", day=1)
    assert a.start is None
    assert a.end is None
    assert a.cost is None
    assert a.transport_mode is None
    assert a.transport_minutes is None


def test_explicit_null_optional_fields_accepted():
    a = Activity(
        poi_name="南普陀",
        day=1,
        start=None,
        end=None,
        cost=None,
        transport_mode=None,
        transport_minutes=None,
    )
    assert a.cost is None


def test_missing_and_explicit_null_are_equal_objects():
    assert Activity(poi_name="南普陀", day=1) == Activity(
        poi_name="南普陀", day=1, start=None, cost=None, transport_mode=None
    )


def test_empty_string_poi_name_rejected_via_json():
    raw = json.dumps(
        {
            "days": 1,
            "budget": None,
            "activities": [{"poi_name": "", "day": 1}],
        }
    )
    with pytest.raises(ValidationError):
        Plan.from_json(raw)


def test_whitespace_only_poi_name_rejected():
    with pytest.raises(ValidationError):
        Activity(poi_name="   ", day=1)


def test_missing_poi_name_is_a_validation_error_not_empty_string():
    with pytest.raises(ValidationError):
        Activity(day=1)  # type: ignore[call-arg]


def test_null_poi_name_rejected():
    with pytest.raises(ValidationError):
        Activity(poi_name=None, day=1)  # type: ignore[arg-type]


# --- JSON round trip ---------------------------------------------------------


def test_empty_plan_roundtrip():
    p = Plan(days=3, activities=[], budget=None)
    assert Plan.from_json(p.to_json()) == p


def test_to_json_emits_parseable_json_with_all_keys():
    p = Plan(
        days=2,
        budget=Money(amount=Decimal("500"), currency="CNY"),
        activities=[
            Activity(
                poi_name="鼓浪屿",
                day=1,
                start=time(9, 0),
                end=time(12, 0),
                cost=Money(amount=Decimal("35")),
                transport_mode="metro",
                transport_minutes=25,
            )
        ],
    )
    raw = json.loads(p.to_json())
    assert raw["days"] == 2
    assert set(raw["activities"][0]) == {
        "poi_name",
        "day",
        "start",
        "end",
        "cost",
        "transport_mode",
        "transport_minutes",
    }
    assert raw["activities"][0]["transport_minutes"] == 25


def test_roundtrip_preserves_null_distinct_from_absent_semantics():
    p = Plan(
        days=1,
        activities=[Activity(poi_name="鼓浪屿", day=1)],
        budget=None,
    )
    back = Plan.from_json(p.to_json())
    assert back == p
    assert back.budget is None
    assert back.activities[0].start is None


def test_from_json_rejects_malformed_json():
    with pytest.raises(ValueError):
        Plan.from_json("{not json")


def test_cross_midnight_times_are_storable():
    # The model must not enforce start < end; that is Task 6's job.
    a = Activity(poi_name="夜市", day=1, start=time(22, 0), end=time(1, 0))
    assert a.start == time(22, 0) and a.end == time(1, 0)


# --- Field constraints -------------------------------------------------------


def test_day_must_be_one_indexed():
    with pytest.raises(ValidationError):
        Activity(poi_name="鼓浪屿", day=0)


def test_days_must_be_positive():
    with pytest.raises(ValidationError):
        Plan(days=0, activities=[], budget=None)


def test_transport_minutes_cannot_be_negative():
    with pytest.raises(ValidationError):
        Activity(poi_name="鼓浪屿", day=1, transport_minutes=-5)


def test_unknown_field_is_rejected():
    with pytest.raises(ValidationError):
        Activity(poi_name="鼓浪屿", day=1, room_type="suite")  # type: ignore[call-arg]
