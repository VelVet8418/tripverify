"""Adapter tests: foreign plan formats -> canonical plan + lost-field list.

The load-bearing property is the second return value. A conversion that
silently drops `room_type`, a flight number or a nightly-rate note inflates
every downstream score, so the adapters are required to *name* what they
dropped.
"""

from __future__ import annotations

import json
from decimal import Decimal
from datetime import time
from pathlib import Path

import pytest

from tripverify.adapters import chinatravel, get_adapter, travelplanner
from tripverify.models import Plan

FIXTURES = Path(__file__).parent / "fixtures"


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# ChinaTravel
# --------------------------------------------------------------------------


def test_chinatravel_sample_converts():
    plan, lost = chinatravel.to_canonical(load_fixture("ct_sample.json"))
    assert isinstance(plan, Plan)
    assert plan.days >= 1
    assert len(plan.activities) > 0


def test_chinatravel_sample_preserves_first_activity_fields():
    plan, _ = chinatravel.to_canonical(load_fixture("ct_sample.json"))
    first = plan.activities[0]
    # Intercity train leg: no `position`, so the arrival endpoint names it.
    assert first.poi_name == "南京站"
    assert first.day == 1
    assert first.start == time(0, 2)
    assert first.end == time(2, 15)
    assert first.cost is not None and first.cost.amount == Decimal("94.54")


def test_chinatravel_sample_collapses_transport_legs():
    plan, _ = chinatravel.to_canonical(load_fixture("ct_sample.json"))
    # 夫子庙 is reached by walk 2min + metro 14min + walk 6min = 22min total,
    # and the longest leg (metro) names the mode.
    fuzimiao = next(a for a in plan.activities if a.poi_name == "夫子庙")
    assert fuzimiao.transport_minutes == 22
    assert fuzimiao.transport_mode == "metro"


def test_chinatravel_real_sample_reports_telemetry_as_lost():
    """Run-level telemetry has no canonical slot and must be named, not dropped."""
    _, lost = chinatravel.to_canonical(load_fixture("ct_sample.json"))
    assert "people_number" in lost
    assert "start_city" in lost
    assert "target_city" in lost
    assert "search_time_sec" in lost
    assert "all_constraints_pass" in lost


def test_chinatravel_nested_lost_fields_use_dotted_paths():
    _, lost = chinatravel.to_canonical(load_fixture("ct_sample.json"))
    assert "itinerary.activities.tickets" in lost
    assert "itinerary.activities.type" in lost
    assert "itinerary.activities.TrainID" in lost
    assert "itinerary.activities.transports.distance" in lost
    # Several legs with different modes: only one survives the collapse.
    assert "itinerary.activities.transports.mode" in lost


def test_chinatravel_lost_list_is_sorted_and_deduplicated():
    _, lost = chinatravel.to_canonical(load_fixture("ct_sample.json"))
    assert lost == sorted(set(lost))


def test_chinatravel_lossless_conversion_reports_empty_list():
    plan, lost = chinatravel.to_canonical(load_fixture("ct_lossless_min.json"))
    assert lost == []
    assert len(plan.activities) == 1
    assert plan.activities[0].cost is not None
    assert plan.activities[0].cost.amount == Decimal("0")


def test_chinatravel_maps_top_level_budget():
    plan, lost = chinatravel.to_canonical(
        {"itinerary": [{"day": 1, "activities": []}], "budget": 3000}
    )
    assert plan.budget is not None and plan.budget.amount == Decimal("3000")
    assert lost == []


def test_chinatravel_empty_itinerary_yields_valid_empty_plan():
    plan, lost = chinatravel.to_canonical({"itinerary": []})
    assert plan.activities == []
    assert plan.days == 1  # days >= 1 is a model invariant
    assert lost == []


def test_chinatravel_price_cost_disagreement_is_lost():
    raw = {
        "itinerary": [
            {
                "day": 1,
                "activities": [{"position": "鼓浪屿", "cost": 35, "price": 50}],
            }
        ]
    }
    plan, lost = chinatravel.to_canonical(raw)
    assert plan.activities[0].cost.amount == Decimal("35")
    assert "itinerary.activities.price" in lost


def test_chinatravel_agreeing_price_and_cost_is_not_a_loss():
    raw = {
        "itinerary": [
            {
                "day": 1,
                "activities": [{"position": "鼓浪屿", "cost": 35, "price": 35}],
            }
        ]
    }
    _, lost = chinatravel.to_canonical(raw)
    assert lost == []


def test_chinatravel_unparsable_time_is_reported_not_silently_dropped():
    raw = {
        "itinerary": [
            {"day": 1, "activities": [{"position": "鼓浪屿", "start_time": "soon"}]}
        ]
    }
    plan, lost = chinatravel.to_canonical(raw)
    assert plan.activities[0].start is None
    assert "itinerary.activities.start_time" in lost


def test_chinatravel_end_of_day_24_00_maps_to_midnight():
    """ChinaTravel writes end-of-day as "24:00"; midnight is the same instant."""
    raw = {
        "itinerary": [
            {
                "day": 1,
                "activities": [
                    {
                        "position": "南京金陵饭店",
                        "start_time": "17:30",
                        "end_time": "24:00",
                    }
                ],
            }
        ]
    }
    plan, lost = chinatravel.to_canonical(raw)
    assert plan.activities[0].end == time(0, 0)
    assert lost == []


def test_chinatravel_rejects_non_dict():
    with pytest.raises(TypeError):
        chinatravel.to_canonical([1, 2, 3])  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# TravelPlanner
# --------------------------------------------------------------------------


def test_travelplanner_sample_converts():
    plan, lost = travelplanner.to_canonical(load_fixture("tp_sample.json"))
    assert isinstance(plan, Plan)
    assert plan.days == 3
    assert len(plan.activities) > 0


def test_travelplanner_sample_parses_meal_costs():
    plan, _ = travelplanner.to_canonical(load_fixture("tp_sample.json"))
    lunch = next(a for a in plan.activities if a.poi_name.startswith("Catfish"))
    assert lunch.day == 1
    assert lunch.cost is not None and lunch.cost.amount == Decimal("14")


def test_travelplanner_sample_splits_multiple_attractions():
    plan, _ = travelplanner.to_canonical(load_fixture("tp_sample.json"))
    day2 = [a.poi_name for a in plan.activities if a.day == 2]
    assert "Ripley's Aquarium of Myrtle Beach, Myrtle Beach" in day2
    assert "Broadway at the Beach, Myrtle Beach" in day2


def test_travelplanner_sample_derives_flight_duration():
    plan, lost = travelplanner.to_canonical(load_fixture("tp_sample.json"))
    first = plan.activities[0]
    assert first.transport_mode == "flight"
    assert first.transport_minutes == 148  # 11:03 -> 13:31
    assert "transportation.flight_number" in lost


def test_travelplanner_real_sample_reports_record_level_loss():
    """`idx` and the natural-language `query` (which carries the budget) are lost."""
    plan, lost = travelplanner.to_canonical(load_fixture("tp_sample.json"))
    assert "idx" in lost
    assert "query" in lost
    assert "current_city" in lost
    # Budget lives only in free text; no semantic guessing (spec SS5.2).
    assert plan.budget is None


def test_travelplanner_nightly_rate_note_is_reported():
    _, lost = travelplanner.to_canonical(load_fixture("tp_sample.json"))
    # "Cost: 321 for 3 nights" -- the "for 3 nights" qualifier cannot be carried.
    assert "accommodation.cost_note" in lost


def test_lossy_conversion_records_lost_fields():
    raw = {
        "plan": [
            {
                "days": 1,
                "attraction": "SkyWheel Myrtle Beach, Myrtle Beach",
                "accommodation": {
                    "name": "Adorable Prospect Heights 1 Bedroom",
                    "room_type": "Entire home/apt",
                    "minimum_nights": 3,
                    "cost": 321,
                },
            }
        ]
    }
    plan, lost = travelplanner.to_canonical(raw)
    assert "accommodation.room_type" in lost  # canonical has no such field
    assert "accommodation.minimum_nights" in lost
    assert lost  # non-empty
    stay = next(a for a in plan.activities if a.poi_name.startswith("Adorable"))
    assert stay.cost is not None and stay.cost.amount == Decimal("321")


def test_travelplanner_lossless_conversion_reports_empty_list():
    plan, lost = travelplanner.to_canonical(load_fixture("tp_lossless_min.json"))
    assert lost == []
    assert len(plan.activities) == 1
    assert plan.activities[0].poi_name == "SkyWheel Myrtle Beach, Myrtle Beach"


def test_travelplanner_lost_list_is_sorted_and_deduplicated():
    _, lost = travelplanner.to_canonical(load_fixture("tp_sample.json"))
    assert lost == sorted(set(lost))


def test_travelplanner_dash_placeholder_is_not_a_loss():
    """`"-"` means "nothing planned", which is faithfully representable."""
    _, lost = travelplanner.to_canonical(
        {"plan": [{"days": 1, "attraction": "Pier, Chicago", "breakfast": "-"}]}
    )
    assert lost == []


def test_travelplanner_maps_explicit_budget():
    plan, lost = travelplanner.to_canonical(
        {"plan": [{"days": 1, "attraction": "Pier, Chicago"}], "budget": 1400}
    )
    assert plan.budget is not None and plan.budget.amount == Decimal("1400")
    assert lost == []


def test_travelplanner_transportation_with_no_activity_is_lost():
    _, lost = travelplanner.to_canonical(
        {"plan": [{"days": 1, "transportation": "Taxi; Cost: 50"}]}
    )
    assert "transportation" in lost


def test_travelplanner_transport_cost_is_lost_not_folded_into_poi_cost():
    plan, lost = travelplanner.to_canonical(
        {
            "plan": [
                {
                    "days": 1,
                    "attraction": "Pier, Chicago",
                    "transportation": "Taxi, Cost: 50",
                }
            ]
        }
    )
    assert plan.activities[0].transport_mode == "taxi"
    assert plan.activities[0].cost is None
    assert "transportation.cost" in lost


def test_travelplanner_null_plan_yields_empty_plan():
    plan, lost = travelplanner.to_canonical({"idx": 7, "query": "...", "plan": None})
    assert plan.activities == []
    assert plan.days == 1
    assert "idx" in lost and "query" in lost


def test_travelplanner_requires_plan_key():
    with pytest.raises(ValueError):
        travelplanner.to_canonical({"idx": 1})


def test_travelplanner_rejects_non_dict():
    with pytest.raises(TypeError):
        travelplanner.to_canonical("not a record")  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# Shared contract
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "fixture"),
    [("chinatravel", "ct_sample.json"), ("travelplanner", "tp_sample.json")],
)
def test_adapters_are_deterministic_and_registered(name, fixture):
    adapter = get_adapter(name)
    raw = load_fixture(fixture)
    first = adapter.to_canonical(raw)
    second = adapter.to_canonical(load_fixture(fixture))
    assert first == second


@pytest.mark.parametrize(
    ("name", "fixture"),
    [("chinatravel", "ct_sample.json"), ("travelplanner", "tp_sample.json")],
)
def test_converted_plans_round_trip_through_canonical_json(name, fixture):
    plan, _ = get_adapter(name).to_canonical(load_fixture(fixture))
    assert Plan.from_json(plan.to_json()) == plan


def test_get_adapter_rejects_unknown_format():
    with pytest.raises(KeyError):
        get_adapter("nonexistent")
