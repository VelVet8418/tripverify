"""Tests for the transit feasibility constraint.

Two properties dominate this suite:

* **Partial decidability is not satisfaction.** If any adjacent pair lacks
  routing data, the whole constraint is ``UNDECIDABLE`` even when every other
  pair checks out. Returning ``SATISFIED`` on the strength of the pairs that
  happened to be answerable is exactly the silent folding the semantics
  forbids.
* **Conflicting sources are reported, not reconciled** (Review Focus #5).
  When the plan claims a 20 minute transfer and the routing provider says 50,
  the verdict is ``VIOLATED`` and *both* numbers appear in the evidence. The
  checker never picks a winner.
"""

from __future__ import annotations

from datetime import time
from typing import Any, Mapping

from tripverify.constraints.base import run_constraint
from tripverify.constraints.transit import TransitFeasibility
from tripverify.models import Activity, Plan
from tripverify.providers import NoData, NoDataType, Provider, ProviderValue
from tripverify.verdict import VerdictState

ROUTING_VERSION = "osrm@2026-12-01"


# --------------------------------------------------------------------------
# provider stubs (local to this test module on purpose)
# --------------------------------------------------------------------------


class RoutingStub(Provider):
    """Answers ``minutes`` from a table; anything unlisted is ``NoData``."""

    def __init__(self, table: Mapping[str, Any], version: str = ROUTING_VERSION):
        self._table = dict(table)
        self._version = version
        self.calls: list[tuple[str, str]] = []

    @property
    def version(self) -> str:
        return self._version

    def lookup(self, entity: str, field: str) -> ProviderValue | NoDataType:
        self.calls.append((entity, field))
        if field != "minutes" or entity not in self._table:
            return NoData
        return ProviderValue(
            value=self._table[entity], source="routing", version=self._version
        )


class AngryRouting(Provider):
    """A broken data source: raises instead of answering."""

    version = "angry@v0"

    def lookup(self, entity: str, field: str) -> ProviderValue | NoDataType:
        raise RuntimeError("routing backend down")


class NullRouting(Provider):
    """Never has data (equivalent to NullProvider, kept local for clarity)."""

    version = "null@v1"

    def lookup(self, entity: str, field: str) -> NoDataType:
        return NoData


# --------------------------------------------------------------------------
# plan helpers
# --------------------------------------------------------------------------


def act(
    name: str,
    start: time | None,
    end: time | None,
    *,
    day: int = 1,
    transport_minutes: int | None = None,
) -> Activity:
    return Activity(
        poi_name=name,
        day=day,
        start=start,
        end=end,
        transport_minutes=transport_minutes,
    )


def two_stop_plan(
    gap_start: time = time(9, 0),
    gap_end: time = time(12, 0),
    second_start: time = time(13, 0),
    *,
    transport_minutes: int | None = None,
) -> Plan:
    """鼓浪屿 (09:00-12:00) then 南普陀 starting at ``second_start``."""
    return Plan(
        days=1,
        activities=[
            act("鼓浪屿", gap_start, gap_end),
            act("南普陀", second_start, time(15, 0),
                transport_minutes=transport_minutes),
        ],
    )


LEG = "鼓浪屿->南普陀"


# --------------------------------------------------------------------------
# core judgements
# --------------------------------------------------------------------------


def test_constraint_id_is_transit_feasibility() -> None:
    assert TransitFeasibility().constraint_id == "transit_feasibility"


def test_sufficient_gap_satisfied() -> None:
    # 60 minute gap, provider says the leg takes 30.
    v = TransitFeasibility().check(
        two_stop_plan(), {"routing": RoutingStub({LEG: 30})}
    )
    assert v.state is VerdictState.SATISFIED
    assert v.constraint_id == "transit_feasibility"
    assert v.evidence.provider_version == ROUTING_VERSION


def test_insufficient_gap_violated() -> None:
    # 60 minute gap, provider says the leg takes 90.
    v = TransitFeasibility().check(
        two_stop_plan(), {"routing": RoutingStub({LEG: 90})}
    )
    assert v.state is VerdictState.VIOLATED
    assert v.evidence.elements == [0, 1]
    assert "90" in v.evidence.source_values["provider:routing"]


def test_gap_exactly_equal_to_required_is_satisfied() -> None:
    # Boundary: gap == required minutes is feasible, not a violation.
    v = TransitFeasibility().check(
        two_stop_plan(), {"routing": RoutingStub({LEG: 60})}
    )
    assert v.state is VerdictState.SATISFIED


def test_zero_minute_leg_is_a_value_not_missing_data() -> None:
    # ProviderValue(value=0) is truthy: "known to be zero" != "unknown".
    plan = two_stop_plan(second_start=time(12, 0))  # zero gap
    v = TransitFeasibility().check(plan, {"routing": RoutingStub({LEG: 0})})
    assert v.state is VerdictState.SATISFIED


def test_overlapping_activities_have_negative_gap_and_violate() -> None:
    plan = two_stop_plan(second_start=time(11, 0))  # starts before previous end
    v = TransitFeasibility().check(plan, {"routing": RoutingStub({LEG: 10})})
    assert v.state is VerdictState.VIOLATED


def test_lookup_uses_arrow_entity_and_minutes_field() -> None:
    stub = RoutingStub({LEG: 10})
    TransitFeasibility().check(two_stop_plan(), {"routing": stub})
    assert stub.calls == [(LEG, "minutes")]


# --------------------------------------------------------------------------
# UNDECIDABLE: the only legitimate source is NoData
# --------------------------------------------------------------------------


def test_nodata_from_routing_is_UNDECIDABLE() -> None:
    v = TransitFeasibility().check(two_stop_plan(), {"routing": NullRouting()})
    assert v.state is VerdictState.UNDECIDABLE


def test_absent_routing_provider_is_UNDECIDABLE_not_ERROR() -> None:
    # Missing data source is a data problem, not a code fault.
    v = TransitFeasibility().check(two_stop_plan(), {})
    assert v.state is VerdictState.UNDECIDABLE
    assert v.state is not VerdictState.ERROR


def test_missing_times_are_UNDECIDABLE() -> None:
    plan = Plan(
        days=1,
        activities=[act("鼓浪屿", time(9, 0), None), act("南普陀", None, None)],
    )
    v = TransitFeasibility().check(plan, {"routing": RoutingStub({LEG: 10})})
    assert v.state is VerdictState.UNDECIDABLE


def test_partially_decidable_is_UNDECIDABLE_not_SATISFIED() -> None:
    # Leg 1 is answerable and fine; leg 2 has no routing data.
    plan = Plan(
        days=1,
        activities=[
            act("鼓浪屿", time(9, 0), time(12, 0)),
            act("南普陀", time(13, 0), time(15, 0)),
            act("中山路", time(16, 0), time(18, 0)),
        ],
    )
    v = TransitFeasibility().check(plan, {"routing": RoutingStub({LEG: 10})})
    assert v.state is VerdictState.UNDECIDABLE
    assert v.state is not VerdictState.SATISFIED
    assert v.evidence.elements == [1, 2]


def test_violation_outranks_undecidable() -> None:
    # Leg 1 violates, leg 2 is unknown: a proven violation still decides.
    plan = Plan(
        days=1,
        activities=[
            act("鼓浪屿", time(9, 0), time(12, 0)),
            act("南普陀", time(12, 10), time(15, 0)),
            act("中山路", time(16, 0), time(18, 0)),
        ],
    )
    v = TransitFeasibility().check(plan, {"routing": RoutingStub({LEG: 90})})
    assert v.state is VerdictState.VIOLATED


# --------------------------------------------------------------------------
# Review Focus #5: conflicting sources
# --------------------------------------------------------------------------


def test_plan_and_provider_disagree_reports_both() -> None:
    plan = two_stop_plan(transport_minutes=20)  # plan says 20, provider says 50
    v = TransitFeasibility().check(plan, {"routing": RoutingStub({LEG: 50})})
    assert v.state is VerdictState.VIOLATED
    assert v.evidence.source_values["plan"] == "20"
    assert v.evidence.source_values["provider:routing"] == "50"


def test_conflict_violates_even_when_both_values_fit_the_gap() -> None:
    # 60 minute gap; plan says 20, provider says 30 — both feasible, yet the
    # plan is demonstrably wrong about its own itinerary. Not silently excused.
    plan = two_stop_plan(transport_minutes=20)
    v = TransitFeasibility().check(plan, {"routing": RoutingStub({LEG: 30})})
    assert v.state is VerdictState.VIOLATED
    assert v.evidence.source_values["plan"] == "20"
    assert v.evidence.source_values["provider:routing"] == "30"


def test_conflict_is_detected_even_when_times_are_missing() -> None:
    # No gap can be computed, but the two sources still contradict each other.
    plan = Plan(
        days=1,
        activities=[
            act("鼓浪屿", time(9, 0), None),
            act("南普陀", None, None, transport_minutes=20),
        ],
    )
    v = TransitFeasibility().check(plan, {"routing": RoutingStub({LEG: 50})})
    assert v.state is VerdictState.VIOLATED
    assert v.evidence.source_values["plan"] == "20"
    assert v.evidence.source_values["provider:routing"] == "50"


def test_agreeing_sources_are_not_a_conflict() -> None:
    plan = two_stop_plan(transport_minutes=30)
    v = TransitFeasibility().check(plan, {"routing": RoutingStub({LEG: 30})})
    assert v.state is VerdictState.SATISFIED


def test_plan_silence_is_not_a_conflict() -> None:
    # transport_minutes is None: the plan made no claim to contradict.
    v = TransitFeasibility().check(
        two_stop_plan(transport_minutes=None), {"routing": RoutingStub({LEG: 30})}
    )
    assert v.state is VerdictState.SATISFIED
    assert "plan" not in v.evidence.source_values


def test_conflict_outranks_gap_sufficiency_in_evidence_labelling() -> None:
    plan = two_stop_plan(transport_minutes=20)
    v = TransitFeasibility().check(plan, {"routing": RoutingStub({LEG: 50})})
    assert "冲突" in v.evidence.rationale or "conflict" in v.evidence.rationale
    assert v.evidence.provider_version == ROUTING_VERSION


# --------------------------------------------------------------------------
# NOT_APPLICABLE and ERROR boundaries
# --------------------------------------------------------------------------


def test_single_activity_plan_is_NOT_APPLICABLE() -> None:
    plan = Plan(days=1, activities=[act("鼓浪屿", time(9, 0), time(12, 0))])
    v = TransitFeasibility().check(plan, {"routing": RoutingStub({})})
    assert v.state is VerdictState.NOT_APPLICABLE


def test_empty_plan_is_NOT_APPLICABLE() -> None:
    v = TransitFeasibility().check(Plan(days=1, activities=[]), {})
    assert v.state is VerdictState.NOT_APPLICABLE


def test_provider_exception_becomes_ERROR_not_UNDECIDABLE() -> None:
    v = run_constraint(
        TransitFeasibility(), two_stop_plan(), {"routing": AngryRouting()}
    )
    assert v.state is VerdictState.ERROR
    assert v.state is not VerdictState.UNDECIDABLE
    assert "RuntimeError" in v.evidence.rationale


def test_non_numeric_provider_value_is_ERROR() -> None:
    # A corrupt data source is a broken run, not missing data.
    v = run_constraint(
        TransitFeasibility(),
        two_stop_plan(),
        {"routing": RoutingStub({LEG: "soon-ish"})},
    )
    assert v.state is VerdictState.ERROR


# --------------------------------------------------------------------------
# multi-day itineraries
# --------------------------------------------------------------------------


def test_cross_day_gap_is_large_and_satisfied() -> None:
    plan = Plan(
        days=2,
        activities=[
            act("鼓浪屿", time(9, 0), time(12, 0), day=1),
            act("南普陀", time(9, 0), time(12, 0), day=2),
        ],
    )
    v = TransitFeasibility().check(plan, {"routing": RoutingStub({LEG: 600})})
    assert v.state is VerdictState.SATISFIED


def test_cross_midnight_activity_end_rolls_over() -> None:
    # 夜市 22:00-01:00 ends after midnight; the next stop starts 01:30 on day 2,
    # leaving 30 minutes — not the 23.5 hours a naive subtraction would see.
    plan = Plan(
        days=2,
        activities=[
            act("夜市", time(22, 0), time(1, 0), day=1),
            act("南普陀", time(1, 30), time(3, 0), day=2),
        ],
    )
    stub = RoutingStub({"夜市->南普陀": 45})
    v = TransitFeasibility().check(plan, {"routing": stub})
    assert v.state is VerdictState.VIOLATED
