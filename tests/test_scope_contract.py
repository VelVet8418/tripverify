"""The scope contract: which checkers judge per activity, and what that promises.

Background (research note 23). Constraint-level scores cannot tell a plan that
misses one opening time out of fifteen from one that misses eight: both are a
single VIOLATED verdict. ``Evidence.elements`` looked like it could carry the
difference, but its meaning varies by constraint and by state, and it never
records how many activities were judged, so it has no denominator.

The fix is a declaration, not a heuristic in the harness: a constraint states
``scope = "plan"`` or ``scope = "activity"``, and an activity-scope verdict
carries ``element_states`` -- every judged activity with its own state -- whose
fold must equal the verdict's state. ``run_constraint`` enforces that at the
boundary every verdict crosses.

The tests are in four groups:

1. the declared scopes, pinned to the table in the research note;
2. the contract enforced at runtime, one breach per test;
3. the property: every registered checker honours its contract on arbitrary
   plans and providers;
4. the point of the exercise: element-level counts discriminate where
   constraint-level counts cannot.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import time
from decimal import Decimal
from pathlib import Path
from typing import Any, Final

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tests.strategies import _POI_NAMES, any_plan, provider_sets
from tripverify import cli
from tripverify.aggregate import aggregate, aggregate_elements
from tripverify.constraints.base import (
    Constraint,
    registry,
    run_constraint,
    verify_all,
)
from tripverify.constraints.hours import CLOSE_FIELD, OPEN_FIELD, OpeningHours
from tripverify.constraints.structural import LogicalConsistency, RequiredPOI
from tripverify.constraints.temporal import TemporalConsistency
from tripverify.constraints.transit import TransitFeasibility
from tripverify.models import Activity, Money, Plan
from tripverify.providers import NoData, NoDataType, Provider, ProviderValue
from tripverify.verdict import Evidence, Report, Verdict, VerdictState, fold_states

S = VerdictState.SATISFIED
V = VerdictState.VIOLATED
U = VerdictState.UNDECIDABLE

#: research/23 section 3, as decided. A change here is a semantics change.
DECLARED_SCOPES: Final[dict[str, str]] = {
    "opening_hours": "activity",
    "logical_consistency": "activity",
    "temporal_consistency": "activity",
    "transit_feasibility": "activity",
    "budget_total": "plan",
    "budget_conformance": "plan",
    "required_poi": "plan",
}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


class Hours(Provider):
    """Publishes opening hours from a table; unlisted names are ``NoData``."""

    version = "hours@test"

    def __init__(self, table: Mapping[str, tuple[str, str]]) -> None:
        self._table = dict(table)

    def lookup(self, entity: str, field: str) -> ProviderValue | NoDataType:
        row = self._table.get(entity)
        if row is None:
            return NoData
        value = row[0] if field == OPEN_FIELD else row[1] if field == CLOSE_FIELD else None
        if value is None:
            return NoData
        return ProviderValue(value=value, source="test", version=self.version)


def visit(name: str, day: int, start: str | None, end: str | None) -> Activity:
    def clock(text: str | None) -> time | None:
        if text is None:
            return None
        h, m = text.split(":")
        return time(int(h), int(m))

    return Activity(poi_name=name, day=day, start=clock(start), end=clock(end))


def plan_of(*activities: Activity, days: int = 1) -> Plan:
    return Plan(days=days, activities=list(activities))


def states_of(verdict: Verdict) -> dict[int, VerdictState]:
    assert verdict.evidence.element_states is not None, verdict
    return verdict.evidence.element_states


# --------------------------------------------------------------------------
# 1. declared scopes
# --------------------------------------------------------------------------


def test_every_registered_constraint_declares_the_scope_research_23_assigns() -> None:
    declared = {name: cls.scope for name, cls in registry().items()}
    assert declared == DECLARED_SCOPES


def test_scope_defaults_to_plan_the_side_that_cannot_miscount() -> None:
    class Undeclared(Constraint):
        constraint_id = "undeclared"

        def check(self, plan: Plan, providers: Mapping[str, Provider]) -> Verdict:
            raise NotImplementedError

    assert Undeclared.scope == "plan"


# --------------------------------------------------------------------------
# fold_states and the model-level invariant
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("states", "folded"),
    [
        ([S], S),
        ([S, S], S),
        ([S, U], U),
        ([U, U], U),
        ([S, V], V),
        ([U, V], V),
        ([S, U, V], V),
    ],
)
def test_fold_violation_beats_unknown_beats_pass(
    states: list[VerdictState], folded: VerdictState
) -> None:
    assert fold_states(states) is folded


def test_folding_nothing_is_refused_not_a_vacuous_pass() -> None:
    with pytest.raises(ValueError, match="empty"):
        fold_states([])


@pytest.mark.parametrize("stray", [VerdictState.ERROR, VerdictState.NOT_APPLICABLE])
def test_run_level_states_cannot_describe_one_activity(stray: VerdictState) -> None:
    with pytest.raises(ValueError):
        fold_states([S, stray])
    with pytest.raises(ValueError):
        Evidence(rationale="x", element_states={0: stray})


def test_an_empty_breakdown_is_rejected_none_means_no_breakdown() -> None:
    with pytest.raises(ValueError):
        Evidence(rationale="x", element_states={})
    assert Evidence(rationale="x").element_states is None


def test_element_states_survive_a_json_round_trip() -> None:
    v = Verdict("c", V, Evidence(rationale="r", element_states={0: S, 2: V}))
    again = Verdict.model_validate_json(v.model_dump_json())
    assert again.evidence.element_states == {0: S, 2: V}


# --------------------------------------------------------------------------
# 2. the contract, enforced at the boundary
# --------------------------------------------------------------------------


def _returning(scope: str, verdict: Verdict) -> Constraint:
    class Fixed(Constraint):
        constraint_id = "fixed"

        def check(self, plan: Plan, providers: Mapping[str, Provider]) -> Verdict:
            return verdict

    Fixed.scope = scope  # type: ignore[assignment]
    return Fixed()


TWO = plan_of(visit("A", 1, "09:00", "10:00"), visit("B", 1, "11:00", "12:00"))


def _breach(scope: str, state: VerdictState, element_states: Any) -> Verdict:
    returned = Verdict("fixed", state, Evidence(rationale="r", element_states=element_states))
    out = run_constraint(_returning(scope, returned), TWO)
    return out


def test_a_conforming_activity_verdict_passes_through_as_the_same_object() -> None:
    returned = Verdict("fixed", V, Evidence(rationale="r", element_states={0: S, 1: V}))
    assert run_constraint(_returning("activity", returned), TWO) is returned


def test_a_conforming_plan_verdict_passes_through_as_the_same_object() -> None:
    returned = Verdict("fixed", S, Evidence(rationale="r"))
    assert run_constraint(_returning("plan", returned), TWO) is returned


@pytest.mark.parametrize(
    ("scope", "state", "element_states", "why"),
    [
        ("plan", S, {0: S}, "plan-scope"),
        ("activity", S, None, "gave no element_states"),
        ("activity", V, {0: S, 1: S}, "fold to SATISFIED"),
        ("activity", S, {0: S, 1: U}, "fold to UNDECIDABLE"),
        ("activity", S, {0: S, 5: S}, "outside a plan of 2"),
        ("activity", VerdictState.NOT_APPLICABLE, {0: S}, "NOT_APPLICABLE verdict"),
        ("trip", S, None, "neither 'plan' nor 'activity'"),
    ],
)
def test_each_breach_of_the_contract_becomes_error(
    scope: str, state: VerdictState, element_states: Any, why: str
) -> None:
    out = _breach(scope, state, element_states)
    assert out.state is VerdictState.ERROR
    assert out.evidence.source_values["contract"] == "scope"
    assert why in out.evidence.rationale


def test_a_breach_is_error_never_undecidable() -> None:
    # The library's founding rule, applied to the new contract: a checker
    # that misreports its own breakdown has broken the run, it has not run
    # out of data.
    out = _breach("activity", S, None)
    assert out.state is not VerdictState.UNDECIDABLE


# --------------------------------------------------------------------------
# 3. every registered checker honours its contract
# --------------------------------------------------------------------------

_HOURS_CHOICES: Final = st.one_of(
    st.none(),
    st.just(("00:00", "00:00")),
    st.tuples(
        st.sampled_from(["06:00", "08:30", "13:00", "17:00", "20:00"]),
        st.sampled_from(["02:00", "11:00", "15:00", "17:30", "23:59"]),
    ),
)


@st.composite
def _providers(draw: st.DrawFn) -> dict[str, Provider]:
    base = dict(draw(provider_sets()))
    if draw(st.booleans()):
        table = {}
        for name in _POI_NAMES:
            row = draw(_HOURS_CHOICES)
            if row is not None:
                table[name] = row
        base["poi"] = Hours(table)
    return base


@given(plan=any_plan(), providers=_providers())
@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_no_registered_checker_ever_breaches_its_scope_contract(
    plan: Plan, providers: dict[str, Provider]
) -> None:
    constraints: list[Constraint | type[Constraint]] = [
        cls for name, cls in registry().items() if name != "required_poi"
    ]
    constraints.append(RequiredPOI([_POI_NAMES[0]]))
    for verdict in verify_all(plan, providers, constraints):
        breach = verdict.evidence.source_values.get("contract")
        assert breach != "scope", verdict.evidence.rationale
        scope = DECLARED_SCOPES[verdict.constraint_id]
        states = verdict.evidence.element_states
        if scope == "plan" or verdict.state not in (S, V, U):
            assert states is None
        else:
            assert states, verdict
            assert set(states) <= set(range(len(plan.activities)))
            assert fold_states(states.values()) is verdict.state


# --------------------------------------------------------------------------
# 4. the discrimination the contract was built for
# --------------------------------------------------------------------------


def _fifteen_visits(late: int) -> Plan:
    """Fifteen visits to POIs open 09:00-17:00; the first ``late`` overrun."""
    acts = []
    for i in range(15):
        day = i // 5 + 1
        start_h = 9 + (i % 5)
        if i < late:
            acts.append(visit(f"P{i}", day, f"{start_h + 8}:00", f"{start_h + 9}:00"))
        else:
            acts.append(visit(f"P{i}", day, f"{start_h}:00", f"{start_h}:30"))
    return Plan(days=3, activities=acts)


def test_one_late_visit_and_eight_late_visits_differ_only_at_element_level() -> None:
    poi = Hours({f"P{i}": ("09:00", "17:00") for i in range(15)})
    one = Report(plan_id="one", verdicts=[run_constraint(OpeningHours, _fifteen_visits(1), {"poi": poi})])
    eight = Report(plan_id="eight", verdicts=[run_constraint(OpeningHours, _fifteen_visits(8), {"poi": poi})])

    # Constraint level: indistinguishable. This is PROBE-02's finding.
    assert aggregate(one).strict == aggregate(eight).strict == 0.0

    # Element level: 14/15 against 7/15.
    e1, e8 = aggregate_elements(one), aggregate_elements(eight)
    assert (e1.satisfied, e1.violated) == (14, 1)
    assert (e8.satisfied, e8.violated) == (7, 8)
    assert e1.strict == pytest.approx(14 / 15)
    assert e8.strict == pytest.approx(7 / 15)


def test_three_mutual_overlaps_count_three_and_two_beside_a_clean_one_count_two() -> None:
    # research/23 section 4: the unit is the activity, not the overlapping pair.
    tangle = plan_of(
        visit("A", 1, "09:00", "12:00"),
        visit("B", 1, "10:00", "12:30"),
        visit("C", 1, "11:00", "13:00"),
    )
    pair = plan_of(
        visit("A", 1, "09:00", "11:00"),
        visit("B", 1, "10:00", "12:00"),
        visit("C", 1, "14:00", "15:00"),
    )
    assert states_of(run_constraint(TemporalConsistency, tangle)) == {0: V, 1: V, 2: V}
    assert states_of(run_constraint(TemporalConsistency, pair)) == {0: V, 1: V, 2: S}


def test_temporal_doubt_sits_with_the_activity_whose_time_is_missing() -> None:
    p = plan_of(
        visit("A", 1, "09:00", "10:00"),
        visit("B", 1, None, None),
        visit("C", 1, "11:00", "12:00"),
    )
    v = run_constraint(TemporalConsistency, p)
    assert v.state is U
    assert states_of(v) == {0: S, 1: U, 2: S}


def test_temporal_violation_still_counts_the_untimed_activity_as_undecidable() -> None:
    p = plan_of(
        visit("A", 1, "09:00", "11:00"),
        visit("B", 1, "10:00", "12:00"),
        visit("C", 1, None, "13:00"),
    )
    v = run_constraint(TemporalConsistency, p)
    assert v.state is V
    assert states_of(v) == {0: V, 1: V, 2: U}


def test_logical_consistency_judges_only_activities_that_share_a_day() -> None:
    p = plan_of(
        visit("A", 1, "09:00", "10:00"),
        visit("B", 1, "09:00", "10:00"),
        visit("C", 1, "11:00", "12:00"),
        visit("D", 2, "09:00", "10:00"),
        days=2,
    )
    v = run_constraint(LogicalConsistency, p)
    assert v.state is V
    # D is alone on day 2 and can clash with nothing: not judged, not counted.
    assert states_of(v) == {0: V, 1: V, 2: S}


class _Minutes(Provider):
    version = "minutes@test"

    def __init__(self, table: Mapping[str, int]) -> None:
        self._table = dict(table)

    def lookup(self, entity: str, field: str) -> ProviderValue | NoDataType:
        if entity not in self._table:
            return NoData
        return ProviderValue(value=self._table[entity], source="t", version=self.version)


def test_a_transit_leg_marks_both_of_its_endpoints() -> None:
    p = plan_of(
        visit("A", 1, "09:00", "10:00"),
        visit("B", 1, "10:10", "11:00"),
        visit("C", 1, "12:00", "13:00"),
        visit("D", 1, "13:30", "14:00"),
    )
    routing = _Minutes({"A->B": 30, "B->C": 20})  # C->D unknown
    v = run_constraint(TransitFeasibility, p, {"routing": routing})
    assert v.state is V
    # A->B too short: A and B violated. B->C fine. C->D unknown: C, D doubtful.
    assert states_of(v) == {0: V, 1: V, 2: U, 3: U}


def test_no_provider_makes_every_activity_undecidable_at_element_level() -> None:
    p = plan_of(visit("A", 1, "09:00", "10:00"), visit("B", 1, "11:00", "12:00"))
    for cls in (OpeningHours, TransitFeasibility):
        v = run_constraint(cls, p, {})
        assert v.state is U
        assert states_of(v) == {0: U, 1: U}


# --------------------------------------------------------------------------
# aggregation: what is left out is named, never dropped
# --------------------------------------------------------------------------


def test_element_aggregation_names_every_verdict_it_could_not_count() -> None:
    p = Plan(
        days=1,
        budget=Money(amount=Decimal("100")),
        activities=[
            Activity(poi_name="A", day=1, start=time(9), end=time(10), cost=Money(amount=Decimal("10"))),
            Activity(poi_name="B", day=1, start=time(11), end=time(12), cost=Money(amount=Decimal("10"))),
        ],
    )
    verdicts = verify_all(
        p,
        {},
        [registry()["budget_total"], TemporalConsistency],
        expected=["not_installed"],
    )
    elem = aggregate_elements(Report(plan_id="p", verdicts=verdicts))
    assert elem.counted == ["temporal_consistency"]
    assert elem.not_counted == ["budget_total (SATISFIED)", "not_installed (UNDECIDABLE)"]
    assert (elem.satisfied, elem.violated, elem.undecidable) == (2, 0, 0)


def test_element_rates_are_nan_not_zero_when_nothing_was_counted() -> None:
    elem = aggregate_elements(Report(plan_id="empty"))
    assert math.isnan(elem.strict) and math.isnan(elem.lenient) and math.isnan(elem.scoped)
    assert elem.not_counted == []


def test_cli_json_reports_the_element_level_beside_the_constraint_level(
    capsys: pytest.CaptureFixture[str],
) -> None:
    sample = str(Path(__file__).parent / "fixtures" / "ct_sample.json")
    cli.main(["verify", sample, "--format", "json"])
    out: dict[str, Any] = json.loads(capsys.readouterr().out)
    elem = out["element_aggregation"]
    assert elem["unit"] == "one (constraint, activity) judgement"
    assert {"satisfied", "violated", "undecidable", "strict", "lenient", "scoped"} <= elem.keys()
    assert isinstance(elem["not_counted"], list)


def test_cli_text_reports_the_element_level(capsys: pytest.CaptureFixture[str]) -> None:
    sample = str(Path(__file__).parent / "fixtures" / "ct_sample.json")
    cli.main(["verify", sample])
    out = capsys.readouterr().out
    assert "element level" in out
    assert "not counted" in out

