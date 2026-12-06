"""The CP-SAT model: every requirement behind a literal, unknowns excluded.

Two kinds of test live here. The structural ones read the model (labels,
domains, exclusions). The behavioural ones solve it with the small helper
below and hand the result to the *kernel*, because the model is an encoding of
what ``temporal_consistency`` and ``budget_total`` check and the only honest
test of an encoding is the thing it encodes. Task 5 does the same through
``repair()``; doing it here as well means a drifting encoding is caught in the
task that wrote it.

Instances stay at n <= 8 throughout: n=20 takes ~0.3 s and n=40 does not
finish, and a suite built on large instances is unusable.
"""

from __future__ import annotations

from datetime import time
from decimal import Decimal
from typing import Any

import pytest
from hypothesis import HealthCheck, assume, given, settings
from ortools.sat.python import cp_model

from tests.strategies import any_plan, feasible_plan
from tripverify.constraints.base import verify_all
from tripverify.models import Activity, Money, Plan
from tripverify.repair.model import RepairModel, build
from tripverify.repair.weights import EditWeights
from tripverify.verdict import VerdictState

_MODELLED = ("temporal_consistency", "budget_total")


def _t(hhmm: str) -> time:
    h, m = hhmm.split(":")
    return time(int(h), int(m))


def _act(
    name: str,
    day: int,
    start: str | None,
    end: str | None,
    cost: Money | None = None,
) -> Activity:
    return Activity(
        poi_name=name,
        day=day,
        start=_t(start) if start else None,
        end=_t(end) if end else None,
        cost=cost,
    )


def _cny(amount: str) -> Money:
    return Money(amount=Decimal(amount), currency="CNY")


def _plan(*activities: Activity, days: int = 1, budget: Money | None = None) -> Plan:
    return Plan(days=days, activities=list(activities), budget=budget)


def _overlapping_plan() -> Plan:
    return _plan(
        _act("Gulangyu Islet", 1, "09:00", "11:00"),
        _act("Nanputuo Temple", 1, "10:30", "12:00"),
    )


# -- a minimal solver harness -------------------------------------------------


def _solve(
    rm: RepairModel, *, explain: bool = False, minimise: bool = True
) -> tuple[cp_model.CpSolver, Any]:
    """Assume the requirements (plus the keeps, to explain), then solve."""
    rm.model.add_assumptions(
        rm.explanation_assumptions if explain else rm.assumptions
    )
    if minimise:
        rm.model.minimize(sum(var * w for var, w in rm.penalties))
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.random_seed = 0
    solver.parameters.max_time_in_seconds = 20.0
    return solver, solver.solve(rm.model)


def _apply(plan: Plan, rm: RepairModel, solver: cp_model.CpSolver) -> Plan:
    """The plan the solution describes: dropped removed, shifted/moved rewritten."""
    activities = list(plan.activities)
    removed: set[int] = set()
    for k, index in enumerate(rm.activity_indices):
        if solver.boolean_value(rm.dropped[k]):
            removed.add(index)
            continue
        start = solver.value(rm.starts[k])
        day = next(d for d, lit in rm.day_literals[k].items() if solver.boolean_value(lit))
        end = (start + rm.durations[k]) % 1440
        activities[index] = activities[index].model_copy(
            update={
                "day": day,
                "start": time(start // 60, start % 60),
                "end": time(end // 60, end % 60),
            }
        )
    return Plan(
        days=plan.days,
        budget=plan.budget,
        activities=[a for i, a in enumerate(activities) if i not in removed],
    )


def _states(plan: Plan) -> dict[str, VerdictState]:
    return {v.constraint_id: v.state for v in verify_all(plan)}


def _repaired(plan: Plan) -> tuple[Plan, float]:
    rm = build(plan, EditWeights())
    solver, status = _solve(rm)
    assert status == cp_model.OPTIMAL, solver.status_name(status)
    return _apply(plan, rm, solver), solver.objective_value


def _domain(rm: RepairModel, var: cp_model.IntVar) -> list[int]:
    flat = list(rm.model.proto.variables[var.index].domain)
    values: list[int] = []
    for lo, hi in zip(flat[0::2], flat[1::2], strict=True):
        values.extend(range(lo, hi + 1))
    return values


# -- Task 2's listed tests -----------------------------------------------------


def test_every_requirement_sits_behind_an_assumption_literal() -> None:
    # The empty-core trap, measured: a requirement enforced unconditionally
    # makes the model infeasible without reference to any assumption, and
    # sufficient_assumptions_for_infeasibility() then returns nothing at all.
    m = build(_overlapping_plan(), EditWeights())
    assert m.assumptions, "no assumptions means no explanation is possible"
    assert all(i in m.labels for i in (a.index for a in m.assumptions))
    assert all(i in m.labels for i in (a.index for a in m.keeps))


def test_an_activity_without_a_start_is_excluded_not_invented() -> None:
    plan = _plan(Activity(poi_name="X", day=1, start=None, end=None))
    m = build(plan, EditWeights())
    assert [e.field for e in m.exclusions] == ["start"]
    assert "unknown" in m.exclusions[0].reason.lower()


def test_an_excluded_activity_gets_no_interval() -> None:
    plan = _plan(
        _act("Timed", 1, "09:00", "10:00"),
        Activity(poi_name="Timeless", day=1),
    )
    m = build(plan, EditWeights())
    assert len(m.starts) == 1, "only the timed activity is placed"
    assert m.activity_indices == [0]


def test_an_activity_without_a_cost_excludes_the_budget_constraint() -> None:
    plan = _plan(
        _act("A", 1, "09:00", "10:00", _cny("100")),
        _act("B", 1, "11:00", "12:00"),
        budget=_cny("300"),
    )
    m = build(plan, EditWeights())
    assert [(e.activity_index, e.field) for e in m.exclusions] == [(1, "cost")]


def test_a_plan_with_all_prices_known_constrains_the_budget() -> None:
    plan = _plan(
        _act("A", 1, "09:00", "10:00", _cny("200")),
        _act("B", 1, "11:00", "12:00", _cny("200")),
        budget=_cny("300"),
    )
    m = build(plan, EditWeights())
    assert not m.exclusions
    assert any("budget" in m.labels[a.index] for a in m.assumptions)


def test_start_times_are_quantised_to_the_grid() -> None:
    plan = _plan(_act("A", 1, "09:00", "10:00"), _act("B", 1, "13:00", "14:00"))
    m = build(plan, EditWeights(grid_minutes=15))
    for start in m.starts:
        values = _domain(m, start)
        assert all(v % 15 == 0 for v in values)
        assert 0 in values and 1425 in values and 1439 not in values
    # ...and the solver can only ever return such a value:
    solver, status = _solve(m, minimise=False)
    assert status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    assert all(solver.value(s) % 15 == 0 for s in m.starts)


def test_day_literals_cover_every_day_of_the_plan() -> None:
    plan = _plan(
        _act("A", 1, "09:00", "10:00"),
        _act("B", 2, "09:00", "10:00"),
        days=3,
    )
    m = build(plan, EditWeights())
    assert all(set(d) == {1, 2, 3} for d in m.day_literals)


def test_day_literals_include_the_original_day_even_when_out_of_range() -> None:
    # Plan(days=2) accepts an activity on day 7, and the kernel does not call
    # that a violation. If the model could not keep the activity where it is
    # at zero cost, it would invent an edit for a plan that verifies clean.
    plan = _plan(_act("A", 7, "09:00", "10:00"), days=2)
    m = build(plan, EditWeights())
    assert 7 in m.day_literals[0]
    assert {1, 2} <= set(m.day_literals[0])
    assert _states(plan)["temporal_consistency"] is VerdictState.SATISFIED
    _, cost = _repaired(plan)
    assert cost == 0


def test_zero_activities_builds_a_trivially_feasible_model() -> None:
    m = build(Plan(days=1, activities=[]), EditWeights())
    assert m.starts == [] and m.exclusions == []
    solver, status = _solve(m)
    assert status == cp_model.OPTIMAL


# -- the assumption discipline, made observable --------------------------------


def _six_six_hour_stops(days: int) -> Plan:
    # 6 x 6h cannot fit in the 1800 minutes a one-day plan can reach (a window
    # may start by 23:59 and run into the next day, no further).
    return _plan(*(_act(f"Hike {i}", 1, "06:00", "12:00") for i in range(6)), days=days)


def test_the_domains_alone_never_contradict_each_other() -> None:
    # No assumptions at all: satisfiable, however broken the plan. If this
    # failed, infeasibility would be reported with an empty core.
    rm = build(_six_six_hour_stops(days=1), EditWeights())
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    assert solver.solve(rm.model) in (cp_model.OPTIMAL, cp_model.FEASIBLE)


def test_an_unplaceable_set_of_activities_yields_a_labelled_non_empty_core() -> None:
    rm = build(_six_six_hour_stops(days=1), EditWeights())
    solver, status = _solve(rm, explain=True, minimise=False)
    assert status == cp_model.INFEASIBLE
    core = solver.sufficient_assumptions_for_infeasibility()
    assert core, "the empty-core trap: infeasible, and nothing to blame"
    assert all(i in rm.labels for i in core)
    texts = [rm.labels[i] for i in core]
    assert any("must stay in the plan" in t for t in texts)
    assert any("must not overlap" in t for t in texts)
    assert all(" " in t for t in texts)


def test_the_same_stops_fit_when_a_second_day_exists() -> None:
    rm = build(_six_six_hour_stops(days=2), EditWeights())
    _, status = _solve(rm, explain=True, minimise=False)
    assert status in (cp_model.OPTIMAL, cp_model.FEASIBLE)


def test_without_the_keeps_the_model_can_always_drop_its_way_out() -> None:
    plan = _six_six_hour_stops(days=1)
    repaired, cost = _repaired(plan)
    assert len(repaired.activities) < 6 and cost > 0
    assert _states(repaired)["temporal_consistency"] is not VerdictState.VIOLATED


def test_labels_name_the_activity_and_survive_duplicate_names() -> None:
    plan = _plan(
        _act("Zhongshan Road", 1, "09:00", "10:00"),
        _act("Zhongshan Road", 1, "20:00", "21:00"),
    )
    m = build(plan, EditWeights())
    texts = sorted(m.labels[a.index] for a in m.assumptions)
    assert len(set(texts)) == len(texts), "two visits must not share a label"
    assert all("Zhongshan Road" in t for t in texts)


def test_dropped_is_the_negation_of_keep_and_no_day_is_chosen_when_dropped() -> None:
    plan = _plan(_act("A", 1, "09:00", "10:00"), days=2)
    m = build(plan, EditWeights())
    m.model.add(m.dropped[0] == 1)
    solver, status = _solve(m)
    assert status == cp_model.OPTIMAL
    assert not solver.boolean_value(m.keeps[0])
    assert not any(solver.boolean_value(lit) for lit in m.day_literals[0].values())
    assert solver.value(m.shifts[0]) == 0, "a dropped activity is not also shifted"


# -- what the kernel checks, as the model must encode it ----------------------


def test_the_original_start_is_reachable_even_when_it_is_off_the_grid() -> None:
    # 10:07 is not a multiple of 15. If it were unreachable, a plan the
    # verifier calls clean would be "repaired" by a seven-minute shift.
    plan = _plan(_act("A", 1, "10:07", "11:00"))
    m = build(plan, EditWeights(grid_minutes=15))
    assert 607 in _domain(m, m.starts[0])
    assert _states(plan)["temporal_consistency"] is VerdictState.SATISFIED
    _, cost = _repaired(plan)
    assert cost == 0


def test_a_start_of_none_with_a_known_end_is_excluded_as_the_end_case() -> None:
    plan = _plan(Activity(poi_name="X", day=1, start=_t("09:00"), end=None))
    m = build(plan, EditWeights())
    assert [e.field for e in m.exclusions] == ["end"]
    assert m.starts == []


def test_an_excluded_activity_is_ignored_by_overlaps_as_the_kernel_ignores_it() -> None:
    plan = _plan(
        _act("Timed", 1, "09:00", "10:00"),
        Activity(poi_name="Timeless", day=1),
    )
    assert _states(plan)["temporal_consistency"] is VerdictState.UNDECIDABLE
    repaired, cost = _repaired(plan)
    assert cost == 0 and len(repaired.activities) == 2


def test_touching_windows_are_not_an_overlap() -> None:
    plan = _plan(_act("A", 1, "09:00", "11:00"), _act("B", 1, "11:00", "13:00"))
    repaired, cost = _repaired(plan)
    assert cost == 0 and repaired == plan


def test_a_one_minute_overlap_is_not_free() -> None:
    plan = _plan(_act("A", 1, "09:00", "11:00"), _act("B", 1, "10:59", "13:00"))
    repaired, cost = _repaired(plan)
    assert cost > 0
    assert _states(repaired)["temporal_consistency"] is VerdictState.SATISFIED


def test_a_cross_midnight_window_collides_with_the_next_days_early_activity() -> None:
    # Per-day bucketing would miss this; the kernel does not, so neither may we.
    plan = _plan(
        _act("Night market", 1, "22:00", "01:00"),
        _act("Early ferry", 2, "00:30", "02:00"),
        days=2,
    )
    assert _states(plan)["temporal_consistency"] is VerdictState.VIOLATED
    repaired, cost = _repaired(plan)
    assert cost > 0
    assert _states(repaired)["temporal_consistency"] is VerdictState.SATISFIED


def test_a_malformed_window_can_only_be_dropped_and_the_core_says_so() -> None:
    # 22:00-14:00 is a 16 h wrap, above the 8 h ceiling: the kernel calls it
    # VIOLATED, and no shift or day change alters a duration.
    plan = _plan(_act("Typo", 1, "22:00", "14:00"), _act("Fine", 1, "09:00", "10:00"))
    assert _states(plan)["temporal_consistency"] is VerdictState.VIOLATED

    repaired, cost = _repaired(plan)
    assert [a.poi_name for a in repaired.activities] == ["Fine"]
    assert cost == EditWeights().drop_activity

    rm = build(plan, EditWeights())
    solver, status = _solve(rm, explain=True, minimise=False)
    assert status == cp_model.INFEASIBLE
    texts = {rm.labels[i] for i in solver.sufficient_assumptions_for_infeasibility()}
    assert any("Typo" in t and "possible time window" in t for t in texts)
    assert any("Typo" in t and "must stay" in t for t in texts)
    assert not any("Fine" in t for t in texts), "the core must not blame the innocent"


def test_a_zero_length_window_is_malformed_too() -> None:
    plan = _plan(_act("Blink", 1, "09:00", "09:00"))
    assert _states(plan)["temporal_consistency"] is VerdictState.VIOLATED
    repaired, _ = _repaired(plan)
    assert repaired.activities == []


def test_a_long_window_cannot_be_pushed_past_midnight() -> None:
    # 10 h = 600 min. Moved to start after 13:59 it would end past midnight,
    # which the kernel reads as a 10 h wrap and calls malformed.
    plan = _plan(_act("Long walk", 1, "09:00", "19:00"))
    m = build(plan, EditWeights())
    latest = max(_domain(m, m.starts[0]))
    assert 1439 - 600 - 15 < latest <= 1439 - 600
    # whereas an 8 h window may cross midnight:
    short = _plan(_act("Night", 1, "09:00", "17:00"))
    ms = build(short, EditWeights())
    assert 1439 - 15 < max(_domain(ms, ms.starts[0])) <= 1439


def test_a_drop_costs_nothing_extra_in_shift_and_day_terms() -> None:
    plan = _plan(_act("A", 1, "09:00", "10:00"), days=2)
    m = build(plan, EditWeights())
    weights = {id(v): w for v, w in m.penalties}
    assert weights[id(m.dropped[0])] == EditWeights().drop_activity
    assert weights[id(m.shifts[0])] == EditWeights().shift_per_minute
    assert weights[id(m.day_literals[0][2])] == EditWeights().change_day
    assert id(m.day_literals[0][1]) not in weights, "the original day is free"


# -- budget, as the kernel judges it ------------------------------------------


def test_no_budget_means_no_budget_requirement_and_no_cost_exclusions() -> None:
    plan = _plan(_act("A", 1, "09:00", "10:00"))  # no cost, no budget
    m = build(plan, EditWeights())
    assert m.exclusions == []
    assert not any("budget" in m.labels[a.index] for a in m.assumptions)


def test_a_known_overspend_costs_a_drop() -> None:
    plan = _plan(
        _act("A", 1, "09:00", "10:00", _cny("200")),
        _act("B", 1, "11:00", "12:00", _cny("200")),
        budget=_cny("300"),
    )
    assert _states(plan)["budget_total"] is VerdictState.VIOLATED
    repaired, cost = _repaired(plan)
    assert cost == EditWeights().drop_activity
    assert len(repaired.activities) == 1
    assert _states(repaired)["budget_total"] is VerdictState.SATISFIED


def test_a_missing_price_does_not_stop_the_known_subtotal_being_held_to_the_budget() -> None:
    # The kernel says VIOLATED here although one price is missing: costs are
    # non-negative, so 400 already exceeds 300. A model that ignored the
    # budget whenever a price was missing would return a "repair" that still
    # fails verification.
    plan = _plan(
        _act("A", 1, "09:00", "10:00", _cny("400")),
        _act("B", 1, "11:00", "12:00"),
        budget=_cny("300"),
    )
    assert _states(plan)["budget_total"] is VerdictState.VIOLATED
    m = build(plan, EditWeights())
    assert [(e.activity_index, e.field) for e in m.exclusions] == [(1, "cost")]
    repaired, _ = _repaired(plan)
    assert _states(repaired)["budget_total"] is not VerdictState.VIOLATED
    assert [a.poi_name for a in repaired.activities] == ["B"]


def test_a_missing_price_is_never_assumed_to_be_zero() -> None:
    # Known subtotal 100 <= 300 and one price missing: UNDECIDABLE in the
    # kernel. Nothing is edited, and the gap is reported rather than priced.
    plan = _plan(
        _act("A", 1, "09:00", "10:00", _cny("100")),
        _act("B", 1, "11:00", "12:00"),
        budget=_cny("300"),
    )
    repaired, cost = _repaired(plan)
    assert cost == 0 and repaired == plan
    assert _states(repaired)["budget_total"] is VerdictState.UNDECIDABLE


def test_an_untimed_activitys_price_still_counts_towards_the_total() -> None:
    # It cannot be placed, so it cannot be moved or dropped, but the kernel
    # sums its cost. 250 + 100 > 300 and only the timed one can give.
    plan = _plan(
        _act("Timed", 1, "09:00", "10:00", _cny("100")),
        Activity(poi_name="Untimed", day=1, cost=_cny("250")),
        budget=_cny("300"),
    )
    assert _states(plan)["budget_total"] is VerdictState.VIOLATED
    repaired, _ = _repaired(plan)
    assert [a.poi_name for a in repaired.activities] == ["Untimed"]
    assert _states(repaired)["budget_total"] is VerdictState.SATISFIED


def test_an_unfixable_budget_is_explained_by_the_budget_alone() -> None:
    plan = _plan(
        _act("Timed", 1, "09:00", "10:00"),
        Activity(poi_name="Untimed", day=1, cost=_cny("400")),
        budget=_cny("300"),
    )
    rm = build(plan, EditWeights())
    solver, status = _solve(rm, explain=True, minimise=False)
    assert status == cp_model.INFEASIBLE
    core = solver.sufficient_assumptions_for_infeasibility()
    assert [rm.labels[i] for i in core] == [
        "The total cost must stay within the budget of 300 CNY"
    ]


def test_a_foreign_currency_is_reported_and_not_converted() -> None:
    # The kernel answers ERROR (no exchange rate), not VIOLATED, so there is
    # nothing for a repair to hold to the budget while the activity stays.
    usd = Money(amount=Decimal("999"), currency="USD")
    plan = _plan(
        _act("A", 1, "09:00", "10:00", _cny("200")),
        _act("B", 1, "11:00", "12:00", usd),
        budget=_cny("100"),
    )
    assert _states(plan)["budget_total"] is VerdictState.ERROR
    m = build(plan, EditWeights())
    assert [(e.activity_index, e.field) for e in m.exclusions] == [(1, "cost")]
    assert "USD" in m.exclusions[0].reason
    repaired, cost = _repaired(plan)
    assert _states(repaired)["budget_total"] is not VerdictState.VIOLATED
    assert cost == 0, "dropping A would be an edit the kernel did not ask for"


def test_decimal_costs_are_compared_exactly() -> None:
    # 0.1 + 0.2 == 0.3 in Decimal, as the kernel sees it; a float model would
    # have invented an edit here.
    plan = _plan(
        _act("A", 1, "09:00", "10:00", _cny("0.1")),
        _act("B", 1, "11:00", "12:00", _cny("0.2")),
        budget=_cny("0.3"),
    )
    assert _states(plan)["budget_total"] is VerdictState.SATISFIED
    repaired, cost = _repaired(plan)
    assert cost == 0 and repaired == plan


def test_costs_too_wide_to_encode_are_reported_not_truncated() -> None:
    huge = _cny("1" + "0" * 40)
    plan = _plan(_act("A", 1, "09:00", "10:00", huge), budget=_cny("300"))
    m = build(plan, EditWeights())
    assert [e.field for e in m.exclusions] == ["cost"]
    assert "exactly" in m.exclusions[0].reason


def test_a_non_finite_budget_is_reported_against_every_activity() -> None:
    plan = _plan(
        _act("A", 1, "09:00", "10:00", _cny("1")),
        _act("B", 1, "11:00", "12:00", _cny("1")),
        # Money validates finiteness, so only a constructed-unvalidated value
        # can get here; the model still must not trust it.
        budget=Money.model_construct(amount=Decimal("Infinity"), currency="CNY"),
    )
    m = build(plan, EditWeights())
    assert [(e.activity_index, e.field) for e in m.exclusions] == [(0, "cost"), (1, "cost")]


# -- the encoding against the kernel, over generated plans --------------------

_PROP = settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)


@_PROP
@given(plan=feasible_plan())
def test_a_plan_the_kernel_accepts_costs_nothing_to_keep(plan: Plan) -> None:
    # Review Focus 1 at the model level: zero cost, and the plan unchanged.
    repaired, cost = _repaired(plan)
    assert cost == 0
    assert [a.poi_name for a in repaired.activities] == [a.poi_name for a in plan.activities]
    for before, after in zip(plan.activities, repaired.activities, strict=True):
        assert (before.day, before.start, before.end) == (after.day, after.start, after.end)


@_PROP
@given(plan=any_plan())
def test_the_models_optimum_is_never_violated_in_what_it_models(plan: Plan) -> None:
    rm = build(plan, EditWeights())
    solver, status = _solve(rm)
    # An untimed activity priced above the budget cannot be repaired by
    # anything; that is infeasible by design and is Task 4's business.
    assume(status == cp_model.OPTIMAL)
    states = _states(_apply(plan, rm, solver))
    for cid in _MODELLED:
        assert states[cid] is not VerdictState.VIOLATED, (cid, plan)


@pytest.mark.parametrize("grid", [1, 5, 15, 60])
def test_every_grid_keeps_the_original_reachable(grid: int) -> None:
    plan = _plan(_act("A", 1, "10:07", "11:00"))
    m = build(plan, EditWeights(grid_minutes=grid))
    assert 607 in _domain(m, m.starts[0])
    assert all(v % grid == 0 or v == 607 for v in _domain(m, m.starts[0]))


# -- cost accounting and index alignment ---------------------------------------


def test_a_drop_costs_exactly_drop_activity_and_nothing_else() -> None:
    # The phantom charge: if the day penalty were placed on "original day
    # literal is false", a dropped activity (every day literal false) would pay
    # change_day on top of drop_activity, inflating total_cost past the sum of
    # its edits and making drops look dearer than they are. Only an exact
    # number can see that, so the number is pinned. Several days make the
    # phantom charge possible; a malformed window makes the drop forced.
    plan = _plan(_act("Typo", 2, "22:00", "14:00"), days=4)
    weights = EditWeights()
    rm = build(plan, weights)
    solver, status = _solve(rm)
    assert status == cp_model.OPTIMAL
    assert solver.boolean_value(rm.dropped[0])
    assert solver.objective_value == weights.drop_activity
    # ...and the shift term is zero because the model says so (start is pinned
    # to the original while dropped), not because the minimiser happened to.
    assert solver.value(rm.shifts[0]) == 0
    assert solver.value(rm.starts[0]) == 22 * 60


def test_a_dropped_activitys_start_is_pinned_even_without_an_objective() -> None:
    plan = _plan(_act("A", 1, "09:07", "10:00"))
    rm = build(plan, EditWeights())
    rm.model.add(rm.dropped[0] == 1)
    solver, status = _solve(rm, minimise=False)
    assert status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    assert solver.value(rm.starts[0]) == 9 * 60 + 7


def test_modelled_activities_are_mapped_back_when_an_excluded_one_is_in_the_middle() -> None:
    # [timed, timeless, timed]: every list is indexed by *modelled* activity,
    # so the second timed activity is entry 1 but plan.activities[2]. A
    # positional zip against the plan would attribute its edits to the
    # timeless one. An excluded activity gets no start, no day literals, no
    # keep/drop literal and no penalty at all, so all the lists stay parallel.
    plan = _plan(
        _act("First", 1, "09:00", "10:00"),
        Activity(poi_name="Middle", day=1),
        _act("Last", 1, "11:00", "12:00"),
    )
    rm = build(plan, EditWeights())
    assert rm.activity_indices == [0, 2]
    for parallel in (
        rm.starts, rm.day_literals, rm.dropped, rm.keeps, rm.shifts, rm.durations
    ):
        assert len(parallel) == 2
    assert [rm.labels[k.index] for k in rm.keeps] == [
        "First [#0] must stay in the plan",
        "Last [#2] must stay in the plan",
    ]
    assert [(e.activity_index, e.poi_name) for e in rm.exclusions] == [(1, "Middle")]
    assert not any("Middle" in t for t in rm.labels.values())
