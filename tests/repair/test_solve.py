"""``repair()``: determinism, tie-breaking, the time limit, honest reporting.

The instances stay at n <= 8 (n=20 takes ~0.3 s, n=40 does not finish). The one
exception is the timeout test, which needs an instance the solver cannot finish
and says so by passing a short ``max_seconds``.

The tests that matter most here are the ones a plausible-looking wrong
implementation passes:

* the *excluded activity in the middle* tests, because a positional zip of
  ``starts`` against ``plan.activities`` is right whenever the activity with
  unknown times is last, and the output ("shift Nanputuo Temple") reads as a
  perfectly reasonable repair when it blames the wrong stop;
* the tie-break tests, which pin *which* of several equal-cost repairs comes
  back, not merely that one does.
"""

from __future__ import annotations

from datetime import time
from decimal import Decimal
from typing import Any

import ortools
import pytest
from hypothesis import HealthCheck, given, settings
from ortools.sat.python import cp_model

from tests.strategies import any_plan, feasible_plan
from tripverify.constraints.base import verify_all
from tripverify.models import Activity, Money, Plan
from tripverify.repair import solve as solve_module
from tripverify.repair.edits import EditKind, RepairResult
from tripverify.repair.solve import repair
from tripverify.repair.weights import EditWeights
from tripverify.verdict import VerdictState

# -- fixtures -----------------------------------------------------------------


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


def _feasible_plan() -> Plan:
    return _plan(
        _act("Zengcuoan", 1, "08:00", "09:30", _cny("30")),
        _act("Gulangyu Islet", 1, "10:00", "14:00", _cny("100")),
        _act("Nanputuo Temple", 2, "09:00", "11:00", _cny("0")),
        days=2,
        budget=_cny("500"),
    )


def _two_activities_overlapping_by_30_minutes() -> Plan:
    return _plan(
        _act("Gulangyu Islet", 1, "09:00", "11:00"),
        _act("Nanputuo Temple", 1, "10:30", "12:00"),
    )


def _plan_where_shifting_costs_300_minutes() -> Plan:
    # B sits inside a 12-hour A. A is too long to move far (a 12 h window can
    # start no later than 11:59 without being re-read as malformed), so the
    # cheapest shift is B to 07:00: 300 minutes, which is more than a drop
    # (240). One day only, so there is no 120-minute day change either.
    return _plan(
        _act("Long Island Tour", 1, "08:00", "20:00"),
        _act("Nanputuo Temple", 1, "12:00", "13:00"),
    )


def _pathological_plan(n: int) -> Plan:
    # Every activity wants the same two-hour slot. Dropping all but one is
    # feasible; proving how few must go is the hard part.
    return Plan(
        days=1,
        activities=[
            Activity(poi_name=f"Stop {i}", day=1, start=_t("09:00"), end=_t("11:00"))
            for i in range(n)
        ],
    )


def _symmetric_conflict() -> Plan:
    # Identical windows: moving either one by an hour, earlier or later, costs
    # the same. Four equal-cost repairs, which only a tie-break can choose
    # between.
    return _plan(
        _act("Gulangyu Islet", 1, "10:00", "11:00"),
        _act("Nanputuo Temple", 1, "10:00", "11:00"),
    )


def _times(plan: Plan | None) -> list[tuple[str, int, time | None, time | None]]:
    assert plan is not None
    return [(a.poi_name, a.day, a.start, a.end) for a in plan.activities]


def _kernel(plan: Plan | None) -> dict[str, VerdictState]:
    assert plan is not None
    return {v.constraint_id: v.state for v in verify_all(plan)}


# -- the plan's listed tests -----------------------------------------------------


# Review Focus 1
def test_an_already_feasible_plan_is_returned_unchanged() -> None:
    plan = _feasible_plan()
    r = repair(plan)
    assert r.feasible and r.proven_minimal
    assert r.edits == [] and r.total_cost == 0
    assert r.repaired_plan == plan, "zero-cost ties must break towards the input"


def test_an_unchanged_activity_keeps_sub_minute_precision() -> None:
    # The model reads times to the minute, as the kernel does. An activity the
    # repair did not edit must come back byte-for-byte, not rounded to the
    # minute because it passed through the model.
    plan = _plan(Activity(poi_name="A", day=1, start=time(9, 0, 30), end=time(10, 0, 15)))
    r = repair(plan)
    assert r.repaired_plan == plan


def test_one_overlap_is_fixed_by_the_cheapest_shift() -> None:
    r = repair(_two_activities_overlapping_by_30_minutes())
    assert [e.kind for e in r.edits] == [EditKind.SHIFT_TIME]
    assert r.total_cost == 30  # 30 minutes at weight 1
    assert r.proven_minimal and r.status == "OPTIMAL"


def test_a_drop_is_chosen_only_when_it_is_actually_cheaper() -> None:
    # Shifting would cost 300 and drop_activity is 240, so the drop wins.
    r = repair(_plan_where_shifting_costs_300_minutes())
    assert [e.kind for e in r.edits] == [EditKind.DROP_ACTIVITY]
    assert r.total_cost == EditWeights().drop_activity


def test_the_same_plan_shifts_when_the_drop_is_made_dearer() -> None:
    # The converse: with a drop priced above the 300-minute shift, the shift
    # wins. Together with the test above this shows the choice follows the
    # weights, not a fixed preference for one kind of edit.
    r = repair(
        _plan_where_shifting_costs_300_minutes(),
        weights=EditWeights(drop_activity=1000),
    )
    assert [e.kind for e in r.edits] == [EditKind.SHIFT_TIME]
    assert r.total_cost == 300
    assert r.weights == EditWeights(drop_activity=1000)


# Review Focus 4
def test_a_timeout_is_reported_not_disguised() -> None:
    r = repair(_pathological_plan(n=40), max_seconds=0.5)
    assert r.proven_minimal is False
    assert r.status in {"FEASIBLE", "UNKNOWN"}
    assert r.solve_seconds < 5.0, "the limit must actually bound the solve"


def test_a_feasible_but_unproven_result_never_claims_minimality() -> None:
    # Whatever state the timeout leaves, "feasible" and "proven minimal" are
    # separate claims. Any result that is not OPTIMAL must say it is not proven,
    # whether or not it carries a repair.
    r = repair(_pathological_plan(n=40), max_seconds=0.5)
    assert r.status != "OPTIMAL"
    assert not r.proven_minimal
    if r.feasible:
        assert r.repaired_plan is not None
        assert r.total_cost == sum(e.cost for e in r.edits)


def test_the_same_input_and_seed_give_the_same_repair() -> None:
    plan = _two_activities_overlapping_by_30_minutes()
    a, b = repair(plan, seed=7), repair(plan, seed=7)
    assert a.repaired_plan == b.repaired_plan
    assert a.edits == b.edits


def test_equal_cost_repairs_are_broken_deterministically() -> None:
    # The result must be stable across seeds: a repair that changes with an
    # invisible parameter is not reproducible in any useful sense.
    plan = _symmetric_conflict()
    runs = [repair(plan, seed=s) for s in (0, 1, 2, 3, 99, 12345)]
    first = runs[0]
    for r in runs[1:]:
        assert r.edits == first.edits
        assert r.repaired_plan == first.repaired_plan
    assert first.total_cost == 60


def test_mirrored_ties_do_not_depend_on_the_seed() -> None:
    # Measured: with only cost + "edit later stops", three identical windows
    # returned {B 09:00, C 11:00} for some seeds and {B 11:00, C 09:00} for
    # others. Both edit the same stops at the same cost; only the canonical
    # third stage separates them.
    plan = _plan(
        _act("A", 1, "10:00", "11:00"),
        _act("B", 1, "10:00", "11:00"),
        _act("C", 1, "10:00", "11:00"),
    )
    outcomes = {
        tuple((e.poi_name, e.after) for e in repair(plan, seed=s).edits)
        for s in range(10)
    }
    assert len(outcomes) == 1, outcomes
    assert next(iter(outcomes)) == (("B", "11:00"), ("C", "09:00"))


def test_ties_are_broken_towards_editing_the_later_activity() -> None:
    # Two repairs of equal cost: move the first stop earlier or the second
    # later. A human preference, pinned: leave the start of the itinerary alone.
    r = repair(_two_activities_overlapping_by_30_minutes())
    assert [e.poi_name for e in r.edits] == ["Nanputuo Temple"]
    assert [e.activity_index for e in r.edits] == [1]
    assert (r.edits[0].before, r.edits[0].after) == ("10:30", "11:00")
    plan = r.repaired_plan
    assert plan is not None
    assert plan.activities[0] == _two_activities_overlapping_by_30_minutes().activities[0]


def test_the_tie_break_never_overrides_the_cheapest_repair() -> None:
    # The reason the tie-break is a second solve and not a weighted sum: it may
    # only choose among minimum-cost repairs. "Prefer editing later stops"
    # points at Late here, but Late cannot move (a 12-hour window cannot start
    # after 12:00 without being re-read as malformed, and it ends the day), so
    # its only repair is a 240 drop. The cheapest repair edits Early, by 30.
    plan = _plan(
        _act("Early", 1, "11:30", "12:30"),
        _act("Late", 1, "12:00", "23:59"),
    )
    r = repair(plan)
    assert r.total_cost == 30
    assert [(e.kind, e.poi_name) for e in r.edits] == [(EditKind.SHIFT_TIME, "Early")]
    assert (r.edits[0].before, r.edits[0].after) == ("11:30", "11:00")


# Review Focus 5
@pytest.mark.parametrize(
    "plan",
    [
        _plan(days=1),
        _plan(_act("Gulangyu Islet", 1, "09:00", "11:00")),
        _plan(
            _act("A", 1, "09:00", "11:00"),
            _act("B", 2, "09:00", "11:00"),
            _act("C", 3, "09:00", "11:00"),
            days=3,
        ),
    ],
    ids=["empty", "single", "one-per-day"],
)
def test_degenerate_plans_do_not_raise(plan: Plan) -> None:
    r = repair(plan)
    assert r.feasible and r.edits == []
    assert r.repaired_plan == plan
    assert r.proven_minimal


def test_num_workers_is_one_and_the_seed_is_explicit_on_every_solve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Pinned because parallel CP-SAT is nondeterministic and reproducibility is
    # the project's headline claim. Capture every solve's parameters, including
    # the tie-break solves, which a lazy implementation might build separately.
    seen: list[tuple[int, int]] = []

    class Spy(cp_model.CpSolver):
        def solve(self, *args: Any, **kwargs: Any) -> Any:
            seen.append((self.parameters.num_workers, self.parameters.random_seed))
            return super().solve(*args, **kwargs)

    monkeypatch.setattr(solve_module.cp_model, "CpSolver", Spy)
    r = repair(_two_activities_overlapping_by_30_minutes(), seed=7)
    assert r.feasible
    assert len(seen) == 3, "the cost solve and both tie-break solves"
    assert seen == [(1, 7)] * 3


def test_solve_seconds_is_recorded() -> None:
    assert repair(_feasible_plan()).solve_seconds >= 0.0


# -- beyond the plan: what a caller really hits ----------------------------------


def test_solver_version_is_read_from_ortools_not_hardcoded() -> None:
    assert repair(_feasible_plan()).solver_version == ortools.__version__


def test_the_result_carries_the_weights_it_was_priced_with() -> None:
    weights = EditWeights(shift_per_minute=2)
    r = repair(_two_activities_overlapping_by_30_minutes(), weights=weights)
    assert r.weights == weights
    assert r.total_cost == 60


def test_the_default_weights_are_used_when_none_are_given() -> None:
    assert repair(_feasible_plan()).weights == EditWeights()


def test_a_day_change_is_reported_as_one_edit_with_readable_states() -> None:
    # 3 hours of overlap: shifting costs 180, moving B to day 2 costs 120.
    plan = _plan(
        _act("Gulangyu Islet", 1, "09:00", "12:00"),
        _act("Nanputuo Temple", 1, "09:00", "12:00"),
        days=2,
    )
    r = repair(plan)
    assert [e.kind for e in r.edits] == [EditKind.CHANGE_DAY]
    edit = r.edits[0]
    assert (edit.activity_index, edit.poi_name) == (1, "Nanputuo Temple")
    assert (edit.before, edit.after) == ("day 1", "day 2")
    assert edit.cost == EditWeights().change_day == r.total_cost
    assert r.repaired_plan is not None
    moved = r.repaired_plan.activities[1]
    assert (moved.day, moved.start, moved.end) == (2, _t("09:00"), _t("12:00"))


def test_a_drop_removes_the_activity_and_costs_the_drop_weight() -> None:
    r = repair(_plan_where_shifting_costs_300_minutes())
    edit = r.edits[0]
    # A tie between dropping either stop; the later one goes.
    assert (edit.activity_index, edit.poi_name) == (1, "Nanputuo Temple")
    # A drop describes the activity as it stood; there is no "after".
    assert (edit.before, edit.after) == ("day 1 12:00-13:00", None)
    assert r.repaired_plan is not None
    assert [a.poi_name for a in r.repaired_plan.activities] == ["Long Island Tour"]


def test_the_budget_can_force_a_drop() -> None:
    plan = _plan(
        _act("Gulangyu Islet", 1, "09:00", "11:00", _cny("80")),
        _act("Nanputuo Temple", 1, "12:00", "14:00", _cny("80")),
        budget=_cny("100"),
    )
    r = repair(plan)
    assert [e.kind for e in r.edits] == [EditKind.DROP_ACTIVITY]
    assert r.edits[0].poi_name == "Nanputuo Temple"
    assert r.repaired_plan is not None
    assert _kernel(r.repaired_plan)["budget_total"] is VerdictState.SATISFIED


# The index-attribution tests. These are the ones a positional zip fails.


def test_an_edit_is_attributed_to_the_right_poi_when_an_untimed_activity_is_in_the_middle() -> None:
    # modelled: [Gulangyu (0), Nanputuo (2)]. starts[1] belongs to activities[2].
    plan = _plan(
        _act("Gulangyu Islet", 1, "09:00", "11:00"),
        _act("Hongcun Market", 1, None, None),
        _act("Nanputuo Temple", 1, "10:30", "12:00"),
    )
    r = repair(plan)
    assert [e.kind for e in r.edits] == [EditKind.SHIFT_TIME]
    edit = r.edits[0]
    assert edit.poi_name == "Nanputuo Temple", "blamed the wrong stop"
    assert edit.activity_index == 2
    assert (edit.before, edit.after) == ("10:30", "11:00")
    # ...and the repaired plan moved that activity, not its neighbour.
    repaired = r.repaired_plan
    assert repaired is not None
    assert repaired.activities[1] == plan.activities[1], "the untimed stop is untouched"
    assert repaired.activities[2].start == _t("11:00")
    assert repaired.activities[0] == plan.activities[0]
    # It is reported as excluded, with the right index.
    assert [(x.activity_index, x.poi_name, x.field) for x in r.exclusions] == [
        (1, "Hongcun Market", "start")
    ]


def test_an_edit_is_attributed_correctly_when_the_untimed_activity_comes_first() -> None:
    plan = _plan(
        _act("Hongcun Market", 1, None, None),
        _act("Gulangyu Islet", 1, "09:00", "11:00"),
        _act("Nanputuo Temple", 1, "10:30", "12:00"),
    )
    r = repair(plan)
    assert [(e.activity_index, e.poi_name) for e in r.edits] == [(2, "Nanputuo Temple")]
    assert r.repaired_plan is not None
    assert r.repaired_plan.activities[0] == plan.activities[0]


def test_a_drop_is_attributed_correctly_across_an_untimed_activity() -> None:
    plan = _plan(
        _act("Long Island Tour", 1, "08:00", "20:00"),
        _act("Hongcun Market", 1, None, None),
        _act("Nanputuo Temple", 1, "12:00", "13:00"),
    )
    r = repair(plan)
    assert [(e.kind, e.activity_index, e.poi_name) for e in r.edits] == [
        (EditKind.DROP_ACTIVITY, 2, "Nanputuo Temple")
    ]
    assert r.repaired_plan is not None
    assert [a.poi_name for a in r.repaired_plan.activities] == [
        "Long Island Tour",
        "Hongcun Market",
    ]


def test_every_edit_names_the_activity_at_its_own_index() -> None:
    # Whatever the repair, edit.poi_name must be plan.activities[index]'s name.
    plan = _plan(
        _act("A", 1, "09:00", "11:00"),
        _act("X", 1, None, "10:00"),
        _act("B", 1, "09:30", "11:30"),
        _act("Y", 1, "10:00", None),
        _act("C", 1, "10:00", "12:00"),
        days=1,
    )
    r = repair(plan)
    assert r.feasible and r.edits
    for edit in r.edits:
        assert edit.poi_name == plan.activities[edit.activity_index].poi_name
        assert plan.activities[edit.activity_index].start is not None
        assert plan.activities[edit.activity_index].end is not None


# Exclusions, infeasibility, and the result's own consistency.


def test_exclusions_from_the_model_are_carried_into_the_result() -> None:
    plan = _plan(
        _act("Gulangyu Islet", 1, "09:00", "11:00", _cny("50")),
        _act("Nanputuo Temple", 1, "12:00", "13:00"),
        budget=_cny("500"),
    )
    r = repair(plan)
    assert [(x.activity_index, x.field) for x in r.exclusions] == [(1, "cost")]


def test_an_unrepairable_plan_is_reported_infeasible_not_returned_as_a_plan() -> None:
    # The untimed stop costs 500 against a budget of 100. Nothing may be added,
    # and an activity with no times cannot be dropped by the model, so no edit
    # set can satisfy the budget. Task 4 explains why; this task must refuse.
    plan = _plan(
        _act("Gulangyu Islet", 1, "09:00", "11:00", _cny("10")),
        _act("Private Boat", 1, None, None, _cny("500")),
        budget=_cny("100"),
    )
    r = repair(plan)
    assert r.feasible is False
    assert r.repaired_plan is None
    assert r.edits == [] and r.total_cost == 0
    assert r.proven_minimal is False
    assert r.status == "INFEASIBLE"
    assert [(x.activity_index, x.field) for x in r.exclusions] == [(1, "start")]
    assert r.solver_version == ortools.__version__


def test_max_seconds_must_be_positive() -> None:
    with pytest.raises(ValueError, match="max_seconds"):
        repair(_feasible_plan(), max_seconds=0)
    with pytest.raises(ValueError, match="max_seconds"):
        repair(_feasible_plan(), max_seconds=-1.0)


def test_a_repair_verifies_clean_in_the_kernel() -> None:
    # The full round trip is Task 5's; this is the smoke check that the plan
    # `repair` returns is one the kernel no longer calls a violation.
    r = repair(_two_activities_overlapping_by_30_minutes())
    assert _kernel(r.repaired_plan)["temporal_consistency"] is VerdictState.SATISFIED


def test_repairing_a_repaired_plan_changes_nothing() -> None:
    first = repair(_two_activities_overlapping_by_30_minutes())
    assert first.repaired_plan is not None
    second = repair(first.repaired_plan)
    assert second.edits == [] and second.total_cost == 0
    assert second.repaired_plan == first.repaired_plan


def test_a_zero_shift_weight_does_not_make_edits_free_of_a_record() -> None:
    # With shift_per_minute=0 a shift costs nothing, but it is still an edit
    # the caller must be told about; total_cost == sum(edit costs) == 0.
    r = repair(
        _two_activities_overlapping_by_30_minutes(),
        weights=EditWeights(shift_per_minute=0),
    )
    assert r.total_cost == 0
    assert [e.kind for e in r.edits] == [EditKind.SHIFT_TIME]
    assert r.proven_minimal


def test_the_cost_is_the_same_for_every_seed() -> None:
    plan = _plan(
        _act("A", 1, "09:00", "11:00"),
        _act("B", 1, "10:00", "12:00"),
        _act("C", 1, "11:00", "13:00"),
        days=1,
    )
    costs = {repair(plan, seed=s).total_cost for s in (0, 1, 2, 3)}
    assert len(costs) == 1


_PROP = settings(
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)


def _check_consistent(r: RepairResult, plan: Plan) -> None:
    assert r.total_cost == sum(e.cost for e in r.edits)
    for edit in r.edits:
        assert edit.poi_name == plan.activities[edit.activity_index].poi_name
    if r.feasible:
        assert r.repaired_plan is not None
        assert len(r.repaired_plan.activities) == len(plan.activities) - sum(
            e.kind is EditKind.DROP_ACTIVITY for e in r.edits
        )


@_PROP
@given(plan=feasible_plan())
def test_a_plan_the_kernel_accepts_is_returned_unchanged(plan: Plan) -> None:
    r = repair(plan)
    assert r.feasible and r.edits == [] and r.total_cost == 0
    assert r.repaired_plan == plan


@_PROP
@given(plan=any_plan())
def test_any_plan_yields_a_consistent_result_and_a_stable_repair(plan: Plan) -> None:
    r = repair(plan)
    _check_consistent(r, plan)
    if r.feasible:
        assert r.proven_minimal  # n <= 6: always finishes well inside the limit
        assert r.repaired_plan is not None
        again = repair(r.repaired_plan)
        assert again.edits == [] and again.total_cost == 0


# An infeasible repair explains itself: a refusal with no reason is the
# failure this project exists to object to.


def _unrepairable() -> Plan:
    return _plan(
        _act("Gulangyu Islet", 1, "09:00", "11:00", _cny("10")),
        _act("Private Boat", 1, None, None, _cny("500")),
        budget=_cny("100"),
    )


def test_an_infeasible_result_carries_the_reason_and_whether_it_is_minimal() -> None:
    r = repair(_unrepairable())
    assert r.feasible is False and r.status == "INFEASIBLE"
    assert r.conflict_core == ["The total cost must stay within the budget of 100 CNY"]
    assert r.conflict_proven_minimal is True
    assert r.conflict_unavailable is None


def test_a_negative_budget_is_explained_by_exactly_the_budget() -> None:
    plan = _plan(_act("Gulangyu Islet", 1, "09:00", "11:00", _cny("10")), budget=_cny("-6.02"))
    r = repair(plan)
    assert r.feasible is False
    assert r.conflict_core == ["The total cost must stay within the budget of -6.02 CNY"]
    assert r.conflict_proven_minimal is True


def test_a_feasible_result_has_no_core_and_no_minimality_claim() -> None:
    r = repair(_feasible_plan())
    assert r.conflict_core == []
    assert r.conflict_proven_minimal is None and r.conflict_unavailable is None


def test_a_core_that_cannot_be_found_in_time_is_not_dressed_up_as_either_alternative(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tripverify.repair import core as core_module

    def timeout(*a: Any, **k: Any) -> Any:
        raise core_module.CoreSearchTimeout("feasibility was not decided")

    monkeypatch.setattr(solve_module, "extract_conflict", timeout)
    r = repair(_unrepairable())
    # Still infeasible, and still proven so; the missing piece is the reason,
    # and the result says that is what is missing and why.
    assert r.feasible is False and r.status == "INFEASIBLE"
    assert r.conflict_core == [] and r.conflict_proven_minimal is None
    assert r.conflict_unavailable is not None and "not decided" in r.conflict_unavailable


def test_an_empty_core_is_a_bug_and_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    from tripverify.repair import core as core_module

    def trap(*a: Any, **k: Any) -> Any:
        raise core_module.EmptyCoreError("a requirement is enforced outside its literal")

    monkeypatch.setattr(solve_module, "extract_conflict", trap)
    with pytest.raises(core_module.EmptyCoreError):
        repair(_unrepairable())


def test_an_explanation_that_finds_nothing_to_explain_is_a_bug_and_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tripverify.repair import core as core_module

    def nothing(*a: Any, **k: Any) -> Any:
        return core_module.Conflict(indices=(), labels=(), proven_minimal=True)

    monkeypatch.setattr(solve_module, "extract_conflict", nothing)
    with pytest.raises(solve_module.InconsistentModelError):
        repair(_unrepairable())
