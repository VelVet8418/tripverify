"""Conflict cores: extraction, shrinking, and the empty-core trap.

The model's own tests prove every requirement sits behind a literal. These
tests prove the other half: that asking the solver *why not?* returns a
reason, that the reason is small, and that the one situation which would make
it return nothing is reported as the modelling bug it is rather than as
"no explanation available".

Minimality is asserted directly, never inferred from a length comparison: after
shrinking, removing any single literal must leave the rest satisfiable, and
that is checked with a solve written in this file so that it does not share a
bug with the code under test.

Instances stay at n <= 8; the property test draws from ``any_plan`` (at most
six activities).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import time
from decimal import Decimal
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from ortools.sat.python import cp_model

from tests.strategies import any_plan, feasible_plan
from tripverify.models import Activity, Money, Plan
from tripverify.repair import core as core_module
from tripverify.repair.core import (
    CoreSearchTimeout,
    EmptyCoreError,
    extract_conflict,
    extract_core,
    raw_core_indices,
    shrink,
)
from tripverify.repair.model import RepairModel, build
from tripverify.repair.weights import EditWeights


def _t(hhmm: str) -> time:
    h, m = hhmm.split(":")
    return time(int(h), int(m))


def _act(
    name: str,
    start: str | None,
    end: str | None,
    day: int = 1,
    cost: Money | None = None,
) -> Activity:
    return Activity(
        poi_name=name,
        day=day,
        start=_t(start) if start else None,
        end=_t(end) if end else None,
        cost=cost,
    )


def _plan(*activities: Activity, days: int = 1, budget: Money | None = None) -> Plan:
    return Plan(days=days, activities=list(activities), budget=budget)


def _cny(amount: str) -> Money:
    return Money(amount=Decimal(amount), currency="CNY")


# -- instances -----------------------------------------------------------------


def _feasible_plan() -> Plan:
    return _plan(
        _act("Gulangyu Islet", "09:00", "11:00"),
        _act("Nanputuo Temple", "11:00", "12:30"),
    )


def _activity_longer_than_a_day() -> Plan:
    # 10:00 -> 09:00 reads as a 23 hour window; the kernel's cross-midnight
    # ceiling makes that malformed, and no shift or day change alters a
    # duration. (A time-of-day pair cannot express a literal 26 hours.)
    return _plan(_act("Endless Tour", "10:00", "09:00"))


def _two_long_activities_one_day() -> list[Activity]:
    # 14 h + 14 h cannot share one 24 h day, however they are shifted.
    return [
        _act("Gulangyu Islet", "08:00", "22:00"),
        _act("Nanputuo Temple", "08:00", "22:00"),
    ]


def _conflict_of_two_among_three() -> Plan:
    return _plan(*_two_long_activities_one_day(), _act("Zhongshan Road", "12:00", "13:00"))


def _three_way_conflict() -> Plan:
    # Any two nine-hour windows fit in a day; all three do not.
    return _plan(
        _act("Gulangyu Islet", "06:00", "15:00"),
        _act("Nanputuo Temple", "06:00", "15:00"),
        _act("Zhongshan Road", "06:00", "15:00"),
    )


# -- an independent satisfiability check ---------------------------------------


def _satisfiable_assuming(rm: RepairModel, indices: Sequence[int]) -> bool:
    """Solve a copy of the model assuming exactly ``indices``; True if it has a solution.

    Written against the raw CP-SAT API and not against ``core.py``, so a bug
    in the code under test cannot make its own minimality check pass.
    """
    clone = rm.model.clone()
    clone.add_assumptions([clone.get_bool_var_from_proto_index(i) for i in indices])
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.random_seed = 0
    solver.parameters.max_time_in_seconds = 20.0
    status = solver.solve(clone)
    assert status in (cp_model.OPTIMAL, cp_model.FEASIBLE, cp_model.INFEASIBLE), (
        solver.status_name(status)
    )
    return status != cp_model.INFEASIBLE


def _all_explanation_indices(rm: RepairModel) -> list[int]:
    return [lit.index for lit in rm.explanation_assumptions]


def _assert_minimal(rm: RepairModel, core: Sequence[int]) -> None:
    assert core, "a minimal core of an infeasible model is not empty"
    assert not _satisfiable_assuming(rm, core), "the core must itself be infeasible"
    for i in core:
        rest = [j for j in core if j != i]
        assert _satisfiable_assuming(rm, rest), (
            f"literal {rm.labels[i]!r} is unnecessary: the rest is still infeasible"
        )


# -- Review Focus 2 ------------------------------------------------------------


def test_an_unfixable_plan_yields_a_non_empty_core() -> None:
    # No shift, day change or drop of anything else can place this activity.
    # Infeasible, and the reason must be reportable.
    core = extract_core(build(_activity_longer_than_a_day(), EditWeights()))
    assert core, "an infeasible model with no core explains nothing"


def test_the_core_of_a_malformed_window_names_the_window_and_the_keep() -> None:
    core = extract_core(build(_activity_longer_than_a_day(), EditWeights()))
    assert any("possible time window" in c for c in core)
    assert any("must stay in the plan" in c for c in core)
    assert all("Endless Tour" in c for c in core)


def test_the_core_names_requirements_not_indices() -> None:
    core = extract_core(build(_three_way_conflict(), EditWeights()))
    assert all(isinstance(c, str) and " " in c for c in core)
    assert not any(c.isdigit() for c in core)


def test_a_three_way_overlap_blames_all_three_activities() -> None:
    rm = build(_three_way_conflict(), EditWeights())
    core = extract_core(rm)
    for name in ("Gulangyu Islet", "Nanputuo Temple", "Zhongshan Road"):
        assert any(name in c for c in core), f"{name} is needed for the conflict"
    # three non-overlap requirements and three keeps
    assert len(core) == 6


def test_the_core_does_not_blame_an_innocent_activity() -> None:
    # Two 14 h activities conflict on their own; the one-hour stop is not why.
    core = extract_core(build(_conflict_of_two_among_three(), EditWeights()))
    assert core
    assert not any("Zhongshan Road" in c for c in core)


def test_a_budget_conflict_names_the_budget_and_the_costly_stop() -> None:
    plan = _plan(
        _act("Gulangyu Islet", "09:00", "11:00", cost=_cny("200")),
        budget=_cny("100"),
    )
    core = extract_core(build(plan, EditWeights()))
    assert any("budget" in c for c in core)
    assert any("Gulangyu Islet" in c and "must stay" in c for c in core)
    # the plan's other half is not to blame
    assert not any("must not overlap" in c for c in core)


def test_the_core_is_real_when_the_conflict_is_between_budget_and_time() -> None:
    # Cheap stop fits the budget but is itself unplaceable; the expensive stop
    # is placeable but breaks the budget. Two independent conflicts: the core
    # explains one of them and must be minimal for it.
    plan = _plan(
        _act("Endless Tour", "10:00", "09:00"),
        _act("Gulangyu Islet", "09:00", "11:00", cost=_cny("200")),
        budget=_cny("100"),
    )
    rm = build(plan, EditWeights())
    conflict = extract_conflict(rm)
    assert conflict.indices
    _assert_minimal(rm, conflict.indices)


def _negative_budget_plan(*activities: Activity) -> Plan:
    # Found by property-testing the model over ``any_plan``: a negative budget
    # is generated routinely, and the kernel calls it VIOLATED ("total 0 CNY,
    # exceeding the budget of -6.02 CNY"). Spending cannot be negative, so no
    # drop, shift or day change can help.
    return _plan(
        *(activities or (_act("Mystery Stop", None, None),)),
        days=2,
        budget=_cny("-6.02"),
    )


def test_a_negative_budget_is_explained_by_that_one_requirement() -> None:
    rm = build(_negative_budget_plan(), EditWeights())
    conflict = extract_conflict(rm)
    assert len(conflict.labels) == 1, "one constraint against the floor, nothing else"
    assert "budget" in conflict.labels[0] and "-6.02" in conflict.labels[0]
    assert conflict.proven_minimal
    _assert_minimal(rm, conflict.indices)


def test_a_negative_budget_with_modelled_activities_still_blames_only_the_budget() -> None:
    # Dropping every stop empties the total to 0, which is still above -6.02,
    # so the keeps are not part of the reason: the core must not blame them.
    plan = _negative_budget_plan(
        _act("Gulangyu Islet", "09:00", "11:00"),
        _act("Nanputuo Temple", "11:00", "12:30"),
    )
    core = extract_core(build(plan, EditWeights()))
    assert len(core) == 1 and "budget" in core[0]


def test_a_feasible_model_has_no_core() -> None:
    assert extract_core(build(_feasible_plan(), EditWeights())) == []


def test_an_empty_plan_has_no_core() -> None:
    assert extract_core(build(Plan(days=1, activities=[]), EditWeights())) == []


def test_an_activity_with_no_times_does_not_create_a_conflict() -> None:
    plan = _plan(_act("Mystery Stop", None, None), *_two_long_activities_one_day())
    core = extract_core(build(plan, EditWeights()))
    assert core
    assert not any("Mystery Stop" in c for c in core)


def test_a_conflict_that_a_second_day_resolves_has_no_core() -> None:
    # The same two 14 h activities in a two-day plan: moving one to day 2 is
    # an edit, so there is nothing to explain.
    plan = _plan(*_two_long_activities_one_day(), days=2)
    assert extract_core(build(plan, EditWeights())) == []


# -- shrinking -----------------------------------------------------------------


def test_shrinking_removes_a_literal_the_conflict_does_not_need() -> None:
    rm = build(_conflict_of_two_among_three(), EditWeights())
    raw = _all_explanation_indices(rm)  # deliberately padded: every literal
    small = shrink(rm, raw, max_seconds=5.0)
    assert len(small) < len(raw)
    _assert_minimal(rm, small)


def test_shrinking_the_solvers_own_core_is_minimal() -> None:
    for plan in (
        _three_way_conflict(),
        _conflict_of_two_among_three(),
        _activity_longer_than_a_day(),
    ):
        rm = build(plan, EditWeights())
        small = shrink(rm, raw_core_indices(rm), max_seconds=5.0)
        _assert_minimal(rm, small)


def test_shrinking_is_deterministic() -> None:
    rm = build(_conflict_of_two_among_three(), EditWeights())
    raw = _all_explanation_indices(rm)
    assert shrink(rm, raw, max_seconds=5.0) == shrink(rm, raw, max_seconds=5.0)


def test_shrinking_does_not_mutate_the_model() -> None:
    # extract_core is called on a model the caller may go on to repair with.
    rm = build(_conflict_of_two_among_three(), EditWeights())
    before = str(rm.model.proto)
    extract_core(rm)
    assert str(rm.model.proto) == before


def test_shrinking_a_satisfiable_set_is_refused() -> None:
    # Handing shrink a set that is not a core is a caller bug; silently
    # returning "the minimal core of a satisfiable set" would hide it.
    rm = build(_feasible_plan(), EditWeights())
    with pytest.raises(ValueError, match="not infeasible"):
        shrink(rm, _all_explanation_indices(rm), max_seconds=5.0)


class _FakeClock:
    """A monotonic clock that advances one second per reading."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


def test_shrinking_respects_its_time_limit_and_keeps_the_partial_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # |core| extra solves at ~100 ms each is fine for a core of 5 and not for
    # a core of 50; the budget must be honoured and the partial result kept.
    rm = build(_three_way_conflict(), EditWeights())
    # Every one of the six literals is needed, so an uninterrupted shrink makes
    # exactly six solves, all satisfiable; a bound that lets only a few through
    # is therefore visible as a count.
    full = _all_explanation_indices(rm)
    solves: list[float] = []
    real = core_module._solve_assuming

    def counting(*args: Any, **kwargs: Any) -> Any:
        solves.append(kwargs["max_seconds"])
        return real(*args, **kwargs)

    monkeypatch.setattr(core_module, "_solve_assuming", counting)
    monkeypatch.setattr(core_module, "_clock", _FakeClock())
    # The clock ticks once per reading, so a 3.5 s budget allows only a few solves.
    result, complete = core_module.shrink_with_status(rm, full, max_seconds=3.5)
    assert complete is False, "an interrupted shrink must say it is not proven minimal"
    assert 0 < len(solves) < len(full), "the loop must stop when the budget is spent"
    assert all(s > 0 for s in solves), "no solve may be started with no time left"
    # The partial result is still a valid conflict: infeasible, a subset.
    assert set(result) <= set(full)
    assert not _satisfiable_assuming(rm, result)


def test_a_zero_budget_returns_the_input_and_says_it_is_unshrunk() -> None:
    rm = build(_three_way_conflict(), EditWeights())
    raw = _all_explanation_indices(rm)
    result, complete = core_module.shrink_with_status(rm, raw, max_seconds=0.0)
    assert result == raw and complete is False


def test_extract_conflict_reports_whether_the_core_is_proven_minimal() -> None:
    rm = build(_three_way_conflict(), EditWeights())
    assert extract_conflict(rm).proven_minimal is True
    assert extract_conflict(rm, shrink_seconds=0.0).proven_minimal is False


def test_extract_core_can_skip_shrinking() -> None:
    rm = build(_conflict_of_two_among_three(), EditWeights())
    coarse = extract_core(rm, minimize=False)
    assert coarse, "the coarse core is still a core"
    assert len(coarse) >= len(extract_core(rm))


# -- the empty-core trap (E3) --------------------------------------------------


def test_an_unconditional_contradiction_raises_instead_of_returning_nothing() -> None:
    # Simulate the bug the trap describes: a requirement enforced outside any
    # assumption literal. The model is then infeasible without reference to any
    # assumption, and the solver returns an empty core.
    rm = build(_feasible_plan(), EditWeights())
    assert rm.explanation_assumptions, "the trap needs a non-empty assumption set"
    rm.model.add(rm.starts[0] < 0)  # outside every literal
    with pytest.raises(EmptyCoreError) as raised:
        extract_core(rm)
    message = str(raised.value)
    assert "assumption" in message and "build" in message


def test_the_empty_core_error_is_not_swallowed_by_a_missing_core_value() -> None:
    # The dishonest alternative returns []: the same value as "feasible".
    rm = build(_feasible_plan(), EditWeights())
    rm.model.add(rm.starts[0] < 0)
    with pytest.raises(EmptyCoreError):
        extract_conflict(rm)


def test_infeasible_with_no_assumptions_at_all_also_raises() -> None:
    # Zero activities have no assumptions; an infeasible model there is just as
    # much a build bug, and must not be reported as feasible.
    rm = build(Plan(days=1, activities=[]), EditWeights())
    rm.model.add_bool_or([])
    with pytest.raises(EmptyCoreError):
        extract_core(rm)


def test_the_error_is_a_runtime_error_not_a_value_error() -> None:
    # It reports a defect in this library, not bad input from the caller.
    assert issubclass(EmptyCoreError, RuntimeError)
    assert not issubclass(EmptyCoreError, ValueError)


# -- the solver's budget -------------------------------------------------------


def test_an_unproven_feasibility_check_raises_rather_than_returning_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # UNKNOWN means "ran out of time", which is neither "feasible, nothing to
    # explain" nor "infeasible, here is why". Returning [] would read as the
    # first; the third state needs its own exception.
    class OutOfTime(cp_model.CpSolver):
        def solve(self, model: Any, solution_callback: Any = None) -> Any:
            return cp_model.UNKNOWN

    monkeypatch.setattr(core_module.cp_model, "CpSolver", OutOfTime)
    rm = build(_three_way_conflict(), EditWeights())
    with pytest.raises(CoreSearchTimeout):
        extract_core(rm)


def test_a_shrink_solve_that_runs_out_of_time_keeps_the_literal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An UNKNOWN answer is not evidence that a literal is unnecessary; dropping
    # it would return a set that may not be a conflict at all.
    class OutOfTime(cp_model.CpSolver):
        def solve(self, model: Any, solution_callback: Any = None) -> Any:
            return cp_model.UNKNOWN

    rm = build(_three_way_conflict(), EditWeights())
    full = _all_explanation_indices(rm)
    monkeypatch.setattr(core_module.cp_model, "CpSolver", OutOfTime)
    result, complete = core_module.shrink_with_status(rm, full, max_seconds=5.0)
    assert result == full and complete is False


# -- determinism and solver settings -------------------------------------------


def test_every_solve_is_single_threaded_and_seeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Pinned because parallel CP-SAT is nondeterministic, and because assumptions
    # are documented as incompatible with parallelism.
    seen: list[tuple[int, int]] = []

    class Recording(cp_model.CpSolver):
        def solve(self, model: Any, solution_callback: Any = None) -> Any:
            seen.append(
                (self.parameters.num_workers, self.parameters.random_seed)
            )
            return super().solve(model, solution_callback)

    monkeypatch.setattr(core_module.cp_model, "CpSolver", Recording)
    extract_core(build(_conflict_of_two_among_three(), EditWeights()), seed=13)
    assert len(seen) > 1, "extraction plus shrinking is several solves"
    assert set(seen) == {(1, 13)}


def test_the_same_model_and_seed_give_the_same_core() -> None:
    rm = build(_conflict_of_two_among_three(), EditWeights())
    assert extract_core(rm, seed=4) == extract_core(rm, seed=4)


def test_the_core_does_not_depend_on_the_seed() -> None:
    # A minimal core of this instance is unique, so the seed must not matter.
    rm = build(_three_way_conflict(), EditWeights())
    assert extract_core(rm, seed=1) == extract_core(rm, seed=99)


# -- the trap, over generated plans --------------------------------------------


@settings(
    max_examples=150,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
@given(plan=any_plan())
def test_a_model_build_produces_never_returns_an_empty_core(plan: Plan) -> None:
    """The invariant behind the trap: ``build`` cannot make ``EmptyCoreError`` happen.

    For every generated plan -- broken, over-budget, with gaps -- either the
    model is feasible under the explanation assumptions (no core, nothing to
    say) or it is infeasible and the core is non-empty, small and minimal.
    ``EmptyCoreError`` escaping here would be a requirement enforced outside
    its assumption literal.
    """
    rm = build(plan, EditWeights())
    conflict = extract_conflict(rm, max_seconds=5.0)
    if not conflict.indices:
        assert _satisfiable_assuming(rm, _all_explanation_indices(rm))
        return
    assert conflict.proven_minimal
    _assert_minimal(rm, conflict.indices)
    assert all(i in rm.labels for i in conflict.indices)


@settings(
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
@given(plan=feasible_plan())
def test_a_plan_the_verifier_accepts_has_no_core(plan: Plan) -> None:
    assert extract_core(build(plan, EditWeights())) == []


# -- a core must not depend on what the caller was minimising -----------------


def _one_activity_negative_budget() -> Plan:
    return Plan(
        days=1,
        budget=Money(amount=Decimal("-6.02")),
        activities=[
            Activity(
                poi_name="X",
                day=1,
                start=time(9, 0),
                end=time(10, 0),
                cost=Money(amount=Decimal("0")),
            )
        ],
    )


def test_an_objective_on_the_model_does_not_corrupt_the_core() -> None:
    """Explanation must not depend on whether the caller optimised first.

    ``repair()`` adds a minimisation objective before solving, and this
    module clones whatever model it is handed. With the objective present,
    CP-SAT returned four assumption indices for a plan whose conflict is a
    single requirement: one index twice, plus an irrelevant no-overlap
    requirement for a plan holding one activity. ``shrink`` could not help,
    because duplicate entries share an index, so dropping "one" drops both
    and the remainder stays infeasible.

    A core states which requirements conflict. It cannot depend on what the
    caller happened to be minimising.
    """
    plan = _one_activity_negative_budget()
    bare = extract_conflict(build(plan, EditWeights()))

    optimised = build(plan, EditWeights())
    optimised.model.add_assumptions(optimised.assumptions)
    optimised.model.minimize(sum(v * w for v, w in optimised.penalties))

    assert extract_conflict(optimised).labels == bare.labels


def test_a_core_never_repeats_a_requirement() -> None:
    # A repeated label is not untidiness. A core holding one requirement
    # twice cannot be minimal, so returning it with proven_minimal=True is
    # a false claim, not a cosmetic one.
    rm = build(_one_activity_negative_budget(), EditWeights())
    rm.model.minimize(sum(v * w for v, w in rm.penalties))
    conflict = extract_conflict(rm)
    assert len(conflict.labels) == len(set(conflict.labels))
    assert len(conflict.indices) == len(set(conflict.indices))
