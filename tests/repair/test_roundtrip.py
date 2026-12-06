"""The keystone: a repair must verify clean.

The solver never reads a verdict. It restates ``temporal_consistency`` and
``budget_total`` as CP-SAT expressions, so there are two independent statements
of each rule and nothing but this file makes them agree. Tasks 1-4 each test one
side; a divergence (say, ``add_no_overlap`` and the checker disagreeing about
touching intervals) would return a "repair" the verifier still calls
``VIOLATED`` and survive every one of them.

The checker is the specification. If a test here fails, the CP-SAT statement in
``model.py`` is what changes.

Three layers of claim, strongest first:

* **Round trip.** The repaired plan, fed back to ``verify_all``, is not
  ``VIOLATED`` on any constraint the solver models. This reads the *built plan*,
  not the objective, which is the gap an objective-only differential leaves.
* **Differential.** The model's optimum is zero exactly when the kernel reports
  no ``VIOLATED`` on the modelled constraints, and an infeasible model implies
  a ``VIOLATED`` original. Same boundary, read from the other direction.
* **Reconstruction.** Whatever the optimum says, the plan that comes back keeps
  its activities, its excluded activities (verbatim), and its names.

``transit_feasibility`` is always ``UNDECIDABLE`` with no routing provider and
``logical_consistency`` / ``required_poi`` are not modelled, so asserting on them
would be asserting on nothing.
"""

from __future__ import annotations

from collections import Counter
from datetime import time
from decimal import Decimal
from typing import Final

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tests.strategies import any_plan, feasible_plan
from tripverify.constraints.base import verify_all
from tripverify.models import Activity, Money, Plan
from tripverify.repair.edits import EditKind, RepairResult
from tripverify.repair.solve import repair
from tripverify.verdict import VerdictState

#: What the solver models. See the module docstring for why the others are out.
MODELLED_CONSTRAINTS: Final[frozenset[str]] = frozenset(
    {"temporal_consistency", "budget_total"}
)

# n <= 6 solves in milliseconds; examples are capped to keep the file near 30 s.
_PROP = settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)


# -- helpers ------------------------------------------------------------------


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


def _plan(*activities: Activity, days: int = 2, budget: Money | None = None) -> Plan:
    return Plan(activities=list(activities), days=days, budget=budget)


def _modelled_states(plan: Plan) -> dict[str, VerdictState]:
    """The kernel's verdict on each constraint the solver models."""
    states = {v.constraint_id: v.state for v in verify_all(plan)}
    return {cid: states[cid] for cid in MODELLED_CONSTRAINTS}


def _violated(plan: Plan) -> list[str]:
    return sorted(
        cid
        for cid, state in _modelled_states(plan).items()
        if state is VerdictState.VIOLATED
    )


def _solved(plan: Plan) -> Plan:
    """Repair ``plan`` and return the plan it produced; fail loudly otherwise."""
    r = repair(plan)
    assert r.feasible and r.proven_minimal, (r.status, r.proven_minimal)
    assert r.repaired_plan is not None
    return r.repaired_plan


def _assert_reconstruction(plan: Plan, r: RepairResult) -> None:
    """Invariants of the plan a repair hands back, independent of the optimum."""
    assert r.repaired_plan is not None
    before = plan.activities
    after = r.repaired_plan.activities
    dropped = {e.activity_index for e in r.edits if e.kind is EditKind.DROP_ACTIVITY}
    edited = {e.activity_index for e in r.edits}

    # Nothing renamed, nothing added, nothing duplicated: compare multisets,
    # because any_plan draws duplicate POI names and a set would hide a swap.
    survivors = [a for i, a in enumerate(before) if i not in dropped]
    assert Counter(a.poi_name for a in after) == Counter(
        a.poi_name for a in survivors
    )
    assert len(after) == len(before) - len(dropped)
    assert [a.poi_name for a in after] == [a.poi_name for a in survivors]

    # Neither days nor budget are the repair's to change.
    assert r.repaired_plan.days == plan.days
    assert r.repaired_plan.budget == plan.budget

    # An activity the solver did not edit comes back exactly as it went in, and
    # that includes every activity it could not model: excluded for unknown
    # times means neither placed nor quietly discarded.
    surviving_indices = [i for i in range(len(before)) if i not in dropped]
    for i, out in zip(surviving_indices, after, strict=True):
        if i not in edited:
            assert out == before[i], f"unedited activity {i} changed"
    for ex in r.exclusions:
        if ex.field in ("start", "end"):
            assert ex.activity_index not in dropped
            assert ex.activity_index not in edited
            assert before[ex.activity_index] in after


# -- property: constructive generator -----------------------------------------


@_PROP
@given(plan=feasible_plan())
def test_a_constructively_feasible_plan_needs_zero_edits(plan: Plan) -> None:
    """Legality here is a theorem of how the plan was built, not a verdict.

    The generator never asked the verifier; the repair must agree it needs
    nothing. If it edits, the model demands something the checker does not.
    """
    r = repair(plan)
    assert r.feasible and r.proven_minimal
    assert r.edits == [], [e.model_dump() for e in r.edits]
    assert r.total_cost == 0
    assert r.repaired_plan == plan
    assert _violated(plan) == []


# -- property: arbitrary generator --------------------------------------------


@_PROP
@given(plan=any_plan())
def test_a_repair_verifies_clean(plan: Plan) -> None:
    """The invariant: nothing the solver models may still be ``VIOLATED``.

    Reads the repaired *plan*, not the objective.
    """
    r = repair(plan)
    if not r.feasible:
        # No edit set exists; that must mean the original really is broken.
        # (A feasible-looking original that the model calls infeasible would be
        # the model demanding more than the kernel checks.)
        assert r.repaired_plan is None
        assert _violated(plan), "model says unrepairable, kernel sees no violation"
        return
    assert r.proven_minimal  # n <= 6: always settles well inside the limit
    assert r.repaired_plan is not None
    assert _violated(r.repaired_plan) == [], (
        f"repair left {_violated(r.repaired_plan)} VIOLATED; edits="
        f"{[(e.kind.value, e.poi_name, e.before, e.after) for e in r.edits]}"
    )
    _assert_reconstruction(plan, r)


@_PROP
@given(plan=any_plan())
def test_the_model_optimum_is_zero_exactly_when_the_kernel_sees_no_violation(
    plan: Plan,
) -> None:
    """Both directions of the boundary: no spurious edit, no missed violation.

    Zero cost without kernel agreement is a model that under-constrains
    (the repair would return the plan as clean while the verifier rejects it);
    a positive cost without a kernel violation is one that over-constrains
    (inventing edits nobody asked for).
    """
    r = repair(plan)
    broken = bool(_violated(plan))
    if r.feasible:
        assert (r.total_cost == 0) == (not broken), (r.total_cost, _violated(plan))
        assert (r.edits == []) == (not broken)
    else:
        assert broken


@_PROP
@given(plan=any_plan())
def test_repair_is_idempotent_under_the_verifier(plan: Plan) -> None:
    """A repaired plan is a fixed point: repairing it again changes nothing."""
    r = repair(plan)
    if not r.feasible:
        return
    assert r.repaired_plan is not None
    again = repair(r.repaired_plan)
    assert again.feasible and again.edits == []
    assert again.repaired_plan == r.repaired_plan


# -- property: windows built to sit on the boundary ---------------------------
#
# any_plan draws minutes uniformly, so exact touching and 1-minute overlaps are
# vanishingly rare in it, and an off-by-one in the interval encoding passes.
# This generator puts starts and lengths where the two statements of the rule
# could disagree: every window begins within a minute of a grid point and has a
# length within a minute of a whole hour or half hour, so neighbours touch,
# overlap by one minute, or miss by one minute with high probability.


@st.composite
def _boundary_plan(draw: st.DrawFn) -> Plan:
    count = draw(st.integers(min_value=2, max_value=5))
    activities: list[Activity] = []
    for k in range(count):
        start = draw(st.sampled_from((540, 600, 630, 660, 720))) + draw(
            st.sampled_from((-1, 0, 1))
        )
        length = draw(st.sampled_from((30, 60, 90, 120))) + draw(
            st.sampled_from((-1, 0, 1))
        )
        end = start + length
        activities.append(
            Activity(
                poi_name=f"Stop {k}",
                day=draw(st.integers(min_value=1, max_value=2)),
                start=time(start // 60, start % 60),
                end=time(end // 60, end % 60),
            )
        )
    return Plan(activities=activities, days=2)


@_PROP
@given(plan=_boundary_plan())
def test_boundary_windows_agree_between_model_and_checker(plan: Plan) -> None:
    r = repair(plan)
    assert r.feasible and r.proven_minimal and r.repaired_plan is not None
    broken = bool(_violated(plan))
    assert (r.edits == []) == (not broken), (r.edits, _violated(plan))
    assert _violated(r.repaired_plan) == [], [e.model_dump() for e in r.edits]
    _assert_reconstruction(plan, r)


# -- the interval boundary, pinned -------------------------------------------


def test_touching_intervals_are_not_treated_as_a_conflict() -> None:
    # The boundary where the two statements of the rule could diverge.
    plan = _plan(_act("Gulangyu", "09:00", "11:00"), _act("Nanputuo", "11:00", "13:00"))
    assert _violated(plan) == []
    r = repair(plan)
    assert r.edits == [], "end == start is not an overlap on either side"
    assert r.repaired_plan == plan


def test_a_one_minute_overlap_is_repaired() -> None:
    plan = _plan(_act("Gulangyu", "09:00", "11:00"), _act("Nanputuo", "10:59", "13:00"))
    assert _violated(plan) == ["temporal_consistency"]
    r = repair(plan)
    assert r.edits, "a one-minute overlap is a violation on both sides"
    assert r.total_cost == 1  # the cheapest cure is a one-minute shift
    assert _violated(_solved(plan)) == []


def test_off_grid_starts_that_the_kernel_accepts_cost_nothing() -> None:
    # The grid is a search device, never a reason to edit.
    plan = _plan(_act("Gulangyu", "10:07", "11:07"), _act("Nanputuo", "11:07", "12:00"))
    assert _violated(plan) == []
    r = repair(plan)
    assert r.edits == [] and r.total_cost == 0
    assert r.repaired_plan == plan


def test_a_cross_midnight_window_collides_with_next_morning() -> None:
    # Day 1 22:00-01:00 occupies minutes [1320, 1500); day 2 00:30 is minute
    # 1470. Per-day bucketing would call these disjoint; the kernel does not.
    plan = _plan(
        _act("Night Market", "22:00", "01:00", day=1),
        _act("Early Tea", "00:30", "01:30", day=2),
    )
    assert _violated(plan) == ["temporal_consistency"]
    r = repair(plan)
    assert r.total_cost == 30  # push the day-2 stop from 00:30 to 01:00
    assert _violated(_solved(plan)) == []


def test_an_impossible_window_is_dropped_not_shifted() -> None:
    # 22:00-14:00 would be a 16 h wrap: malformed to the kernel, and no shift
    # or day change alters that. Only a drop yields a plan that verifies.
    plan = _plan(_act("Typo", "22:00", "14:00"), _act("Gulangyu", "09:00", "10:00"))
    assert _violated(plan) == ["temporal_consistency"]
    r = repair(plan)
    assert [e.kind for e in r.edits] == [EditKind.DROP_ACTIVITY]
    assert _violated(_solved(plan)) == []


def test_a_blown_budget_with_a_missing_price_is_cured_by_the_kernel_rule() -> None:
    # 400 against 300 is VIOLATED even though one price is unknown (the known
    # subtotal is a lower bound). Dropping the 400 stop costs exactly 240.
    plan = _plan(
        _act("Gulangyu", "09:00", "10:00", cost=Money(amount=Decimal("400"))),
        _act("Nanputuo", "11:00", "12:00", cost=Money(amount=None)),
        budget=Money(amount=Decimal("300")),
    )
    assert _violated(plan) == ["budget_total"]
    r = repair(plan)
    assert r.total_cost == 240
    repaired = _solved(plan)
    assert _violated(repaired) == []
    # The unknown price stays unknown: the best a repaired plan can reach is
    # UNDECIDABLE, never SATISFIED.
    assert _modelled_states(repaired)["budget_total"] is VerdictState.UNDECIDABLE


def test_a_budget_met_exactly_is_not_a_violation_on_either_side() -> None:
    plan = _plan(
        _act("Gulangyu", "09:00", "10:00", cost=Money(amount=Decimal("150"))),
        _act("Nanputuo", "11:00", "12:00", cost=Money(amount=Decimal("150"))),
        budget=Money(amount=Decimal("300")),
    )
    assert _violated(plan) == []
    assert repair(plan).edits == []


def test_a_budget_one_cent_over_is_repaired() -> None:
    plan = _plan(
        _act("Gulangyu", "09:00", "10:00", cost=Money(amount=Decimal("150.01"))),
        _act("Nanputuo", "11:00", "12:00", cost=Money(amount=Decimal("150"))),
        budget=Money(amount=Decimal("300")),
    )
    assert _violated(plan) == ["budget_total"]
    r = repair(plan)
    assert [e.kind for e in r.edits] == [EditKind.DROP_ACTIVITY]
    assert _violated(_solved(plan)) == []


# -- the reconstruction ------------------------------------------------------


def _overlapping_plan() -> Plan:
    return _plan(
        _act("Gulangyu", "09:00", "11:00"),
        _act("Nanputuo", "10:00", "12:00"),
        _act("Gulangyu", "10:30", "11:30"),  # a duplicate name, on purpose
    )


def test_a_repair_never_renames_or_adds_an_activity() -> None:
    plan = _overlapping_plan()
    r = repair(plan)
    assert r.feasible and r.edits
    before = Counter(a.poi_name for a in plan.activities)
    after = Counter(a.poi_name for a in _solved(plan).activities)
    assert not (after - before), "an activity was invented or duplicated"
    _assert_reconstruction(plan, r)


def test_dropped_activities_are_absent_from_the_repaired_plan_and_named_in_edits() -> None:
    # A stop that is far longer than the free time between neighbours and
    # cannot be moved anywhere on a one-day plan is cheaper to drop.
    plan = _plan(
        _act("Gulangyu", "00:00", "08:00"),
        _act("Nanputuo", "08:00", "16:00"),
        _act("Zengcuo'an", "16:00", "23:59"),
        _act("Huli Fort", "04:00", "05:00"),
        days=1,
    )
    r = repair(plan)
    dropped = {e.poi_name for e in r.edits if e.kind is EditKind.DROP_ACTIVITY}
    assert dropped == {"Huli Fort"}
    assert r.repaired_plan is not None
    assert dropped.isdisjoint({a.poi_name for a in r.repaired_plan.activities})
    _assert_reconstruction(plan, r)
    assert _violated(r.repaired_plan) == []


def test_an_excluded_activity_survives_the_repair_untouched() -> None:
    # An activity with no times could not be modelled, so it must come back
    # exactly as it went in -- neither placed nor quietly discarded -- and in
    # the middle, where a positional zip would blame the wrong stop.
    timeless = _act("Mystery Cafe", None, None, cost=Money(amount=Decimal("12")))
    plan = _plan(
        _act("Gulangyu", "09:00", "11:00"),
        timeless,
        _act("Nanputuo", "10:00", "12:00"),
    )
    r = repair(plan)
    assert r.repaired_plan is not None
    assert any(e.activity_index == 1 for e in r.exclusions)
    assert timeless in r.repaired_plan.activities
    assert r.repaired_plan.activities[1] == timeless
    assert all(e.activity_index != 1 for e in r.edits)
    # The overlap is what got fixed, and the kernel agrees the rest is clean...
    assert _violated(r.repaired_plan) == []
    # ...while it still refuses to call the plan fully verified.
    assert (
        _modelled_states(r.repaired_plan)["temporal_consistency"]
        is VerdictState.UNDECIDABLE
    )


def test_a_half_timed_activity_is_excluded_and_returned_verbatim() -> None:
    half = _act("Half Known", "09:00", None)
    plan = _plan(half, _act("Gulangyu", "09:00", "11:00"), _act("Nanputuo", "10:30", "12:00"))
    r = repair(plan)
    assert r.repaired_plan is not None
    assert r.repaired_plan.activities[0] == half
    _assert_reconstruction(plan, r)
