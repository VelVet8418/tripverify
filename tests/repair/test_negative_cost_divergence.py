"""Regression: a negative cost must reach the solver and the kernel alike.

These two plans are the counterexamples ``test_roundtrip.py`` found by chance
and are pinned here on purpose. Hypothesis stumbling on them was luck; the
round trip is a property over generated plans, so a shape it happens not to
draw on some future run would stop being checked. A named test does not depend
on the draw.

The history is the point. The kernel gained "a negative cost is ERROR" in
``5542c5b``, because its partial-evidence ruling rests on costs being
non-negative and one below zero withdraws that premise. ``repair/model.py``
restates ``budget_total`` independently and was not given the matching
refusal, so for a few hours it summed the negative into the CP-SAT requirement,
found it unsatisfiable, and told the user the plan was unrepairable -- while
the kernel was saying it could not judge the budget at all. One rule, two
statements, and they disagreed about whose fault the plan was.
"""

from __future__ import annotations

from datetime import time
from decimal import Decimal

from tripverify.constraints.base import verify_all
from tripverify.constraints.budget import BudgetTotal
from tripverify.constraints.base import run_constraint
from tripverify.models import Activity, Money, Plan
from tripverify.repair.solve import repair
from tripverify.verdict import VerdictState


def _money(amount: str) -> Money:
    return Money(amount=Decimal(amount))


def _no_violation(plan: Plan) -> bool:
    return not [v for v in verify_all(plan) if v.state is VerdictState.VIOLATED]


def test_a_negative_cost_on_an_untouchable_activity_is_not_called_unrepairable() -> None:
    # The reported counterexample. Neither activity carries times, so neither
    # can be dropped; the kernel is at ERROR for good and there is no total to
    # hold to the budget.
    plan = Plan(
        days=1,
        budget=_money("0.00"),
        activities=[
            Activity(poi_name="A", day=1, cost=_money("-0.01")),
            Activity(poi_name="B", day=1, cost=_money("0.02")),
        ],
    )
    assert run_constraint(BudgetTotal(), plan).state is VerdictState.ERROR
    assert _no_violation(plan)
    result = repair(plan, max_seconds=10.0, seed=0)
    assert result.feasible, "the solver must not blame a plan the kernel will not judge"


def test_a_negative_cost_with_a_negative_limit_is_not_called_unrepairable() -> None:
    # The second counterexample. A negative limit alone is VIOLATED and stays
    # so; here the negative *cost* outranks it, because ERROR means no ruling
    # was made at all.
    plan = Plan(
        days=1,
        budget=_money("-0.02"),
        activities=[Activity(poi_name="A", day=1, cost=_money("-0.01"))],
    )
    assert run_constraint(BudgetTotal(), plan).state is VerdictState.ERROR
    assert repair(plan, max_seconds=10.0, seed=0).feasible


def test_a_negative_cost_is_reported_as_an_exclusion_not_silently_dropped() -> None:
    plan = Plan(
        days=1,
        budget=_money("10"),
        activities=[Activity(poi_name="A", day=1, cost=_money("-5"))],
    )
    excluded = repair(plan, max_seconds=10.0, seed=0).exclusions
    assert any(
        e.poi_name == "A" and e.field == "cost" and "negative" in e.reason
        for e in excluded
    ), f"a negative cost must say why it left the sum; got {[e.reason for e in excluded]}"


def test_a_negative_limit_alone_still_yields_a_conflict() -> None:
    # The guard must not have swallowed the case it was reverted to preserve:
    # with every cost well formed, a budget below zero is a sound VIOLATED and
    # the solver must still name it.
    plan = Plan(
        days=1,
        budget=_money("-0.01"),
        activities=[
            Activity(poi_name="A", day=1, start=time(9), end=time(10), cost=_money("1")),
        ],
    )
    result = repair(plan, max_seconds=10.0, seed=0)
    assert not result.feasible
    assert any("budget" in label.lower() for label in result.conflict_core)
