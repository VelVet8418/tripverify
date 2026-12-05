"""Tests for the total-budget constraint, including partial-evidence rulings.

Two properties carry most of the weight here.

**An empty itinerary is ``NOT_APPLICABLE``, never ``SATISFIED``**
    (Review Focus #1). A checker that rewards "spent nothing because I planned
    nothing" reproduces TREK's rewarded-withholding defect: the cheapest way to
    a perfect budget score becomes writing no activities at all. There is no
    spending to audit, so there is no judgement to make.

**Partial evidence can still decide — in one direction only**
    If the costs that *are* known already exceed the limit, the unknown ones
    can only make the total larger, so ``VIOLATED`` is sound without them. The
    mirror inference is unsound: a known subtotal under the limit says nothing,
    because the missing items may be arbitrarily expensive. That asymmetry is
    the whole point of the lower-bound rule.
"""

from __future__ import annotations

from decimal import Decimal

import pytest
from pydantic import ValidationError

from tripverify.constraints.base import registry, run_constraint
from tripverify.constraints.budget import BudgetTotal
from tripverify.models import Activity, Money, Plan
from tripverify.verdict import VerdictState

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def act(name: str, cost: str | None, *, day: int = 1) -> Activity:
    """An activity whose cost is known (``cost="60"``) or absent (``None``)."""
    return Activity(
        poi_name=name,
        day=day,
        cost=None if cost is None else Money(amount=Decimal(cost)),
    )


def plan_of(*activities: Activity, budget: str | None = "100") -> Plan:
    return Plan(
        days=1,
        activities=list(activities),
        budget=None if budget is None else Money(amount=Decimal(budget)),
    )


def check(plan: Plan, limit: str | None = None) -> VerdictState:
    constraint = BudgetTotal(
        None if limit is None else Money(amount=Decimal(limit))
    )
    return constraint.check(plan, {}).state


# ---------------------------------------------------------------------------
# the six rows of the decision table
# ---------------------------------------------------------------------------


def test_no_budget_declared_is_NOT_APPLICABLE() -> None:
    plan = plan_of(act("鼓浪屿", "35"), budget=None)
    assert check(plan) is VerdictState.NOT_APPLICABLE


def test_empty_plan_is_NOT_APPLICABLE_not_satisfied() -> None:
    # Review Focus #1: an empty itinerary must not collect a free pass.
    verdict = BudgetTotal(Money(amount=Decimal("100"))).check(
        Plan(days=1, activities=[], budget=Money(amount=Decimal("100"))), {}
    )
    assert verdict.state is VerdictState.NOT_APPLICABLE
    assert verdict.state is not VerdictState.SATISFIED


def test_known_costs_under_limit_satisfied() -> None:
    plan = plan_of(act("鼓浪屿", "35"), act("南普陀", "25"), budget="100")
    assert check(plan) is VerdictState.SATISFIED


def test_known_costs_exactly_at_limit_satisfied() -> None:
    # "<= limit" is inclusive: spending the whole budget is not overspending.
    plan = plan_of(act("鼓浪屿", "60"), act("南普陀", "40"), budget="100")
    assert check(plan) is VerdictState.SATISFIED


def test_known_costs_over_limit_violated() -> None:
    plan = plan_of(act("鼓浪屿", "60"), act("南普陀", "50"), budget="100")
    assert check(plan) is VerdictState.VIOLATED


def test_partial_costs_but_lower_bound_exceeds_is_VIOLATED() -> None:
    plan = plan_of(
        act("鼓浪屿", "60"),
        act("南普陀", "50"),
        act("曾厝垵", None),
        act("中山路", None),
        budget="100",
    )
    verdict = BudgetTotal().check(plan, {})
    assert verdict.state is VerdictState.VIOLATED
    assert "lower bound" in verdict.evidence.rationale


def test_partial_costs_under_limit_is_UNDECIDABLE() -> None:
    plan = plan_of(
        act("鼓浪屿", "60"),
        act("南普陀", "50"),
        act("曾厝垵", None),
        act("中山路", None),
        act("环岛路", None),
        budget="1000",
    )
    assert check(plan) is VerdictState.UNDECIDABLE


# ---------------------------------------------------------------------------
# Review Focus #4: missing vs explicit null vs a genuine zero
# ---------------------------------------------------------------------------


def test_explicit_null_cost_same_as_missing() -> None:
    absent = plan_of(act("鼓浪屿", "60"), act("曾厝垵", None), budget="1000")
    explicit_null = plan_of(
        act("鼓浪屿", "60"),
        Activity(poi_name="曾厝垵", day=1, cost=Money(amount=None)),
        budget="1000",
    )
    assert check(absent) is VerdictState.UNDECIDABLE
    assert check(explicit_null) is check(absent)


def test_zero_cost_is_provided_not_missing() -> None:
    # A free POI is a known fact, not a gap: the plan is fully priced.
    plan = plan_of(act("鼓浪屿", "60"), act("环岛路", "0"), budget="100")
    verdict = BudgetTotal().check(plan, {})
    assert verdict.state is VerdictState.SATISFIED
    assert verdict.evidence.source_values["环岛路"] == "0"


def test_missing_costs_are_marked_in_source_values() -> None:
    plan = plan_of(act("鼓浪屿", "60"), act("曾厝垵", None), budget="1000")
    evidence = BudgetTotal().check(plan, {}).evidence
    assert evidence.source_values["鼓浪屿"] == "60"
    assert evidence.source_values["曾厝垵"] == "<missing>"


def test_duplicate_poi_names_do_not_collapse_in_evidence() -> None:
    plan = plan_of(act("中山路", "30"), act("中山路", "20"), budget="100")
    values = BudgetTotal().check(plan, {}).evidence.source_values
    assert len([k for k in values if k.startswith("中山路")]) == 2


# ---------------------------------------------------------------------------
# currency, precision, and malformed amounts
# ---------------------------------------------------------------------------


def test_currency_mismatch_is_ERROR_not_undecidable() -> None:
    # No exchange rate means the comparison is impossible, but nothing is
    # *missing* — the data is self-inconsistent, which is an ERROR.
    plan = Plan(
        days=1,
        budget=Money(amount=Decimal("100"), currency="CNY"),
        activities=[
            Activity(
                poi_name="鼓浪屿", day=1, cost=Money(amount=Decimal("30"))
            ),
            Activity(
                poi_name="Duty Free",
                day=1,
                cost=Money(amount=Decimal("30"), currency="USD"),
            ),
        ],
    )
    verdict = BudgetTotal().check(plan, {})
    assert verdict.state is VerdictState.ERROR
    assert verdict.state is not VerdictState.UNDECIDABLE


def test_currency_of_unpriced_activity_is_irrelevant() -> None:
    plan = Plan(
        days=1,
        budget=Money(amount=Decimal("100"), currency="CNY"),
        activities=[
            Activity(
                poi_name="鼓浪屿", day=1, cost=Money(amount=Decimal("30"))
            ),
            Activity(
                poi_name="Duty Free",
                day=1,
                cost=Money(amount=None, currency="USD"),
            ),
        ],
    )
    assert BudgetTotal().check(plan, {}).state is VerdictState.UNDECIDABLE


def test_nan_amount_rejected_at_the_model_boundary() -> None:
    with pytest.raises(ValidationError):
        Money(amount=Decimal("NaN"))


def test_non_finite_amount_is_ERROR() -> None:
    # Validation normally stops NaN at the door; ``model_construct`` bypasses
    # it, standing in for any future path that skips validation. Summing a
    # NaN would silently poison the total, so the checker refuses rather than
    # producing a comparison whose result is meaningless.
    plan = Plan(
        days=1,
        budget=Money(amount=Decimal("100")),
        activities=[
            Activity(
                poi_name="鼓浪屿",
                day=1,
                cost=Money.model_construct(
                    amount=Decimal("NaN"), currency="CNY"
                ),
            )
        ],
    )
    assert BudgetTotal().check(plan, {}).state is VerdictState.ERROR


def test_summation_is_exact_decimal_not_float() -> None:
    # 0.1 * 3 == 0.30000000000000004 in binary floating point, which would
    # turn this exactly-on-budget plan into a spurious VIOLATED.
    plan = plan_of(
        act("a", "0.1"), act("b", "0.1"), act("c", "0.1"), budget="0.3"
    )
    assert check(plan) is VerdictState.SATISFIED


def test_large_amounts_keep_full_precision() -> None:
    plan = plan_of(
        act("a", "99999999999999999999.01"),
        act("b", "0.01"),
        budget="99999999999999999999.01",
    )
    assert check(plan) is VerdictState.VIOLATED


# ---------------------------------------------------------------------------
# limit resolution and wiring
# ---------------------------------------------------------------------------


def test_configured_limit_used_when_budget_amount_is_unknown() -> None:
    plan = Plan(
        days=1,
        budget=Money(amount=None),
        activities=[
            Activity(poi_name="鼓浪屿", day=1, cost=Money(amount=Decimal("500")))
        ],
    )
    assert check(plan, limit="100") is VerdictState.VIOLATED


def test_unknown_budget_amount_without_configured_limit_is_NOT_APPLICABLE() -> None:
    plan = Plan(
        days=1,
        budget=Money(amount=None),
        activities=[
            Activity(poi_name="鼓浪屿", day=1, cost=Money(amount=Decimal("500")))
        ],
    )
    assert check(plan) is VerdictState.NOT_APPLICABLE


def test_plan_budget_takes_precedence_over_configured_limit() -> None:
    plan = plan_of(act("鼓浪屿", "500"), budget="1000")
    assert check(plan, limit="100") is VerdictState.SATISFIED


def test_verdict_carries_constraint_id_and_elements() -> None:
    plan = plan_of(act("鼓浪屿", "60"), act("南普陀", "50"), budget="100")
    verdict = BudgetTotal().check(plan, {})
    assert verdict.constraint_id == "budget_total"
    assert verdict.evidence.elements == [0, 1]


def test_registered_under_entry_point_name() -> None:
    assert registry().get("budget_total") is BudgetTotal


def test_runs_cleanly_under_error_isolation() -> None:
    plan = plan_of(act("鼓浪屿", "35"), budget="100")
    assert run_constraint(BudgetTotal(), plan, {}).state is VerdictState.SATISFIED


def test_is_deterministic() -> None:
    plan = plan_of(act("鼓浪屿", "60"), act("曾厝垵", None), budget="1000")
    first = BudgetTotal().check(plan, {})
    second = BudgetTotal().check(plan, {})
    assert first == second
