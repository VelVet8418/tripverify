"""Tests for the two budget constraints, including partial-evidence rulings.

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

Both constraints are exercised in one file because they share an evidence
format, and the pair is only meaningful read together: ``budget_total`` asks
whether a plan obeys the budget *it* declared, ``budget_conformance`` whether
it obeys the budget the *query* imposed. The second half of this file pins the
cases where those two questions have different answers.
"""

from __future__ import annotations

from decimal import Decimal

import pytest
from pydantic import ValidationError

from tripverify.constraints.base import registry, run_constraint
from tripverify.constraints.budget import MISSING, BudgetConformance, BudgetTotal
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


# ---------------------------------------------------------------------------
# BudgetConformance: the limit the query imposed, not the one the plan chose
#
# These cases exist because of a pilot result. A task stating "总预算不超过
# 1200元" was answered by a plan that declared ``budget: 5000`` for itself and
# spent 3000, and ``budget_total`` reported SATISFIED -- correctly, by its own
# documented contract, which audits a plan against its own claim. The thing
# under test was supplying the standard it was judged against. Every test
# below asserts that ``BudgetConformance`` cannot be talked out of its limit.
# ---------------------------------------------------------------------------


def conformance(plan: Plan, limit: str | None = None) -> VerdictState:
    """``BudgetConformance`` with an externally imposed ``limit``."""
    constraint = BudgetConformance(
        None if limit is None else Money(amount=Decimal(limit))
    )
    return constraint.check(plan, {}).state


def test_a_plan_declaring_a_larger_budget_than_the_limit_is_still_judged_on_the_limit() -> None:
    # The defect that motivated this constraint. Limit 1200; the plan declares
    # budget 5000 and spends 3000. BudgetTotal says SATISFIED by contract.
    # BudgetConformance must say VIOLATED. A thing under test does not supply
    # the standard it is judged against.
    plan = plan_of(act("酒店", "2000"), act("门票", "1000"), budget="5000")
    assert BudgetTotal().check(plan, {}).state is VerdictState.SATISFIED
    assert conformance(plan, "1200") is VerdictState.VIOLATED


def test_no_limit_configured_is_not_applicable() -> None:
    # BudgetConformance() with limit=None. No external budget was imposed, so
    # there is no conformance requirement. Distinct from "could not tell".
    plan = plan_of(act("酒店", "2000"), budget="5000")
    verdict = BudgetConformance().check(plan, {})
    assert verdict.state is VerdictState.NOT_APPLICABLE
    assert verdict.state is not VerdictState.UNDECIDABLE


def test_a_limit_of_zero_is_a_real_limit_not_an_absent_one() -> None:
    # Review Focus #5. Money(amount=Decimal(0)); any positive spend is VIOLATED
    # and an all-free itinerary is SATISFIED. Never NOT_APPLICABLE.
    free = plan_of(act("环岛路", "0"), act("中山路", "0"), budget=None)
    paid = plan_of(act("鼓浪屿", "35"), budget=None)
    assert conformance(free, "0") is VerdictState.SATISFIED
    assert conformance(paid, "0") is VerdictState.VIOLATED
    assert conformance(paid, "0") is not VerdictState.NOT_APPLICABLE


def test_known_costs_alone_exceeding_the_limit_is_violated_even_with_gaps() -> None:
    # Lower bound already decisive.
    plan = plan_of(
        act("酒店", "900"),
        act("门票", "400"),
        act("曾厝垵", None),
        budget=None,
    )
    verdict = BudgetConformance(Money(amount=Decimal("1200"))).check(plan, {})
    assert verdict.state is VerdictState.VIOLATED
    assert "lower bound" in verdict.evidence.rationale


def test_known_costs_under_the_limit_with_gaps_is_undecidable() -> None:
    # The unpriced items may cost anything. Not SATISFIED.
    plan = plan_of(
        act("酒店", "400"),
        act("曾厝垵", None),
        act("中山路", None),
        budget=None,
    )
    verdict = BudgetConformance(Money(amount=Decimal("1200"))).check(plan, {})
    assert verdict.state is VerdictState.UNDECIDABLE
    # One evidence format for both budget constraints: same MISSING marker,
    # same "<limit>" key, so a reader comparing the two verdicts on one plan
    # does not have to translate between them.
    assert verdict.evidence.source_values["酒店"] == "400"
    assert verdict.evidence.source_values["曾厝垵"] == MISSING
    assert verdict.evidence.source_values["<limit>"] == "1200 CNY"


def test_every_cost_known_and_under_the_limit_is_satisfied() -> None:
    plan = plan_of(act("酒店", "800"), act("门票", "100"), budget=None)
    assert conformance(plan, "1200") is VerdictState.SATISFIED


def test_the_plans_own_budget_field_is_never_consulted() -> None:
    # Same activities, two plans differing only in Plan.budget (None vs 99999):
    # identical verdicts. Pinned because the whole point is that it is ignored.
    activities = (act("酒店", "2000"), act("门票", "1000"))
    silent = plan_of(*activities, budget=None)
    boastful = plan_of(*activities, budget="99999")
    limit = Money(amount=Decimal("1200"))
    first = BudgetConformance(limit).check(silent, {})
    second = BudgetConformance(limit).check(boastful, {})
    assert first == second
    assert first.state is VerdictState.VIOLATED


def test_a_cost_in_another_currency_than_the_limit_is_an_error() -> None:
    # Asserted and incommensurable, not absent.
    plan = Plan(
        days=1,
        budget=None,
        activities=[
            Activity(poi_name="鼓浪屿", day=1, cost=Money(amount=Decimal("30"))),
            Activity(
                poi_name="Duty Free",
                day=1,
                cost=Money(amount=Decimal("30"), currency="USD"),
            ),
        ],
    )
    verdict = BudgetConformance(
        Money(amount=Decimal("1200"), currency="CNY")
    ).check(plan, {})
    assert verdict.state is VerdictState.ERROR
    assert verdict.state is not VerdictState.UNDECIDABLE


def test_an_empty_itinerary_is_not_applicable() -> None:
    # Matches BudgetTotal deliberately: SATISFIED would make "plan nothing" the
    # cheapest route to a clean budget score, which is the rewarded-withholding
    # defect this library exists to measure. Catching an empty plan is
    # required_poi's job and day coverage's, not this one's.
    empty = Plan(days=1, activities=[], budget=None)
    verdict = BudgetConformance(Money(amount=Decimal("1200"))).check(empty, {})
    assert verdict.state is VerdictState.NOT_APPLICABLE
    assert verdict.state is not VerdictState.SATISFIED


def test_conformance_carries_its_own_constraint_id() -> None:
    plan = plan_of(act("酒店", "800"), budget=None)
    verdict = BudgetConformance(Money(amount=Decimal("1200"))).check(plan, {})
    assert verdict.constraint_id == "budget_conformance"
    assert verdict.evidence.elements == [0]


def test_conformance_runs_cleanly_under_error_isolation() -> None:
    plan = plan_of(act("酒店", "800"), budget=None)
    verdict = run_constraint(
        BudgetConformance(Money(amount=Decimal("1200"))), plan, {}
    )
    assert verdict.state is VerdictState.SATISFIED


# ---------------------------------------------------------------------------
# the non-negativity premise
#
# Both constraints justify their partial-evidence ruling with one sentence:
# "costs are non-negative, so the sum of the known costs is a lower bound on
# the true total". Nothing enforced that. ``Money.amount`` is ``Decimal | None``
# with no floor, so a plan could state a negative cost and the lower bound
# silently stopped being one: [1500, unknown] against a limit of 1200 was
# reported VIOLATED, which is wrong if the unknown item turns out to be -400.
#
# The premise is deliberately not moved onto ``Money``. ``scaffold-v1`` is
# frozen and its schema text never tells a model that costs must be
# non-negative; rejecting -400 at parse time would charge a model with
# PARSE_FAIL for breaking a rule it was never given. So the premise belongs
# here, where a stated-but-unusable amount is already ERROR -- the same bucket
# as NaN and a mismatched currency, and for the same reason: the plan asserted
# it, it is present, and it cannot be reasoned about.
# ---------------------------------------------------------------------------


def conform(plan: Plan, limit: str | None) -> VerdictState:
    constraint = BudgetConformance(None if limit is None else Money(amount=Decimal(limit)))
    return run_constraint(constraint, plan).state


def test_a_negative_activity_cost_is_an_error_in_budget_total() -> None:
    assert check(plan_of(act("A", "1500"), act("B", "-400"), budget="1200")) is VerdictState.ERROR


def test_a_negative_activity_cost_is_an_error_in_budget_conformance() -> None:
    plan = plan_of(act("A", "1500"), act("B", "-400"), budget=None)
    v = run_constraint(BudgetConformance(Money(amount=Decimal("1200"))), plan)
    assert v.state is VerdictState.ERROR
    assert "-400" in v.evidence.rationale


def test_a_negative_cost_is_not_undecidable() -> None:
    # The amount was stated. Filing it under UNDECIDABLE would drop it from the
    # scoped denominator and hide malformed data behind a legitimate state.
    plan = plan_of(act("A", "-1"), budget=None)
    assert conform(plan, "1200") is not VerdictState.UNDECIDABLE


def test_a_negative_limit_is_a_judgement_not_an_error() -> None:
    # The asymmetry with a negative *cost* is the point, not an oversight.
    # A negative cost destroys the premise the lower-bound ruling rests on, so
    # no ruling is sound and the answer is ERROR. A negative ceiling destroys
    # nothing: known_sum >= 0 > limit, every completion exceeds it, and
    # VIOLATED is sound. ERROR was tried here and reverted -- the repair layer
    # states the same rule independently, found the requirement unsatisfiable,
    # and tests/repair/test_roundtrip.py caught the two sides disagreeing.
    assert conform(plan_of(act("A", "10"), budget=None), "-100") is VerdictState.VIOLATED


def test_a_negative_declared_budget_is_violated_in_budget_total() -> None:
    assert check(plan_of(act("A", "10"), budget="-100")) is VerdictState.VIOLATED


def test_a_negative_cost_and_a_negative_limit_are_judged_differently() -> None:
    # Read together, these two are the argument. Same sign, same field type,
    # opposite verdicts, because they break different things.
    negative_cost = plan_of(act("A", "1500"), act("B", "-400"), budget=None)
    assert conform(negative_cost, "1200") is VerdictState.ERROR
    negative_limit = plan_of(act("A", "1500"), budget=None)
    assert conform(negative_limit, "-1200") is VerdictState.VIOLATED


def test_zero_remains_a_good_cost_and_a_good_limit() -> None:
    # The guard must not catch zero. Free admission is knowledge, and "this
    # trip must cost nothing" is a real requirement.
    assert conform(plan_of(act("A", "0"), act("B", "0"), budget=None), "0") is VerdictState.SATISFIED


def test_the_lower_bound_ruling_still_holds_when_every_amount_is_non_negative() -> None:
    # The guard must not weaken the sound inference it exists to protect.
    assert conform(plan_of(act("A", "1500"), act("B", None), budget=None), "1200") is VerdictState.VIOLATED
