"""Total-budget constraint, with lower-bound inference from partial evidence.

The interesting case is the incomplete itinerary. Classic checkers face a plan
where some activities carry a price and others do not, and take one of two bad
options: sum what is there and declare a pass (which rewards omitting the
expensive items), or give up and call the whole thing unknown (which throws
away a decision that is already forced).

Partial evidence decides this constraint in exactly one direction. Costs are
non-negative, so the sum of the *known* costs is a lower bound on the true
total: once that bound alone exceeds the limit, no assignment to the unknown
items can bring the plan back under budget, and ``VIOLATED`` is sound. The
mirror inference is unsound — a known subtotal below the limit proves nothing,
because the unpriced items may cost anything — so that case stays
``UNDECIDABLE`` rather than being flattered into ``SATISFIED``.

Three boundaries are deliberate:

* **Empty itinerary → ``NOT_APPLICABLE``** (Review Focus #1). There is no
  spending to audit. Returning ``SATISFIED`` would make "plan nothing" the
  cheapest route to a perfect budget score, which is the rewarded-withholding
  defect this library exists to measure.
* **Missing vs zero** (Review Focus #4). ``cost=None`` and
  ``cost=Money(amount=None)`` both mean "nobody said"; ``Money(amount=0)``
  means "said, and it is free". Only the first two create a gap.
* **Currency mismatch → ``ERROR``, not ``UNDECIDABLE``.** The judgement kernel
  performs no network access and therefore holds no exchange rate, so the
  comparison cannot be made — but nothing is *absent*. The plan asserted two
  incommensurable amounts; that is malformed data, and ``UNDECIDABLE`` would
  park it in a state the scoped convention drops from the denominator.
"""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
from typing import Final

from tripverify.constraints.base import Constraint
from tripverify.models import Activity, Money, Plan
from tripverify.providers import Provider
from tripverify.verdict import Evidence, Verdict, VerdictState

__all__ = ["MISSING", "BudgetTotal"]

#: Marker written into ``Evidence.source_values`` for an unpriced activity.
MISSING: Final[str] = "<missing>"

_LIMIT_KEY: Final[str] = "<limit>"
_KNOWN_SUBTOTAL_KEY: Final[str] = "<known_subtotal>"
_ZERO: Final[Decimal] = Decimal(0)


def _amount_of(activity: Activity) -> Decimal | None:
    """The declared cost, or ``None`` when the plan never provided one.

    ``cost=None`` (field absent) and ``cost=Money(amount=None)`` (explicit
    null) are the same fact and collapse to the same answer here.
    """
    cost: Money | None = activity.cost
    if cost is None:
        return None
    return cost.amount


def _currency_of(activity: Activity) -> str | None:
    cost: Money | None = activity.cost
    return None if cost is None else cost.currency


class BudgetTotal(Constraint):
    """Total declared spending must not exceed the declared budget.

    ``limit`` is an optional fallback used only when the plan declares a budget
    envelope whose amount is unknown; the plan's own figure always wins when it
    has one. The constraint is instantiable with no arguments so that the entry
    point registry can materialise it.
    """

    constraint_id: str = "budget_total"

    def __init__(self, limit: Money | None = None) -> None:
        self.limit = limit

    # -- limit resolution ---------------------------------------------------

    def _effective_limit(self, plan: Plan) -> Money | None:
        """The budget to compare against, or ``None`` if there is none.

        A plan with no ``budget`` at all is out of scope for this constraint
        even when a fallback limit was configured: the configured value exists
        to fill in a *stated but unquantified* envelope, not to impose a budget
        the plan never claimed to have.
        """
        if plan.budget is None:
            return None
        if plan.budget.amount is not None:
            return plan.budget
        return self.limit

    # -- verdict construction ----------------------------------------------

    def _verdict(
        self,
        state: VerdictState,
        rationale: str,
        *,
        elements: list[int] | None = None,
        source_values: dict[str, str] | None = None,
    ) -> Verdict:
        return Verdict(
            self.constraint_id,
            state,
            Evidence(
                elements=[] if elements is None else elements,
                source_values={} if source_values is None else source_values,
                rationale=rationale,
                provider_version=None,
            ),
        )

    # -- the check itself ---------------------------------------------------

    def check(self, plan: Plan, providers: Mapping[str, Provider]) -> Verdict:
        """Judge total spending against the budget.

        Evaluated in the order mandated by the specification:
        ``NOT_APPLICABLE`` → ``ERROR`` → partial-evidence ruling →
        ``UNDECIDABLE`` → ``SATISFIED`` / ``VIOLATED``.
        """
        limit = self._effective_limit(plan)
        if limit is None or limit.amount is None:
            return self._verdict(
                VerdictState.NOT_APPLICABLE,
                "The plan declares no comparable budget amount, so there is "
                "no ceiling for spending to be measured against and the "
                "total-budget constraint does not apply. A configured "
                "fallback limit does not fill this gap: it exists to quantify "
                "an envelope the plan stated but left unpriced, never to "
                "impose a budget the plan never claimed to have.",
            )

        if not plan.activities:
            # Review Focus #1: nothing was planned, so nothing was spent and
            # nothing can be audited. A pass here would reward omission.
            return self._verdict(
                VerdictState.NOT_APPLICABLE,
                "The itinerary is empty, so there is no spending to audit and "
                "nothing that could exceed the budget; the constraint does "
                "not apply. Note this is deliberately not SATISFIED: a plan "
                "that spent nothing because it planned nothing must not earn "
                "a perfect budget score, which would make the empty itinerary "
                "the cheapest way past this check.",
            )

        limit_amount: Decimal = limit.amount
        if not limit_amount.is_finite():
            return self._verdict(
                VerdictState.ERROR,
                f"The declared budget amount is not a finite number "
                f"({limit_amount}), so no total can meaningfully be compared "
                f"against it. The figure is present but malformed, which is "
                f"ERROR rather than UNDECIDABLE: the fault is in the data, "
                f"not in a fact nobody supplied.",
                source_values={_LIMIT_KEY: str(limit_amount)},
            )

        source_values: dict[str, str] = {}
        known_indices: list[int] = []
        missing_indices: list[int] = []
        foreign: dict[str, str] = {}
        non_finite: dict[str, str] = {}
        known_sum: Decimal = _ZERO

        for index, activity in enumerate(plan.activities):
            key = activity.poi_name
            if key in source_values:
                # Visiting the same street at noon and at night is legitimate;
                # the two visits must not overwrite each other's evidence.
                key = f"{activity.poi_name}#{index}"
            amount = _amount_of(activity)
            if amount is None:
                source_values[key] = MISSING
                missing_indices.append(index)
                continue
            source_values[key] = str(amount)
            known_indices.append(index)
            if not amount.is_finite():
                non_finite[key] = str(amount)
                continue
            currency = _currency_of(activity)
            if currency is not None and currency != limit.currency:
                foreign[key] = f"{amount} {currency}"
                continue
            known_sum += amount

        source_values[_LIMIT_KEY] = f"{limit_amount} {limit.currency}"

        # -- ERROR: the data cannot be compared at all ----------------------
        if non_finite:
            return self._verdict(
                VerdictState.ERROR,
                "One or more activity costs are not finite numbers "
                "(NaN/Infinity), so the total is undefined and no sum can be "
                "compared with the budget: "
                + ", ".join(f"{k}={v}" for k, v in sorted(non_finite.items()))
                + ". These amounts were stated, merely not as numbers, so "
                "this is malformed data (ERROR) rather than absent data "
                "(UNDECIDABLE).",
                elements=known_indices,
                source_values=source_values,
            )
        if foreign:
            return self._verdict(
                VerdictState.ERROR,
                f"Currency mismatch: the budget is denominated in "
                f"{limit.currency}, but "
                + ", ".join(f"{k}={v}" for k, v in sorted(foreign.items()))
                + ". The judgement kernel performs no network access and "
                "therefore holds no exchange rate, so the amounts cannot be "
                "made commensurable. Nothing is absent here -- the plan "
                "asserted two incommensurable amounts -- so this is ERROR, "
                "not UNDECIDABLE, which the scoped convention would quietly "
                "drop from the denominator.",
                elements=known_indices,
                source_values=source_values,
            )

        source_values[_KNOWN_SUBTOTAL_KEY] = f"{known_sum} {limit.currency}"
        complete = not missing_indices

        # -- partial evidence: the lower bound may already settle it --------
        if not complete and known_sum > limit_amount:
            return self._verdict(
                VerdictState.VIOLATED,
                f"The {len(known_indices)} priced activity(ies) already total "
                f"{known_sum} {limit.currency}, above the budget of "
                f"{limit_amount} {limit.currency}, while "
                f"{len(missing_indices)} activity(ies) remain unpriced. Costs "
                f"are non-negative, so the known subtotal is a lower bound on "
                f"the true total: supplying the missing prices can only raise "
                f"it, and no assignment to them brings the plan back under "
                f"budget. The lower bound alone therefore settles the "
                f"question, and partial evidence is enough for VIOLATED.",
                elements=known_indices,
                source_values=source_values,
            )

        # -- UNDECIDABLE: the gap could go either way -----------------------
        if not complete:
            return self._verdict(
                VerdictState.UNDECIDABLE,
                f"{len(missing_indices)} of {len(plan.activities)} "
                f"activity(ies) declare no cost, and the known subtotal of "
                f"{known_sum} {limit.currency} does not exceed the budget of "
                f"{limit_amount} {limit.currency}. That subtotal is only a "
                f"lower bound and the unpriced items may cost anything, so "
                f"whether the true total stays within budget is not "
                f"established. The mirror of the lower-bound inference is "
                f"unsound: folding this into SATISFIED would reward omitting "
                f"the expensive items.",
                elements=missing_indices,
                source_values=source_values,
            )

        # -- fully priced: a plain comparison -------------------------------
        all_indices = list(range(len(plan.activities)))
        if known_sum > limit_amount:
            return self._verdict(
                VerdictState.VIOLATED,
                f"All {len(all_indices)} activity(ies) carry a cost and they "
                f"total {known_sum} {limit.currency}, exceeding the budget of "
                f"{limit_amount} {limit.currency}. No price is missing, so "
                f"this is an exact comparison rather than an inference from a "
                f"lower bound.",
                elements=all_indices,
                source_values=source_values,
            )
        return self._verdict(
            VerdictState.SATISFIED,
            f"All {len(all_indices)} activity(ies) carry a cost and they "
            f"total {known_sum} {limit.currency}, within the budget of "
            f"{limit_amount} {limit.currency}. Because no price is missing "
            f"the sum is the true total rather than a lower bound, so the "
            f"comparison decides the constraint outright.",
            elements=all_indices,
            source_values=source_values,
        )
