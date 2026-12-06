"""Budget constraints, with lower-bound inference from partial evidence.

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

That premise is checked here rather than assumed. ``Money.amount`` is
``Decimal | None`` with no floor, so for a while the sentence above was an
assertion in a docstring and nothing more: a plan stating ``[1500, None]``
against a limit of 1200 was reported ``VIOLATED``, which is simply wrong if
the unpriced item is a −400 refund. Any negative amount now lands in
``ERROR`` alongside ``NaN`` — present, stated, and not a cost — because with
one below zero the known subtotal stops bounding anything and the ruling it
licenses stops being sound. A negative *limit* is ``ERROR`` for the mirror
reason: no itinerary can spend less than nothing, so ``VIOLATED`` would
describe the plan when the fault is in the ceiling it was handed.

The premise is deliberately **not** enforced on ``Money`` itself.
``scaffold-v1`` is frozen, and its schema text never tells a model that costs
must be non-negative; rejecting −400 at parse time would charge a model with
``PARSE_FAIL`` for breaking a rule it was never given, which is the kind of
misattribution this package exists to object to.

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

The module holds two constraints rather than one, because there are two
questions and they are not the same question. :class:`BudgetTotal` compares
spending against the envelope the plan declared for itself;
:class:`BudgetConformance` compares it against a limit supplied by the caller
and never looks at ``plan.budget`` at all. They share this module so that the
asymmetry is visible in one place, and share ``_amount_of`` and
:data:`MISSING` so that a reader holding both verdicts for one plan does not
have to translate between two evidence formats.
"""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
from typing import Final

from tripverify.constraints.base import Constraint
from tripverify.models import Activity, Money, Plan
from tripverify.providers import Provider
from tripverify.verdict import Evidence, Verdict, VerdictState

__all__ = ["MISSING", "BudgetConformance", "BudgetTotal"]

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


def _verdict_for(
    constraint_id: str,
    state: VerdictState,
    rationale: str,
    *,
    elements: list[int] | None = None,
    source_values: dict[str, str] | None = None,
) -> Verdict:
    """Assemble a verdict in the shared evidence shape.

    Both budget constraints route every return through here, so the two
    verdicts a caller gets for one plan are directly comparable: same keying of
    ``source_values``, same :data:`MISSING` marker, same empty-rather-than-null
    defaults.
    """
    return Verdict(
        constraint_id,
        state,
        Evidence(
            elements=[] if elements is None else elements,
            source_values={} if source_values is None else source_values,
            rationale=rationale,
            provider_version=None,
        ),
    )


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
        return _verdict_for(
            self.constraint_id,
            state,
            rationale,
            elements=elements,
            source_values=source_values,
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
        if limit_amount < _ZERO:
            return self._verdict(
                VerdictState.ERROR,
                f"The budget is negative ({limit_amount} {limit.currency}), "
                f"which no budget is. Spending cannot fall below zero, so no "
                f"itinerary whatsoever could meet such a ceiling, and "
                f"VIOLATED would describe the plan when the fault is in the "
                f"ceiling it was handed. The figure is present and malformed, "
                f"so this is ERROR.",
                source_values={_LIMIT_KEY: str(limit_amount)},
            )


        source_values: dict[str, str] = {}
        known_indices: list[int] = []
        missing_indices: list[int] = []
        foreign: dict[str, str] = {}
        unusable: dict[str, str] = {}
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
                unusable[key] = str(amount)
                continue
            if amount < _ZERO:
                # The partial-evidence ruling below is licensed by one
                # premise: costs do not go down. A stated negative withdraws
                # it, so the amount is unusable rather than merely surprising.
                unusable[key] = str(amount)
                continue
            currency = _currency_of(activity)
            if currency is not None and currency != limit.currency:
                foreign[key] = f"{amount} {currency}"
                continue
            known_sum += amount

        source_values[_LIMIT_KEY] = f"{limit_amount} {limit.currency}"

        # -- ERROR: the data cannot be compared at all ----------------------
        if unusable:
            return self._verdict(
                VerdictState.ERROR,
                "One or more activity costs cannot be summed -- either not "
                "finite (NaN/Infinity), or negative, which no cost is -- so "
                "no total can be compared with the budget: "
                + ", ".join(f"{k}={v}" for k, v in sorted(unusable.items()))
                + ". These amounts were stated, merely not as usable costs, "
                "so this is malformed data (ERROR) rather than absent data "
                "(UNDECIDABLE). A negative belongs here rather than in the "
                "sum because the partial-evidence ruling rests on costs being "
                "non-negative: with one of them below zero the known subtotal "
                "stops being a lower bound on the true total, and the "
                "VIOLATED it licenses stops being sound.",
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


class BudgetConformance(Constraint):
    """Total declared spending must not exceed the limit the caller imposed.

    This is :class:`BudgetTotal` with one thing changed, and the change is the
    entire point: the limit comes from ``limit``, and ``plan.budget`` is never
    consulted — not as a value, not as a precondition, not as a fallback.

    The asymmetry is deliberate. ``BudgetTotal`` audits a plan against *its own
    claim*: it answers "is this plan internally consistent — does it spend what
    it said it would?", and so it is right for that constraint to prefer the
    plan's own figure. ``BudgetConformance`` audits a plan against *the query's
    requirement*: it answers "did this obey the budget the traveller asked
    for?". Running both on one plan is the intended use, because those are two
    different questions and a plan can pass either one while failing the other.

    A pilot run is why this class exists. A task stating a ceiling of 1200 CNY
    was answered by a plan that declared a 5000 CNY budget for itself and spent
    3000; ``budget_total`` reported ``SATISFIED``, correctly under its own
    contract. The thing under test was supplying the standard it was judged
    against, which is no test at all. A caller that wants the traveller's
    ceiling enforced must state it here, where the plan cannot reach it.

    Two boundaries differ in justification from ``BudgetTotal`` even though
    they share its answer:

    * **``limit=None`` → ``NOT_APPLICABLE``.** No external budget was imposed,
      so there is no conformance requirement to meet. This is a statement that
      the question does not arise, not that it could not be answered — and it
      is what makes the class instantiable with no arguments, so the entry
      point registry can materialise it.
    * **Empty itinerary → ``NOT_APPLICABLE``**, matching ``BudgetTotal``, even
      though 0 ≤ limit is literally true. ``SATISFIED`` would make "plan
      nothing" the cheapest route to a clean budget score, which is the
      rewarded-withholding defect this library exists to measure. Noticing
      that the itinerary is empty is ``required_poi``'s job and day coverage's.

    A limit of exactly ``0`` is a real requirement ("this trip must cost
    nothing") and is honoured as one: a positive spend violates it and an
    all-free itinerary satisfies it. It must never be mistaken for an absent
    limit, which is why every test for absence here is ``is None`` and never a
    truth test.
    """

    constraint_id: str = "budget_conformance"

    def __init__(self, limit: Money | None = None) -> None:
        self.limit = limit

    # -- verdict construction ----------------------------------------------

    def _verdict(
        self,
        state: VerdictState,
        rationale: str,
        *,
        elements: list[int] | None = None,
        source_values: dict[str, str] | None = None,
    ) -> Verdict:
        return _verdict_for(
            self.constraint_id,
            state,
            rationale,
            elements=elements,
            source_values=source_values,
        )

    # -- the check itself ---------------------------------------------------

    def check(self, plan: Plan, providers: Mapping[str, Provider]) -> Verdict:
        """Judge total spending against the externally imposed limit.

        Evaluated in the order mandated by the specification:
        ``NOT_APPLICABLE`` → ``ERROR`` → partial-evidence ruling →
        ``UNDECIDABLE`` → ``SATISFIED`` / ``VIOLATED``.
        """
        limit = self.limit
        if limit is None or limit.amount is None:
            return self._verdict(
                VerdictState.NOT_APPLICABLE,
                "No budget limit was imposed on this plan from outside, so "
                "there is no conformance requirement and the constraint does "
                "not apply. The plan's own declared budget is deliberately "
                "not used in its place: a plan that sets its own ceiling has "
                "not been held to anyone else's, and auditing it against its "
                "own figure is what budget_total is for.",
            )

        if not plan.activities:
            return self._verdict(
                VerdictState.NOT_APPLICABLE,
                "The itinerary is empty, so there is no spending to audit and "
                "nothing that could exceed the imposed limit; the constraint "
                "does not apply. This is deliberately not SATISFIED even "
                "though zero spending is within any non-negative limit: a "
                "plan that spent nothing because it planned nothing must not "
                "earn a clean budget score, which would make the empty "
                "itinerary the cheapest way past this check.",
            )

        limit_amount: Decimal = limit.amount
        if not limit_amount.is_finite():
            return self._verdict(
                VerdictState.ERROR,
                f"The imposed budget limit is not a finite number "
                f"({limit_amount}), so no total can meaningfully be compared "
                f"against it. The figure is present but malformed, which is "
                f"ERROR rather than UNDECIDABLE: the fault is in the "
                f"configuration supplied, not in a fact nobody supplied.",
                source_values={_LIMIT_KEY: str(limit_amount)},
            )
        if limit_amount < _ZERO:
            return self._verdict(
                VerdictState.ERROR,
                f"The budget is negative ({limit_amount} {limit.currency}), "
                f"which no budget is. Spending cannot fall below zero, so no "
                f"itinerary whatsoever could meet such a ceiling, and "
                f"VIOLATED would describe the plan when the fault is in the "
                f"ceiling it was handed. The figure is present and malformed, "
                f"so this is ERROR.",
                source_values={_LIMIT_KEY: str(limit_amount)},
            )


        source_values: dict[str, str] = {}
        known_indices: list[int] = []
        missing_indices: list[int] = []
        foreign: dict[str, str] = {}
        unusable: dict[str, str] = {}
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
                unusable[key] = str(amount)
                continue
            if amount < _ZERO:
                # The partial-evidence ruling below is licensed by one
                # premise: costs do not go down. A stated negative withdraws
                # it, so the amount is unusable rather than merely surprising.
                unusable[key] = str(amount)
                continue
            currency = _currency_of(activity)
            if currency is not None and currency != limit.currency:
                foreign[key] = f"{amount} {currency}"
                continue
            known_sum += amount

        source_values[_LIMIT_KEY] = f"{limit_amount} {limit.currency}"

        # -- ERROR: the data cannot be compared at all ----------------------
        if unusable:
            return self._verdict(
                VerdictState.ERROR,
                "One or more activity costs cannot be summed -- either not "
                "finite (NaN/Infinity), or negative, which no cost is -- so "
                "no total can be compared with the imposed limit: "
                + ", ".join(f"{k}={v}" for k, v in sorted(unusable.items()))
                + ". These amounts were stated, merely not as usable costs, "
                "so this is malformed data (ERROR) rather than absent data "
                "(UNDECIDABLE). A negative belongs here rather than in the "
                "sum because the partial-evidence ruling rests on costs being "
                "non-negative: with one of them below zero the known subtotal "
                "stops being a lower bound on the true total, and the "
                "VIOLATED it licenses stops being sound.",
                elements=known_indices,
                source_values=source_values,
            )
        if foreign:
            return self._verdict(
                VerdictState.ERROR,
                f"Currency mismatch: the imposed limit is denominated in "
                f"{limit.currency}, but "
                + ", ".join(f"{k}={v}" for k, v in sorted(foreign.items()))
                + ". The judgement kernel performs no network access and "
                "therefore holds no exchange rate, so the amounts cannot be "
                "made commensurable. Nothing is absent here -- the plan "
                "asserted an amount incommensurable with the requirement -- "
                "so this is ERROR, not UNDECIDABLE, which the scoped "
                "convention would quietly drop from the denominator.",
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
                f"{known_sum} {limit.currency}, above the imposed limit of "
                f"{limit_amount} {limit.currency}, while "
                f"{len(missing_indices)} activity(ies) remain unpriced. Costs "
                f"are non-negative, so the known subtotal is a lower bound on "
                f"the true total: supplying the missing prices can only raise "
                f"it, and no assignment to them brings the plan back within "
                f"the limit. The lower bound alone therefore settles the "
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
                f"{known_sum} {limit.currency} does not exceed the imposed "
                f"limit of {limit_amount} {limit.currency}. That subtotal is "
                f"only a lower bound and the unpriced items may cost "
                f"anything, so whether the plan conforms to the limit is not "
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
                f"total {known_sum} {limit.currency}, exceeding the imposed "
                f"limit of {limit_amount} {limit.currency}. No price is "
                f"missing, so this is an exact comparison rather than an "
                f"inference from a lower bound. The plan's own declared "
                f"budget, whatever it says, did not enter this comparison.",
                elements=all_indices,
                source_values=source_values,
            )
        return self._verdict(
            VerdictState.SATISFIED,
            f"All {len(all_indices)} activity(ies) carry a cost and they "
            f"total {known_sum} {limit.currency}, within the imposed limit of "
            f"{limit_amount} {limit.currency}. Because no price is missing "
            f"the sum is the true total rather than a lower bound, so the "
            f"comparison decides the constraint outright.",
            elements=all_indices,
            source_values=source_values,
        )
