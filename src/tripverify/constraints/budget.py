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
                "计划未声明可比较的预算额度，总额约束不适用。",
            )

        if not plan.activities:
            # Review Focus #1: nothing was planned, so nothing was spent and
            # nothing can be audited. A pass here would reward omission.
            return self._verdict(
                VerdictState.NOT_APPLICABLE,
                "行程为空，没有任何消费可核对；按规格判 NOT_APPLICABLE，"
                "不得因“未花钱”而判 SATISFIED（空行程白拿满分即是省略攻击）。",
            )

        limit_amount: Decimal = limit.amount
        if not limit_amount.is_finite():
            return self._verdict(
                VerdictState.ERROR,
                f"预算额度不是有限数值（{limit_amount}），无法比较。",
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
                "存在非有限的金额（NaN/Infinity），求和无意义："
                + "，".join(f"{k}={v}" for k, v in sorted(non_finite.items())),
                elements=known_indices,
                source_values=source_values,
            )
        if foreign:
            return self._verdict(
                VerdictState.ERROR,
                f"币种不一致：预算以 {limit.currency} 计价，但 "
                + "，".join(f"{k}={v}" for k, v in sorted(foreign.items()))
                + "。判定内核不接入汇率，无法换算；这是数据自相矛盾而非数据缺失，"
                "故判 ERROR 而非 UNDECIDABLE。",
                elements=known_indices,
                source_values=source_values,
            )

        source_values[_KNOWN_SUBTOTAL_KEY] = f"{known_sum} {limit.currency}"
        complete = not missing_indices

        # -- partial evidence: the lower bound may already settle it --------
        if not complete and known_sum > limit_amount:
            return self._verdict(
                VerdictState.VIOLATED,
                f"已知 {len(known_indices)} 项费用合计 {known_sum} "
                f"{limit.currency}，已超出预算 {limit_amount} "
                f"{limit.currency}；尚有 {len(missing_indices)} 项费用缺失，"
                "但费用非负，已知项之和即总额下界，补齐只会更高，"
                "故凭下界即可定判 VIOLATED。",
                elements=known_indices,
                source_values=source_values,
            )

        # -- UNDECIDABLE: the gap could go either way -----------------------
        if not complete:
            return self._verdict(
                VerdictState.UNDECIDABLE,
                f"{len(missing_indices)} 项活动未提供费用，已知项合计 "
                f"{known_sum} {limit.currency} 未超出预算 {limit_amount} "
                f"{limit.currency}；缺失项金额任意，无法判定总额是否超支。"
                "不得折叠为 SATISFIED。",
                elements=missing_indices,
                source_values=source_values,
            )

        # -- fully priced: a plain comparison -------------------------------
        all_indices = list(range(len(plan.activities)))
        if known_sum > limit_amount:
            return self._verdict(
                VerdictState.VIOLATED,
                f"全部 {len(all_indices)} 项费用已知，合计 {known_sum} "
                f"{limit.currency}，超出预算 {limit_amount} {limit.currency}。",
                elements=all_indices,
                source_values=source_values,
            )
        return self._verdict(
            VerdictState.SATISFIED,
            f"全部 {len(all_indices)} 项费用已知，合计 {known_sum} "
            f"{limit.currency}，未超出预算 {limit_amount} {limit.currency}。",
            elements=all_indices,
            source_values=source_values,
        )
