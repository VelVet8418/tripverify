"""Plan -> CP-SAT model: the kernel's rules, restated as constraints.

This module is an *encoding* of what ``temporal_consistency`` and
``budget_total`` check. It is not a second opinion about them. The rule it
follows whenever a case is unclear is **model exactly what the kernel checks,
no more and no less**: modelling less returns a repair that still fails
verification, and modelling more invents edits nobody asked for. Every
decision below that looks arbitrary was settled by reading the checkers (or by
asking them), and the round-trip tests in this task and in Task 5 hold the two
statements together.

Why every requirement sits behind an assumption literal
-------------------------------------------------------
Measured: a requirement enforced unconditionally makes the model infeasible
without reference to any assumption, and
``sufficient_assumptions_for_infeasibility()`` then returns an **empty list**,
so the explanation fails silently. Therefore each requirement here is guarded
by a literal that a caller asserts with ``add_assumptions`` (or fixes to true):

* *requirements* (``RepairModel.assumptions``) -- "X must not overlap any other
  activity", "X must have a possible time window", "the total must stay within
  the budget". These are what the plan must satisfy;
* *keeps* (``RepairModel.keeps``) -- "X must stay in the plan". These are the
  soft side of the MCS: dropping is allowed at a price, so they are the
  literals a conflict core is allowed to blame.

The two sets are used differently and mixing them up is the one way to misuse
this model:

* **to repair**, assume the *requirements* only and leave the keeps free; the
  solver may then drop an activity when that is cheapest;
* **to explain**, assume the requirements *and* the keeps (see
  :attr:`RepairModel.explanation_assumptions`); an infeasible answer then says
  which requirements cannot hold for the activities the traveller wants to
  keep. Without the keeps the model is always feasible (drop everything), so
  there would never be anything to explain.

Variable domains never imply a contradiction on their own: each start's domain
contains the activity's original start and each day domain contains its
original day, so with no assumptions the model is satisfiable by construction.

Why one ``add_no_overlap`` over optional intervals
--------------------------------------------------
Measured: the pairwise encoding with ``only_enforce_if`` did not finish in 300
seconds at n=40; the native interval form solves n=20 in 286 ms. The interval
form is also what satisfies the assumption rule above, because each interval
carries a presence literal and "present" is exactly "day chosen, activity
kept, and its no-overlap requirement assumed".

There is **one** ``add_no_overlap``, over every interval on the trip-relative
minute axis ``(day - 1) * 1440 + minute``, rather than one per day. That is
what the kernel does: a cross-midnight window runs into the next day and
collides with an early activity there, which per-day bucketing would miss (the
kernel's own docstring makes the same point).

Why start times are quantised to ``grid_minutes``
-------------------------------------------------
Measured (see :class:`~tripverify.repair.weights.EditWeights`): a minute-level
grid 6550 ms, a 15-minute grid 286 ms at n=20, identical optimum. A start's
domain is therefore the multiples of the grid (``start == slot * grid`` with
``slot`` the decision), **plus the activity's own original start**. The
addition matters: if a plan says 10:07 and 10:07 were unreachable, the layer
would invent a shift for a plan the verifier considers clean. The grid is a
search-space device, never a reason to edit.

What the kernel checks, as encoded here
---------------------------------------
* ``start``/``end`` of ``None`` -> the activity is **excluded**, not placed and
  not dropped (the kernel says ``UNDECIDABLE`` and ignores it for overlaps).
  It still has a price, so its known cost counts towards the budget as a
  constant, exactly as the kernel's sum counts it.
* A window is *malformed* when ``end == start`` or when ``end < start`` and the
  wrap exceeds :data:`~tripverify.constraints.temporal.MAX_CROSS_MIDNIGHT_MINUTES`.
  Shifting preserves duration, so no shift or day change can repair that; only
  dropping can. It gets a requirement literal that forces a drop, and no
  interval.
* Duration is preserved by every shift, so the start's upper bound is 1439 for
  windows that may cross midnight (<= 8 h) and ``1439 - duration`` for longer
  ones: a long window pushed past midnight would be re-read by the kernel as an
  over-long wrap and become malformed.
* Day domain: ``{1..plan.days}`` plus the original day, because ``Plan``
  accepts an activity on day 7 of a two-day plan and the kernel does not call
  that a violation.
* Budget: the kernel's rule is ``known_sum > limit`` -> ``VIOLATED``, **even
  when some prices are missing** (costs are non-negative, so the known subtotal
  is a lower bound). The model therefore enforces ``sum(known costs of kept
  activities) <= limit`` whenever a budget applies, and records an
  ``Exclusion`` for every price it does not have. That is not defaulting a
  missing price to zero: no value is invented, and the total stays unknowable
  (the best a repaired plan can reach is ``UNDECIDABLE``). A cost in a
  different currency, or one that is not a finite number, makes the kernel
  answer ``ERROR`` instead of judging the total, so it is excluded from the
  sum, reported, and the budget requirement is enforced only once every such
  activity has been dropped. A **negative** budget is deliberately not in
  that set: the kernel judges it ``VIOLATED`` (every completion exceeds a
  ceiling below zero, so the lower-bound ruling is sound), so the solver
  encodes it as a requirement, finds it unsatisfiable, and names it in the
  conflict core. Excluding it here was tried and reverted within the hour,
  because the round-trip tests immediately found the two statements of the
  rule disagreeing.
* No budget (``None``, amount ``None``, or an empty itinerary) -> the kernel
  says ``NOT_APPLICABLE`` and so no budget requirement and no cost exclusion
  is produced. A fallback ``limit`` passed to ``BudgetTotal(...)`` is a
  runtime option the plan does not carry; it is not modelled.

Costs are ``Decimal``; CP-SAT is integral. Amounts are scaled by a common power
of ten, so the comparison is exact. If the scaled values would not fit safely
in 64 bits, the budget is left out and every cost is reported as excluded.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Final

from ortools.sat.python import cp_model

from tripverify.constraints.temporal import (
    MAX_CROSS_MIDNIGHT_MINUTES,
    MINUTES_PER_DAY,
)
from tripverify.models import Plan
from tripverify.repair.edits import Exclusion
from tripverify.repair.weights import EditWeights

__all__ = ["RepairModel", "build"]

#: Last minute of a day. A start may be any minute of the day, the window may
#: spill into the next one.
_LAST_MINUTE: Final[int] = MINUTES_PER_DAY - 1

#: Scaled budget arithmetic must stay far from the int64 edge.
_MAX_SCALED: Final[int] = 2**60
_MAX_DECIMAL_DIGITS: Final[int] = 30


@dataclass(frozen=True)
class RepairModel:
    """A plan as a CP-SAT model, plus everything needed to read it back.

    The first block of fields is the interface Tasks 3 and 4 are written
    against; the second is what they need in order to turn a solution into
    edits without re-deriving it from the plan. All lists in the first two
    blocks are parallel and run over the **modelled** activities only, i.e.
    those with a start and an end; ``activity_indices[k]`` is the position of
    modelled activity ``k`` in ``plan.activities``.

    ``starts[k]``
        Start minute-of-day. Domain: the grid multiples plus the original.
    ``day_literals[k]``
        ``{day: BoolVar}``; true means "placed on that day". At most one is
        true, and none is true exactly when ``dropped[k]`` is.
    ``dropped[k]``
        True when the activity is removed. Equal to ``keeps[k].Not()``.
    ``assumptions``
        The requirement literals. **Assume these to repair.**
    ``keeps``
        One "stay in the plan" literal per modelled activity. **Add these to
        the requirements to explain** infeasibility; see the module docstring.
    ``penalties``
        ``(expression, weight)`` pairs whose weighted sum is the repair cost:
        the shift in minutes, each non-original day literal, each ``dropped``.
        No objective is set; the solver layer chooses how to minimise.
    ``shifts[k]``
        ``|starts[k] - original start|`` in minutes (zero when dropped).
    ``durations[k]``
        The window length in minutes that every shift preserves.
    ``labels``
        Literal proto index -> a sentence a person can read, for every literal
        in ``assumptions`` and ``keeps``.
    """

    model: cp_model.CpModel
    starts: list[cp_model.IntVar]
    day_literals: list[dict[int, cp_model.IntVar]]
    dropped: list[cp_model.IntVar]
    assumptions: list[cp_model.IntVar]
    penalties: list[tuple[Any, int]]
    exclusions: list[Exclusion]
    labels: dict[int, str]
    activity_indices: list[int]
    keeps: list[cp_model.IntVar]
    shifts: list[cp_model.IntVar]
    durations: list[int]

    @property
    def explanation_assumptions(self) -> list[cp_model.IntVar]:
        """Requirements plus keeps: the literals to assume to ask "why not?"."""
        return [*self.assumptions, *self.keeps]


def _minute(t: Any) -> int:
    """Minutes since midnight, discarding sub-minute precision as the kernel does."""
    return int(t.hour) * 60 + int(t.minute)


def _window(start_m: int, end_m: int) -> tuple[int, str | None]:
    """``(duration, problem)`` read exactly as the kernel's ``_project`` reads it."""
    if end_m > start_m:
        return end_m - start_m, None
    if end_m == start_m:
        return 0, "zero-length window: start equals end"
    duration = MINUTES_PER_DAY - start_m + end_m
    if duration > MAX_CROSS_MIDNIGHT_MINUTES:
        return duration, (
            f"read as cross-midnight it would last {duration} minutes, above "
            f"the {MAX_CROSS_MIDNIGHT_MINUTES // 60}h ceiling"
        )
    return duration, None


def _scaled(values: list[Decimal]) -> tuple[list[int], int] | None:
    """Exact integers for finite Decimals, as ``(scaled, factor)``; ``None`` if unsafe.

    ``Decimal.scaleb`` rounds to the context precision, so the scaling is done
    on the digit tuple instead; the comparison the kernel makes is exact and
    this must be too.
    """
    places = 0
    for v in values:
        if v == 0:
            continue
        exponent = v.as_tuple().exponent
        assert isinstance(exponent, int)  # finite
        if v.adjusted() > _MAX_DECIMAL_DIGITS or -exponent > _MAX_DECIMAL_DIGITS:
            return None
        places = max(places, -exponent)
    scaled: list[int] = []
    for v in values:
        if v == 0:
            scaled.append(0)
            continue
        sign, digits, exponent = v.as_tuple()
        assert isinstance(exponent, int)
        magnitude = int("".join(map(str, digits))) * 10 ** (exponent + places)
        scaled.append(-magnitude if sign else magnitude)
    if sum(abs(s) for s in scaled) > _MAX_SCALED:
        return None
    return scaled, 10**places


def build(plan: Plan, weights: EditWeights) -> RepairModel:
    """Encode ``plan`` for repair; see the module docstring for the semantics."""
    model = cp_model.CpModel()
    grid = weights.grid_minutes

    exclusions: list[Exclusion] = []
    labels: dict[int, str] = {}
    assumptions: list[cp_model.IntVar] = []
    keeps: list[cp_model.IntVar] = []
    starts: list[cp_model.IntVar] = []
    shifts: list[cp_model.IntVar] = []
    day_literals: list[dict[int, cp_model.IntVar]] = []
    dropped: list[cp_model.IntVar] = []
    durations: list[int] = []
    activity_indices: list[int] = []
    penalties: list[tuple[Any, int]] = []
    intervals: list[cp_model.IntervalVar] = []

    def requirement(name: str, text: str) -> cp_model.IntVar:
        lit = model.new_bool_var(name)
        assumptions.append(lit)
        labels[lit.index] = text
        return lit

    for index, activity in enumerate(plan.activities):
        if activity.start is None or activity.end is None:
            missing = "start" if activity.start is None else "end"
            both = activity.start is None and activity.end is None
            exclusions.append(
                Exclusion(
                    activity_index=index,
                    poi_name=activity.poi_name,
                    field=missing,
                    reason=(
                        f"The {'start and end times are' if both else missing + ' time is'}"
                        " unknown, so the activity cannot be placed on the "
                        "timeline. It is left out of the model and returned "
                        "unchanged; no time was assumed for it."
                    ),
                )
            )
            continue

        activity_indices.append(index)
        name = f"{activity.poi_name} [#{index}]"
        orig_start = _minute(activity.start)
        duration, problem = _window(orig_start, _minute(activity.end))
        durations.append(duration)

        # -- the start: grid multiples, plus the original so that "no change"
        # is always reachable at zero cost.
        if problem is not None:
            reachable = {orig_start}
        else:
            upper = _LAST_MINUTE
            if duration > MAX_CROSS_MIDNIGHT_MINUTES:
                upper = _LAST_MINUTE - duration
            reachable = {m for m in range(0, upper + 1, grid)} | {orig_start}
        start = model.new_int_var_from_domain(
            cp_model.Domain.from_values(sorted(reachable)), f"start_{index}"
        )
        starts.append(start)
        shift = model.new_int_var(0, _LAST_MINUTE, f"shift_{index}")
        model.add_abs_equality(shift, start - orig_start)
        shifts.append(shift)
        penalties.append((shift, weights.shift_per_minute))

        # -- keep / drop, and the day.
        keep = model.new_bool_var(f"keep_{index}")
        drop = model.new_bool_var(f"drop_{index}")
        model.add(keep + drop == 1)
        keeps.append(keep)
        labels[keep.index] = f"{name} must stay in the plan"
        dropped.append(drop)
        penalties.append((drop, weights.drop_activity))
        # A dropped activity has no meaningful start; pin it so the solution is
        # canonical rather than an arbitrary point of the domain.
        model.add(start == orig_start).only_enforce_if(drop)

        candidate_days = sorted({*range(1, plan.days + 1), activity.day})
        day_lits: dict[int, cp_model.IntVar] = {}
        for day in candidate_days:
            lit = model.new_bool_var(f"day_{index}_{day}")
            day_lits[day] = lit
            if day != activity.day:
                penalties.append((lit, weights.change_day))
        model.add(sum(day_lits.values()) == keep)
        day_literals.append(day_lits)

        # -- requirements on this activity.
        if problem is not None:
            window_ok = requirement(
                f"window_{index}",
                f"{name} must have a possible time window ({problem})",
            )
            # No shift or day change alters the duration, so only a drop helps.
            model.add_bool_or([drop]).only_enforce_if(window_ok)
            continue

        enforce = requirement(
            f"no_overlap_{index}",
            f"{name} must not overlap any other activity",
        )
        for day, day_lit in day_lits.items():
            present = model.new_bool_var(f"present_{index}_{day}")
            model.add_bool_and([day_lit, enforce]).only_enforce_if(present)
            model.add_bool_or([day_lit.Not(), enforce.Not()]).only_enforce_if(
                present.Not()
            )
            intervals.append(
                model.new_optional_fixed_size_interval_var(
                    start + (day - 1) * MINUTES_PER_DAY,
                    duration,
                    present,
                    f"window_{index}_{day}",
                )
            )

    if intervals:
        model.add_no_overlap(intervals)

    _add_budget(
        plan=plan,
        model=model,
        keeps=keeps,
        dropped=dropped,
        activity_indices=activity_indices,
        exclusions=exclusions,
        requirement=requirement,
    )
    exclusions.sort(key=lambda e: e.activity_index)

    return RepairModel(
        model=model,
        starts=starts,
        day_literals=day_literals,
        dropped=dropped,
        assumptions=assumptions,
        penalties=penalties,
        exclusions=exclusions,
        labels=labels,
        activity_indices=activity_indices,
        keeps=keeps,
        shifts=shifts,
        durations=durations,
    )


def _add_budget(
    *,
    plan: Plan,
    model: cp_model.CpModel,
    keeps: list[cp_model.IntVar],
    dropped: list[cp_model.IntVar],
    activity_indices: list[int],
    exclusions: list[Exclusion],
    requirement: Any,
) -> None:
    """Encode ``budget_total`` the way the kernel judges it, or record why not."""
    limit = plan.budget
    if limit is None or limit.amount is None or not plan.activities:
        return  # the kernel says NOT_APPLICABLE: nothing to model, nothing to report

    def exclude(index: int, reason: str) -> None:
        exclusions.append(
            Exclusion(
                activity_index=index,
                poi_name=plan.activities[index].poi_name,
                field="cost",
                reason=reason,
            )
        )

    if not limit.amount.is_finite():
        for index in range(len(plan.activities)):
            exclude(
                index,
                f"The plan's budget ({limit.amount}) is not a finite number, "
                "so no cost can be compared with it and the budget constraint "
                "is not enforced.",
            )
        return

    position = {index: k for k, index in enumerate(activity_indices)}
    known: dict[int, Decimal] = {}  # comparable, finite, stated costs
    incomparable: list[int] = []
    for index, activity in enumerate(plan.activities):
        cost = activity.cost
        if cost is None or cost.amount is None:
            exclude(
                index,
                "The cost is unknown and is not assumed to be zero. The known "
                "subtotal, a lower bound on the total, is still held to the "
                "budget, but satisfying it does not prove the budget holds: "
                "the true total may be higher than what was summed.",
            )
        elif not cost.amount.is_finite():
            incomparable.append(index)
            exclude(
                index,
                f"The cost ({cost.amount}) is not a finite number, which the "
                "kernel treats as malformed data; it is left out of the sum.",
            )
        elif cost.amount < 0:
            # The kernel refuses to judge a total containing a negative cost:
            # its lower-bound ruling rests on costs being non-negative, and one
            # below zero withdraws that premise, so ``budget_total`` answers
            # ERROR. This branch is the mirror of that refusal, and it was
            # missing for a few hours after the kernel gained it -- long enough
            # for the round-trip tests to find the gap. The solver summed the
            # negative into the requirement, found it unsatisfiable and called
            # the plan unrepairable, while the kernel was saying it could not
            # judge the budget at all. Two statements of one rule, disagreeing.
            incomparable.append(index)
            exclude(
                index,
                f"The cost ({cost.amount}) is negative, which the kernel "
                "treats as malformed data because its lower-bound ruling "
                "rests on costs being non-negative; it is left out of the sum.",
            )
        elif cost.currency != limit.currency:
            incomparable.append(index)
            exclude(
                index,
                f"The cost is in {cost.currency} but the budget is in "
                f"{limit.currency}; no exchange rate is available, so it is "
                "left out of the sum.",
            )
        else:
            known[index] = cost.amount

    scaled = _scaled([limit.amount, *known.values()])
    if scaled is None:
        for index in known:
            exclude(
                index,
                "The cost or budget has too many digits to encode exactly, so "
                "the budget constraint is not enforced.",
            )
        return
    (limit_scaled, *amounts_scaled), _ = scaled
    amount_of = dict(zip(known, amounts_scaled, strict=True))

    # An incomparable cost on an activity the model cannot touch (it has no
    # times, so it can never be dropped) keeps the kernel at ERROR for good:
    # there is no total to hold to the budget.
    if any(i not in position for i in incomparable):
        return

    terms: list[Any] = []
    constant = 0
    for index, amount in amount_of.items():
        if index in position:
            if amount:
                terms.append(amount * keeps[position[index]])
        else:
            constant += amount  # excluded activity: always in the plan

    conditions = [dropped[position[i]] for i in incomparable]
    if not terms and constant <= limit_scaled:
        return  # holds whatever the repair does; nothing to explain

    text = (
        f"The total cost must stay within the budget of "
        f"{limit.amount} {limit.currency}"
    )
    budget_ok = requirement("budget_total", text)
    if terms:
        model.add(sum(terms) + constant <= limit_scaled).only_enforce_if(
            [budget_ok, *conditions]
        )
    else:
        model.add_bool_or([]).only_enforce_if([budget_ok, *conditions])
