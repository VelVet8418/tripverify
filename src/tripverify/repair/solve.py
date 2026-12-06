"""``repair()``: the cheapest edit set that makes a plan verify, reproducibly.

How the answer is found
-----------------------
:func:`repair` builds the model (:mod:`tripverify.repair.model`), assumes the
plan's *requirements* (and nothing else, so the solver is free to drop an
activity when that is the cheapest fix), and solves for the minimum total edit
cost. That cost is the optimum of a minimum weighted MCS: the cheapest set of
"keep this field as written" wishes that has to be given up.

Why sequential solves
---------------------
Several repairs often tie on cost, and which one CP-SAT returns is not
something a seed should be trusted to settle. So ties are broken by us, with
**further solves, each constrained to the previous optimum**, rather than a
weighted sum of objectives. A scalarised ``primary * M + secondary`` is one
arithmetic slip from letting the tie-break change which repair is cheapest, and
that slip yields a wrong answer rather than an error. The sequential form
cannot do that: each later solve is pinned to ``previous == optimum``, so
whatever it returns has minimum cost by construction.

1. **Cost.** Minimise the weighted edit cost.
2. **Later stops.** Minimise ``sum(edited_i * (n - i))`` over the modelled
   activities in plan order: among equal-cost repairs, edit the later
   activities and leave the start of the itinerary alone. **That is a human
   preference, not a mathematical necessity**; a different rule would be
   equally defensible.
3. **Canonical placement** (:func:`_canonical`). Mirrored repairs, such as
   "B at 09:00 and C at 11:00" versus the reverse, tie on 1 and 2 and were
   measured to flip with the seed. Keep stops rather than drop them, then place
   them as early on the trip as possible. Arbitrary but fixed.

What is and is not guaranteed
-----------------------------
* The **cost** is the optimum, and :attr:`RepairResult.proven_minimal` is
  ``status == OPTIMAL`` and nothing else. A ``FEASIBLE`` result is a repair
  that works, not one shown to be the smallest, and it is never described as
  minimal. On a timeout there may be a repair, or none at all.
* Tie-breaking is applied only when the cost solve proved optimality, and
  each stage only if it finishes (``OPTIMAL``) inside what remains of
  ``max_seconds``. Otherwise the last completed stage's repair is returned:
  still of minimum cost, but less fully tie-broken.
* If two repairs tie on **all three** objectives (rare: it takes distinct
  placements with equal weighted position sums), which one comes back is
  CP-SAT's choice. It is stable for a given OR-Tools build (``num_workers = 1`` and an
  explicit ``random_seed`` on every solve; the tests pin same-process
  repeatability, which is what a test can actually check) and is **not
  guaranteed across OR-Tools versions**. That is why
  :attr:`RepairResult.solver_version` is recorded.
* ``max_seconds`` bounds the cost solve; the tie-break solves share whatever
  is left of it. The returned ``solve_seconds`` is the wall time of all of them.
"""

from __future__ import annotations

import time
from datetime import time as dtime
from importlib.metadata import version
from typing import Any, Final

from ortools.sat.python import cp_model

from tripverify.constraints.temporal import MINUTES_PER_DAY
from tripverify.models import Activity, Plan
from tripverify.repair.core import CoreSearchTimeout, extract_conflict
from tripverify.repair.edits import Edit, EditKind, RepairResult
from tripverify.repair.model import RepairModel, build
from tripverify.repair.weights import EditWeights

__all__ = ["InconsistentModelError", "repair"]

#: Below this, a tie-break solve is not worth starting: CP-SAT needs a moment
#: just to load the model, and a solve with no time cannot prove anything.
_MIN_TIEBREAK_SECONDS: Final[float] = 0.05


class InconsistentModelError(RuntimeError):
    """The repair solve and the explanation solve disagree about feasibility.

    The repair solve assumes only the requirements and proved the model
    infeasible. The explanation assumes the requirements *and* the keeps, a
    superset, so it cannot be satisfiable. If it is, the model is defective.
    Like ``EmptyCoreError`` this is our bug and not the caller's input, so it
    is raised rather than reported as an empty explanation.
    """


def _solver_version() -> str:
    """The installed OR-Tools version, read from package metadata, not hardcoded."""
    return version("ortools")


def _clock(minute: int) -> str:
    return f"{minute // 60:02d}:{minute % 60:02d}"


def _as_time(minute: int) -> dtime:
    minute %= MINUTES_PER_DAY
    return dtime(minute // 60, minute % 60)


def _minute(t: dtime) -> int:
    return t.hour * 60 + t.minute


def _solver(max_seconds: float, seed: int) -> cp_model.CpSolver:
    """A solver configured the same way every time: single worker, fixed seed."""
    solver = cp_model.CpSolver()
    # Parallel CP-SAT is nondeterministic and reproducibility is the project's
    # headline claim, so this is not a tuning knob.
    solver.parameters.num_workers = 1
    solver.parameters.random_seed = seed
    solver.parameters.max_time_in_seconds = max_seconds
    return solver


def _add_tiebreak(rm: RepairModel, plan: Plan) -> Any:
    """Add the ``edited`` indicators and return the tie-break expression.

    ``edited[k]`` is only bounded *below* by the conditions that make an
    activity count as edited (dropped, moved, or on another day). Minimising a
    positively weighted sum of them drives each to exactly that disjunction,
    so no upper-bound constraint is needed, and none can disagree with it.
    """
    model = rm.model
    n = len(rm.starts)
    terms: list[Any] = []
    for k, index in enumerate(rm.activity_indices):
        edited = model.new_bool_var(f"edited_{k}")
        model.add_implication(rm.dropped[k], edited)
        # shift > 0  =>  edited, written as: shift == 0 unless edited.
        model.add(rm.shifts[k] == 0).only_enforce_if(edited.Not())
        original_day = plan.activities[index].day
        for day, lit in rm.day_literals[k].items():
            if day != original_day:
                model.add_implication(lit, edited)
        terms.append((n - k) * edited)
    return sum(terms) if terms else 0


#: Larger than any plausible sum of trip-relative positions, so that "keep the
#: stop rather than drop it" outranks every position preference below it.
_DROP_LAST: Final[int] = 10**9


def _canonical(rm: RepairModel) -> Any:
    """A fixed total preference over placements, used only to break ties.

    The cost and the later-stops preference leave one thing open: mirrored
    placements such as "B at 09:00 and C at 11:00" versus "B at 11:00 and C at
    09:00" tie on both, and a seed would then decide. This objective settles
    it: among everything still tied, keep stops rather than drop them, then
    place stops as early on the trip as possible, weighting later stops more.
    It is arbitrary but fixed, which is all a tie-break needs to be. It is
    minimised last and under the optimum of both earlier objectives, so like
    them it can only choose, never trade cost for preference.
    """
    terms: list[Any] = []
    for k in range(len(rm.starts)):
        day = sum(d * lit for d, lit in rm.day_literals[k].items())
        position = (day - 1) * MINUTES_PER_DAY + rm.starts[k]
        terms.append(_DROP_LAST * rm.dropped[k] + (k + 1) * position)
    return sum(terms) if terms else 0


def _read(
    plan: Plan,
    rm: RepairModel,
    solver: cp_model.CpSolver,
    weights: EditWeights,
) -> tuple[list[Edit], Plan]:
    """Turn a solution into edits and the plan they produce.

    Every lookup goes through ``rm.activity_indices``: ``rm.starts[k]`` belongs
    to ``plan.activities[rm.activity_indices[k]]``, not to ``activities[k]``,
    because an activity with unknown times has no entry in the model's lists.
    """
    activities: list[Activity] = list(plan.activities)
    removed: set[int] = set()
    edits: list[Edit] = []

    for k, index in enumerate(rm.activity_indices):
        original = plan.activities[index]
        assert original.start is not None and original.end is not None  # modelled
        old_start = _minute(original.start)

        if solver.boolean_value(rm.dropped[k]):
            removed.add(index)
            edits.append(
                Edit(
                    kind=EditKind.DROP_ACTIVITY,
                    activity_index=index,
                    poi_name=original.poi_name,
                    before=(
                        f"day {original.day} {_clock(old_start)}-"
                        f"{_clock(_minute(original.end))}"
                    ),
                    after=None,
                    cost=weights.drop_activity,
                )
            )
            continue

        new_start = solver.value(rm.starts[k])
        new_day = next(
            d for d, lit in rm.day_literals[k].items() if solver.boolean_value(lit)
        )
        update: dict[str, Any] = {}

        if new_start != old_start:
            update["start"] = _as_time(new_start)
            update["end"] = _as_time(new_start + rm.durations[k])
            edits.append(
                Edit(
                    kind=EditKind.SHIFT_TIME,
                    activity_index=index,
                    poi_name=original.poi_name,
                    before=_clock(old_start),
                    after=_clock(new_start),
                    cost=abs(new_start - old_start) * weights.shift_per_minute,
                )
            )
        if new_day != original.day:
            update["day"] = new_day
            edits.append(
                Edit(
                    kind=EditKind.CHANGE_DAY,
                    activity_index=index,
                    poi_name=original.poi_name,
                    before=f"day {original.day}",
                    after=f"day {new_day}",
                    cost=weights.change_day,
                )
            )
        if update:
            # An unedited activity is carried over untouched, sub-minute
            # precision included; only edited ones are rewritten.
            activities[index] = original.model_copy(update=update)

    repaired = Plan(
        days=plan.days,
        budget=plan.budget,
        activities=[a for i, a in enumerate(activities) if i not in removed],
    )
    return edits, repaired


def _failure(
    plan: Plan,
    rm: RepairModel,
    weights: EditWeights,
    status: str,
    seconds: float,
    seed: int,
    max_seconds: float,
) -> RepairResult:
    """An infeasible or undecided result; infeasible ones explain themselves.

    When the solver *proved* infeasibility the conflict core is extracted here,
    always and not on request: a refusal with no reason attached is the failure
    this project exists to object to. It costs extra solves, but only on a path
    that is rare and is exactly where the information is worth paying for.

    Three outcomes of the extraction, none of which becomes an empty core:

    * a core: ``conflict_core`` and ``conflict_proven_minimal`` are filled;
    * :class:`~tripverify.repair.core.CoreSearchTimeout`: the plan is still
      proven infeasible, but the reason was not found in time. The result says
      so in ``conflict_unavailable``;
    * :class:`~tripverify.repair.core.EmptyCoreError`, or an explanation that
      finds nothing to explain: defects in the model, raised.

    ``UNKNOWN`` (no solution and no proof within the limit) is not explained:
    nothing was shown to be infeasible, so there is no conflict to report.
    Each of the two explanation phases is allowed ``max_seconds``.
    """
    started = time.perf_counter()
    conflict_core: list[str] = []
    proven: bool | None = None
    unavailable: str | None = None
    if status == "INFEASIBLE":
        try:
            # A model of its own, never ``rm``: by now ``rm`` carries the repair
            # solve's assumptions and objective, and explaining *that* returns
            # a different, larger core than the plan's own conflict.
            conflict = extract_conflict(
                build(plan, weights), seed, max_seconds, shrink_seconds=max_seconds
            )
        except CoreSearchTimeout as exc:
            unavailable = str(exc)
        else:
            if not conflict.labels:
                raise InconsistentModelError(
                    "The repair solve proved the plan infeasible, but the "
                    "explanation solve (a superset of its assumptions) found "
                    "it satisfiable. The model is defective."
                )
            conflict_core = list(conflict.labels)
            proven = conflict.proven_minimal
    return RepairResult(
        feasible=False,
        proven_minimal=False,
        edits=[],
        total_cost=0,
        repaired_plan=None,
        exclusions=rm.exclusions,
        conflict_core=conflict_core,
        conflict_proven_minimal=proven,
        conflict_unavailable=unavailable,
        weights=weights,
        solve_seconds=seconds + (time.perf_counter() - started),
        status=status,
        solver_version=_solver_version(),
    )


def repair(
    plan: Plan,
    weights: EditWeights | None = None,
    max_seconds: float = 10.0,
    seed: int = 0,
) -> RepairResult:
    """The cheapest set of edits that makes ``plan`` verify; see the module docs.

    Returns a :class:`RepairResult`. ``edits == []`` means the plan needed
    nothing and ``repaired_plan == plan``. ``feasible=False`` means no edit set
    works (``status == "INFEASIBLE"``) or none was found in time
    (``status == "UNKNOWN"``); neither carries a plan. A proven-infeasible
    result carries its ``conflict_core`` and whether that core is
    ``conflict_proven_minimal``; see :func:`_failure` for what happens when the
    explanation cannot be produced.

    ``max_seconds`` must be positive. ``seed`` and ``weights`` are recorded in
    (or alongside) the result; two calls with the same arguments in the same
    OR-Tools build return the same repair.
    """
    if not max_seconds > 0:
        raise ValueError(f"max_seconds must be positive, got {max_seconds!r}")
    weights = weights if weights is not None else EditWeights()

    rm = build(plan, weights)
    # Requirements only: the keeps stay free so that dropping is possible.
    rm.model.add_assumptions(rm.assumptions)
    cost: Any = sum(var * w for var, w in rm.penalties) if rm.penalties else 0
    rm.model.minimize(cost)

    started = time.perf_counter()
    solver = _solver(max_seconds, seed)
    status = solver.solve(rm.model)
    status_name = solver.status_name(status)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        # INFEASIBLE, or UNKNOWN with no solution found in time.
        return _failure(
            plan,
            rm,
            weights,
            status_name,
            time.perf_counter() - started,
            seed,
            max_seconds,
        )

    best = solver
    if status == cp_model.OPTIMAL:
        # Further solves, each pinned to the previous optimum, so each can only
        # choose among repairs the stages before it found equally good. They
        # are skipped when the cost solve was not proven optimal (there is then
        # no optimum to pin to) and when time has run out.
        previous: Any = cost
        pinned = round(solver.objective_value)
        for objective in (_add_tiebreak(rm, plan), _canonical(rm)):
            remaining = max_seconds - (time.perf_counter() - started)
            if remaining < _MIN_TIEBREAK_SECONDS:
                break
            rm.model.add(previous == pinned)
            rm.model.minimize(objective)
            stage = _solver(remaining, seed)
            if stage.solve(rm.model) != cp_model.OPTIMAL:
                break  # keep the last fully tie-broken answer
            best, previous = stage, objective
            pinned = round(stage.objective_value)

    elapsed = time.perf_counter() - started
    edits, repaired = _read(plan, rm, best, weights)
    return RepairResult(
        feasible=True,
        # The claim is about the cost solve; the tie-break never relaxes it.
        proven_minimal=status == cp_model.OPTIMAL,
        edits=edits,
        total_cost=sum(e.cost for e in edits),
        repaired_plan=repaired,
        exclusions=rm.exclusions,
        weights=weights,
        solve_seconds=elapsed,
        status=status_name,
        solver_version=_solver_version(),
    )
