"""Conflict cores: why no repair exists, in sentences a person can read.

When no combination of edits makes a plan verify clean, the useful answer is
not "infeasible" but *which requirements cannot hold together* -- the plan's
**minimal unsatisfiable subset** (MUS), in the vocabulary of
``research/14_formal_repair.md`` section 2.C. This module asks CP-SAT for one
and maps it back through ``RepairModel.labels``; a core of bare proto indices
explains nothing.

What is assumed, and why
------------------------
To explain, the solver is given the requirements **and the keeps**
(:attr:`RepairModel.explanation_assumptions`). With only the requirements it
could always "resolve" a conflict by dropping every activity, the model would
be satisfiable, and there would be no core. Assuming the keeps asks the real
question: *for the stops the traveller wants to keep, which requirements
contradict each other?*

Three traps, and what is done about each
----------------------------------------
* **E3, the empty core -- reported, never returned.** If the model is infeasible
  yet ``sufficient_assumptions_for_infeasibility()`` is empty while assumptions
  were supplied, some requirement is being enforced outside its assumption
  literal. That is a defect in :func:`tripverify.repair.model.build`. Returning
  "no explanation available" would present a modelling error as a limitation of
  the solver, which is the same move as reporting a crash as missing data; the
  library exists to object to exactly that. :class:`EmptyCoreError` is raised.
* **E1, cores are not guaranteed minimal.** CP-SAT's core is "minimized" but not
  minimal. :func:`shrink` makes it so with the deletion algorithm (the simple
  form of QuickXplain): for each literal, re-solve without it; if the rest is
  still infeasible the literal was unnecessary and stays out. It costs one
  solve per literal, so it takes a time budget and **keeps the partial result**
  when the budget runs out, reporting that it is not proven minimal.
* **E2, assumptions need ``num_workers = 1``.** Every solve here is single
  threaded with an explicit seed. That is also what reproducibility needs, so
  the two requirements coincide.

One more state exists that the trap does not cover: the solver can run out of
time before deciding feasibility at all. That is neither "feasible, nothing to
explain" nor "infeasible, here is why", so it raises
:class:`CoreSearchTimeout` rather than returning an empty list that would read
as the first.

The caller's model is never modified: each solve runs on a copy, so a model
can be explained and then repaired.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from ortools.sat.python import cp_model

from tripverify.repair.model import RepairModel

__all__ = [
    "Conflict",
    "CoreSearchTimeout",
    "EmptyCoreError",
    "extract_conflict",
    "extract_core",
    "raw_core_indices",
    "shrink",
    "shrink_with_status",
]

_SATISFIABLE: Final = frozenset({cp_model.OPTIMAL, cp_model.FEASIBLE})

#: A solve is never started with less than this left; CP-SAT treats a limit of
#: zero as "no limit" in some versions, which would defeat the budget.
_MIN_SLICE_SECONDS: Final[float] = 1e-3


class EmptyCoreError(RuntimeError):
    """The model is infeasible, assumptions were supplied, and none is to blame.

    This is a defect in ``repair.model.build``: a requirement was enforced
    outside an assumption literal (the "empty-core trap"). It is a
    ``RuntimeError`` and deliberately not a ``ValueError``, because the caller's
    input is not at fault.
    """


class CoreSearchTimeout(RuntimeError):
    """The solver ran out of time before it could say feasible or infeasible."""


@dataclass(frozen=True)
class Conflict:
    """A conflict core: which requirements cannot hold together.

    ``indices`` are literal proto indices, ``labels`` the matching sentences,
    in the same order. Both are empty when the model is satisfiable under the
    explanation assumptions (there is nothing to explain).
    ``proven_minimal`` is true only when shrinking ran to completion; a core
    from an interrupted or skipped shrink is a valid conflict, not a smallest
    one.
    """

    indices: tuple[int, ...]
    labels: tuple[str, ...]
    proven_minimal: bool


def _explanation_copy(rm: RepairModel) -> cp_model.CpModel:
    """A copy of the model carrying its constraints and nothing else.

    The caller's model may already hold an objective and a set of
    assumptions: :func:`~tripverify.repair.solve.repair` adds both before
    solving, and ``clone()`` copies them. Explaining needs neither, and
    inheriting them is not merely wasteful:

    * the inherited assumptions are a **subset** of the explanation
      assumptions, so appending ours put the same literals in the list
      twice. CP-SAT then returned the same proto index twice, and
      :func:`shrink` could not remove the repeat -- duplicate entries share
      one index, so dropping "one" drops both and the rest stays
      infeasible. The result was a core reported as proven minimal while
      naming one requirement twice, which a minimal core cannot do;
    * with the objective present the returned set also grew beyond the
      conflict, naming a no-overlap requirement for a plan holding a single
      activity.

    A core states which requirements cannot hold together. That must not
    depend on what the caller happened to be minimising.
    """
    model = rm.model.clone()
    model.proto.assumptions.clear()
    model.proto.clear_objective()
    return model


def _clock() -> float:
    return time.monotonic()


def _solve_assuming(
    rm: RepairModel,
    indices: Sequence[int],
    *,
    seed: int,
    max_seconds: float,
) -> tuple[cp_model.CpSolverStatus, list[int]]:
    """Solve a *copy* of the model assuming exactly ``indices``.

    Returns ``(status, core)``; ``core`` is the solver's sufficient set and is
    only meaningful for ``INFEASIBLE``.
    """
    model = _explanation_copy(rm)
    model.add_assumptions([model.get_bool_var_from_proto_index(i) for i in indices])
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.random_seed = seed
    solver.parameters.max_time_in_seconds = max(max_seconds, _MIN_SLICE_SECONDS)
    status = solver.solve(model)
    if status == cp_model.MODEL_INVALID:
        raise RuntimeError(f"CP-SAT rejected the model: {model.validate()}")
    core = (
        list(solver.sufficient_assumptions_for_infeasibility())
        if status == cp_model.INFEASIBLE
        else []
    )
    return status, core


def _empty_core(supplied: int) -> EmptyCoreError:
    return EmptyCoreError(
        "The model is infeasible but the solver names no assumption as the "
        f"reason, although {supplied} assumption(s) were supplied. A requirement "
        "is being enforced outside an assumption literal (the empty-core trap). "
        "This is a defect in repair.model.build, not a limitation of the solver; "
        "no explanation is returned because any would be invented."
    )


def raw_core_indices(
    rm: RepairModel, seed: int = 0, max_seconds: float = 10.0
) -> list[int]:
    """The solver's own (unshrunk) core, as sorted literal indices.

    Empty when the model is satisfiable under the explanation assumptions.
    Raises :class:`EmptyCoreError` for the empty-core trap and
    :class:`CoreSearchTimeout` if satisfiability was not decided in time.
    """
    assumed = [lit.index for lit in rm.explanation_assumptions]
    status, core = _solve_assuming(rm, assumed, seed=seed, max_seconds=max_seconds)
    if status in _SATISFIABLE:
        return []
    if status != cp_model.INFEASIBLE:
        raise CoreSearchTimeout(
            f"Feasibility was not decided within {max_seconds} s "
            f"(status {cp_model.CpSolver().status_name(status)})."
        )
    if not core:
        raise _empty_core(len(assumed))
    return sorted(core)


def shrink_with_status(
    rm: RepairModel,
    core_indices: Sequence[int],
    max_seconds: float,
    seed: int = 0,
) -> tuple[list[int], bool]:
    """Deletion-based shrink; returns ``(core, proven_minimal)``.

    ``core_indices`` must be an infeasible set (:class:`ValueError` if the
    solver finds it satisfiable). The result is always an infeasible subset in
    the input's order. ``proven_minimal`` is false when the budget ran out, or
    a solve was undecided, before every literal had been tested; the partial
    result is returned either way.
    """
    deadline = _clock() + max_seconds
    current = list(core_indices)

    def remaining() -> float:
        return deadline - _clock()

    def keep_in_order(core: Sequence[int]) -> list[int]:
        wanted = set(core)
        return [i for i in current if i in wanted]

    # The set must be a conflict at all; the answer also refines it for free,
    # because the solver's core of the whole set is often already smaller.
    left = remaining()
    if left <= 0:
        return current, False
    status, core = _solve_assuming(rm, current, seed=seed, max_seconds=left)
    if status in _SATISFIABLE:
        raise ValueError("The given literals are not infeasible, so they are not a core.")
    if status != cp_model.INFEASIBLE:
        return current, False
    if not core:
        raise _empty_core(len(current))
    current = keep_in_order(core)

    complete = True
    for literal in list(current):
        if literal not in current:
            continue  # a refinement already removed it
        left = remaining()
        if left <= 0:
            return current, False
        trial = [i for i in current if i != literal]
        status, core = _solve_assuming(rm, trial, seed=seed, max_seconds=left)
        if status == cp_model.INFEASIBLE:
            if not core:
                raise _empty_core(len(trial))
            current = keep_in_order(core)  # never grows; may drop more than one
        elif status not in _SATISFIABLE:
            complete = False  # undecided: keep the literal, but say so
    return current, complete


def shrink(
    rm: RepairModel,
    core_indices: Sequence[int],
    max_seconds: float,
    seed: int = 0,
) -> list[int]:
    """:func:`shrink_with_status` without the flag, for callers that need only the set."""
    return shrink_with_status(rm, core_indices, max_seconds, seed)[0]


def extract_conflict(
    rm: RepairModel,
    seed: int = 0,
    max_seconds: float = 10.0,
    *,
    shrink_seconds: float | None = None,
    minimize: bool = True,
) -> Conflict:
    """The conflict core of ``rm``, with whether it is proven minimal.

    ``max_seconds`` bounds the feasibility solve; ``shrink_seconds`` (default:
    the same value) bounds the shrink separately.
    """
    raw = raw_core_indices(rm, seed=seed, max_seconds=max_seconds)
    if not raw:
        return Conflict(indices=(), labels=(), proven_minimal=True)
    indices, minimal = raw, False
    if minimize:
        budget = max_seconds if shrink_seconds is None else shrink_seconds
        indices, minimal = shrink_with_status(rm, raw, budget, seed)
    return Conflict(
        indices=tuple(indices),
        labels=tuple(rm.labels[i] for i in indices),
        proven_minimal=minimal,
    )


def extract_core(
    rm: RepairModel,
    seed: int = 0,
    max_seconds: float = 10.0,
    *,
    minimize: bool = True,
) -> list[str]:
    """Human-readable requirements that cannot hold together; ``[]`` if none conflict.

    ``[]`` means the model is satisfiable under the explanation assumptions,
    never "the explanation failed": failure raises (:class:`EmptyCoreError`,
    :class:`CoreSearchTimeout`). Use :func:`extract_conflict` when you also
    need to know whether the core is proven minimal.
    """
    return list(
        extract_conflict(rm, seed, max_seconds, minimize=minimize).labels
    )
