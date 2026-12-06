"""Edit vocabulary and the result of a repair, as pure data.

Everything a caller needs in order to *read* a repair lives here, and nothing
here imports the solver. That separation is deliberate: the CLI can print a
result, a test can build one, and a report can be re-loaded from JSON, all
without loading CP-SAT. Only producing a repair needs ``ortools``.

The types are written so that the dishonest states cannot be constructed. A
failed repair that still carries a ``repaired_plan`` would let a caller read a
plan that was never shown to verify; an unproven repair that says
``proven_minimal=True`` would turn a time-limit into a claim. This is the same
discipline as the kernel refusing to let a crash masquerade as a data gap
(``ERROR`` versus ``UNDECIDABLE``): the type system, not a convention,
prevents the misreading.
"""

from __future__ import annotations

import enum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tripverify.models import Plan
from tripverify.repair.weights import EditWeights

__all__ = ["Edit", "EditKind", "Exclusion", "RepairResult"]


class EditKind(enum.StrEnum):
    """The three — and only three — things a repair may do to an activity.

    ``SHIFT_TIME``
        Move the activity's start (and end, preserving duration) within its day.
    ``CHANGE_DAY``
        Move the activity to a different day of the plan.
    ``DROP_ACTIVITY``
        Remove the activity from the plan.

    The set is closed on purpose. There is no ``RENAME`` and no ``ADD``:
    substituting a different place or inventing a new stop is replanning, not
    repair, and it is an explicit anti-goal of this layer. Every edit is
    therefore a statement about an activity the traveller already chose, which
    is what makes "the smallest change" a meaningful phrase.
    """

    SHIFT_TIME = "SHIFT_TIME"
    CHANGE_DAY = "CHANGE_DAY"
    DROP_ACTIVITY = "DROP_ACTIVITY"


class Edit(BaseModel):
    """One change a repair made to one activity.

    ``poi_name`` is carried alongside ``activity_index`` so an edit can be read
    on its own, without the plan open beside it. ``before`` and ``after`` are
    human-readable renderings (a time, a day number); ``after`` is ``None``
    exactly for a drop, since nothing is left to describe.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: EditKind
    activity_index: int = Field(
        ge=0, description="Index into the *original* Plan.activities."
    )
    poi_name: str
    before: str | None
    after: str | None
    cost: int = Field(ge=0, description="Minute-equivalents, per EditWeights.")

    @model_validator(mode="after")
    def _shape_matches_kind(self) -> Self:
        if self.kind is EditKind.DROP_ACTIVITY:
            if self.after is not None:
                raise ValueError("a dropped activity has no 'after' state")
            return self
        if self.before is None or self.after is None:
            raise ValueError(f"{self.kind.value} needs both 'before' and 'after'")
        if self.before == self.after:
            # A no-op listed as an edit would make "edits == []" stop meaning
            # "the plan was already fine".
            raise ValueError(f"{self.kind.value} must change something")
        return self


class Exclusion(BaseModel):
    """An activity, or a requirement on it, the solver could not consider.

    The repair layer's counterpart of ``UNDECIDABLE``: the input did not say,
    so the model leaves the activity out and reports it here. It is never
    defaulted to a convenient value, because assuming a missing price is zero
    or inventing a start time would reproduce, one layer up, the defect this
    project exists to object to.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    activity_index: int = Field(ge=0)
    poi_name: str
    field: str = Field(description="The unknown field, e.g. 'start' or 'cost'.")
    reason: str


class RepairResult(BaseModel):
    """The outcome of one repair run, self-describing and honest.

    Four validators below make misleading combinations impossible to build:

    * a feasible result **must** carry its plan, and an infeasible one
      **must not** — no caller can read a ``repaired_plan`` off a failure, and
      no caller is told "feasible" with nothing to show for it;
    * an infeasible result carries no edits and cannot claim
      ``proven_minimal``. Minimality is a claim about a repair, and there is
      none. That the problem was *proven* unfixable is carried by ``status``
      and ``conflict_core``, which is where a reader should look for it;
    * a conflict core only ever accompanies infeasibility, and **always says
      whether it is proven minimal** (``conflict_proven_minimal``): a reader
      told "these requirements conflict" assumes every one is needed, which is
      true only of a shrunk core, so that claim cannot be left implicit;
    * ``total_cost`` must equal the sum of the edit costs, so a headline
      number can never disagree with its own breakdown.

    ``proven_minimal`` is separate from ``feasible`` because a solver that
    ran out of time can hold a repair that works without having shown it to be
    the smallest. Those are different claims and must not be conflated.

    ``weights`` has no default: a repair is only meaningful relative to the
    prices that defined "cheapest", so every result states them.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    feasible: bool
    proven_minimal: bool = Field(
        description="True only when the solver proved no cheaper repair exists."
    )
    edits: list[Edit] = Field(default_factory=list)
    total_cost: int = Field(ge=0)
    repaired_plan: Plan | None = Field(
        description="Present if and only if feasible."
    )
    exclusions: list[Exclusion] = Field(default_factory=list)
    conflict_core: list[str] = Field(
        default_factory=list,
        description="Human-readable requirements that cannot hold together; "
        "only populated when infeasible.",
    )
    conflict_proven_minimal: bool | None = Field(
        default=None,
        description=(
            "Whether every requirement in conflict_core is necessary. None "
            "exactly when there is no core. False means the core is a valid "
            "conflict found before the shrink budget ran out: some of its "
            "items may be unnecessary."
        ),
    )
    weights: EditWeights
    solve_seconds: float = Field(ge=0.0)
    status: str = Field(min_length=1, description="Raw solver status name.")

    conflict_unavailable: str | None = Field(
        default=None,
        description=(
            "Why an infeasible result has no conflict_core: the explanation "
            "ran out of time. Infeasibility is still proven; only the reason "
            "is missing, which is a third state, neither 'explained' nor "
            "'nothing to explain'. None whenever a core is present or the "
            "result is feasible."
        ),
    )

    solver_version: str = Field(
        min_length=1,
        description=(
            "Version of the solver that produced this result. Two OR-Tools "
            "builds can return different equal-cost repairs for one plan, and "
            "the cost alone does not say which; a result without its solver "
            "version is not reproducible. Note that `ruleset_sha256` does NOT "
            "yet include this, which is the same omission D20 fixed for OSM "
            "extracts -- see the design doc's pending items."
        ),
    )

    @model_validator(mode="after")
    def _honest_states_only(self) -> Self:
        if self.feasible:
            if self.repaired_plan is None:
                raise ValueError("a feasible result must carry its repaired_plan")
            if self.conflict_core:
                raise ValueError("a feasible result has no conflict core")
            if self.conflict_proven_minimal is not None:
                raise ValueError("a feasible result has no core to be minimal")
            if self.conflict_unavailable is not None:
                raise ValueError("a feasible result has no missing core to explain")
            expected = sum(e.cost for e in self.edits)
            if self.total_cost != expected:
                raise ValueError(
                    f"total_cost {self.total_cost} != sum of edit costs {expected}"
                )
            return self

        if self.repaired_plan is not None:
            raise ValueError("an infeasible result must not carry a repaired_plan")
        if self.edits or self.total_cost:
            raise ValueError("an infeasible result has no edits and no cost")
        if self.proven_minimal:
            raise ValueError(
                "an infeasible result cannot be proven_minimal: there is no "
                "repair to be minimal"
            )
        if bool(self.conflict_core) != (self.conflict_proven_minimal is not None):
            raise ValueError(
                "conflict_proven_minimal must be stated exactly when there is "
                "a conflict_core"
            )
        if self.conflict_core and self.conflict_unavailable is not None:
            raise ValueError(
                "conflict_unavailable explains a missing core, but one is present"
            )
        return self
