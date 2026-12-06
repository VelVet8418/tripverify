"""The price list for edits: what each kind of change costs the traveller.

A repair is the cheapest set of edits that makes a plan verify, and "cheapest"
is meaningless until each edit has a price. This module is where those prices
live, kept apart from the solver so that a result can carry the weights that
produced it and a caller can read them without loading CP-SAT.
"""

from __future__ import annotations

from typing import Final

from pydantic import BaseModel, ConfigDict, Field, field_validator

__all__ = ["EditWeights"]

#: Hour length in minutes. ``grid_minutes`` must divide it, so every grid
#: slot boundary lands on the hour and "10:00" is reachable on every grid.
_MINUTES_PER_HOUR: Final[int] = 60


class EditWeights(BaseModel):
    """What each edit costs, in minute-equivalents.

    **The defaults are a modelling choice, not a measurement.** Nothing was
    observed to arrive at ``change_day=120`` or ``drop_activity=240``. Setting
    a drop at 240 minute-equivalents asserts that losing a stop hurts about as
    much as being moved four hours, which is a guess at a human preference and
    nothing more. The only thing the defaults are built to guarantee is the
    ordering a traveller would endorse: dropping a stop costs more than moving
    it to another day, which costs more than nudging it by a minute. A
    different ordering is a different, equally defensible, repair. **Any
    result published from this layer must report the weights that produced
    it**; :class:`~tripverify.repair.edits.RepairResult` carries them for
    exactly that reason.

    ``grid_minutes`` is the opposite case, and unusually it *is* backed by
    evidence. Start times are quantised to this grid because a unit-cost
    minute-level objective forces the solver to prove that no solution is one
    minute better, and that proof is where the time goes. Measured on this
    machine on 2026-12-06 with ortools 9.15.6755, on a near-feasible
    20-activity plan: a minute-level grid took 6550 ms and a 15-minute grid
    took 286 ms, 23 times faster, and **both reached the identical optimal
    objective of 360**. No traveller cares about three minutes, so 15 is the
    default. The honest boundary: "no quality loss" was *observed on that
    instance family*; it is not a theorem. A plan with an opening time at
    09:07 could make the grid miss a better solution, and a caller who needs
    minute precision can pass ``grid_minutes=1`` and pay for it.

    The model is frozen so a result cannot have its weights edited after the
    fact, and ``extra="forbid"`` so a misspelt weight is an error rather than
    a silently ignored setting that falls back to its default.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    shift_per_minute: int = Field(
        default=1,
        ge=0,
        description="Cost of moving an activity's start by one minute.",
    )
    change_day: int = Field(
        default=120,
        ge=0,
        description="Cost of moving an activity to a different day.",
    )
    drop_activity: int = Field(
        default=240,
        ge=0,
        description="Cost of removing an activity from the plan.",
    )
    grid_minutes: int = Field(
        default=15,
        ge=1,
        le=_MINUTES_PER_HOUR,
        description="Start times are quantised to this many minutes; must "
        "divide 60.",
    )

    @field_validator("grid_minutes")
    @classmethod
    def _grid_divides_an_hour(cls, v: int) -> int:
        if _MINUTES_PER_HOUR % v:
            raise ValueError(
                f"grid_minutes must divide 60 so every hour boundary is "
                f"reachable, got {v}"
            )
        return v
