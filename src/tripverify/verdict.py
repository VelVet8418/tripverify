"""Five-state verdict semantics and the evidence tuple.

This module is the vocabulary every constraint checker speaks. It deliberately
depends on nothing else in the package: ``Evidence.elements`` refers to
activities by their integer index inside ``Plan.activities``, so the verdict
layer never needs to import the data-model layer.

The complete evidence tuple mandated by the specification has six fields:
``(constraint_id, state, elements, source_values, rationale, provider_version)``.
The first two are carried by :class:`Verdict`, the remaining four by
:class:`Evidence`.
"""

from __future__ import annotations

import enum
from collections.abc import Iterable
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, field_validator

__all__ = [
    "SEMANTICS_VERSION",
    "Evidence",
    "Report",
    "Verdict",
    "VerdictState",
    "fold_states",
]

#: Version of the judgement semantics, independent of the package version.
#:
#: ``semantics-v1.1`` adds :attr:`Evidence.element_states` and the ``scope``
#: declaration on constraints. It is a strict extension: every plan-level
#: verdict -- state, ``elements``, ``source_values``, ``rationale`` -- is what
#: ``semantics-v1`` produced for the same input. A v1 report is a v1.1 report
#: with no element-level breakdown.
SEMANTICS_VERSION: Final[str] = "semantics-v1.1"


class VerdictState(enum.StrEnum):
    """The five — and only five — admissible judgement states.

    ``UNDECIDABLE`` must never be silently folded into another state, and it is
    strictly distinct from ``ERROR``: the former means the checker lacked data
    (``NoData``), the latter means the checker or a provider blew up.
    """

    SATISFIED = "SATISFIED"
    VIOLATED = "VIOLATED"
    UNDECIDABLE = "UNDECIDABLE"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    ERROR = "ERROR"


class Evidence(BaseModel):
    """Why a verdict says what it says.

    ``source_values`` maps *data source* to *value as reported by that source*.
    When sources disagree (e.g. the plan claims a 20 minute transfer while the
    routing provider says 50), both entries are listed side by side; neither is
    silently preferred.
    """

    model_config = ConfigDict(extra="forbid")

    elements: list[int] = Field(
        default_factory=list,
        description="Indices into Plan.activities that this verdict is about.",
    )
    source_values: dict[str, str] = Field(
        default_factory=dict,
        description="Data source -> reported value; conflicting sources are "
        "listed in parallel rather than reconciled.",
    )
    rationale: str = Field(
        description="Human-readable justification for the state."
    )
    provider_version: str | None = Field(
        default=None,
        description="Version string of the provider consulted, if any.",
    )
    element_states: dict[int, VerdictState] | None = Field(
        default=None,
        description="Activity index -> that activity's own judgement, for "
        "every activity the checker judged. Present only on SATISFIED, "
        "VIOLATED and UNDECIDABLE verdicts of constraints whose scope is "
        "'activity'; None everywhere else. The verdict's state is always "
        "fold_states() of these values.",
    )

    @field_validator("element_states")
    @classmethod
    def _element_states_are_foldable(
        cls, value: dict[int, VerdictState] | None
    ) -> dict[int, VerdictState] | None:
        # None means "no breakdown"; an empty dict would mean "a breakdown of
        # nothing", which is the vacuous claim the library refuses. ERROR and
        # NOT_APPLICABLE describe a run or a plan, never one activity.
        if value is not None:
            fold_states(value.values())
        return value


def fold_states(states: Iterable[VerdictState]) -> VerdictState:
    """Combine per-element judgements into one verdict state.

    A demonstrated violation anywhere decides the whole; otherwise any element
    lacking data leaves the whole undecided; otherwise every element held.
    This is the rule the activity-scope checkers already apply to their own
    visits, legs and pairs, stated once so it can be checked from outside.

    Only ``SATISFIED``, ``VIOLATED`` and ``UNDECIDABLE`` may be folded, and at
    least one must be given: an empty element set is not evidence of
    anything, and folding it to ``SATISFIED`` is the vacuous pass this library
    refuses everywhere else.
    """
    seen = set(states)
    if not seen:
        raise ValueError("cannot fold an empty set of element states")
    foldable = {
        VerdictState.SATISFIED,
        VerdictState.VIOLATED,
        VerdictState.UNDECIDABLE,
    }
    stray = seen - foldable
    if stray:
        names = ", ".join(sorted(s.value for s in stray))
        raise ValueError(f"element states must be decided or undecidable, got {names}")
    if VerdictState.VIOLATED in seen:
        return VerdictState.VIOLATED
    if VerdictState.UNDECIDABLE in seen:
        return VerdictState.UNDECIDABLE
    return VerdictState.SATISFIED


_UNSET: Final[Any] = object()


class Verdict(BaseModel):
    """One constraint's judgement on one plan."""

    model_config = ConfigDict(extra="forbid")

    constraint_id: str = Field(min_length=1)
    state: VerdictState
    evidence: Evidence

    def __init__(
        self,
        constraint_id: Any = _UNSET,
        state: Any = _UNSET,
        evidence: Any = _UNSET,
        **data: Any,
    ) -> None:
        # Positional construction, ``Verdict("id", state, evidence)``, is
        # supported alongside the keyword form used elsewhere in the package.
        for name, value in (
            ("constraint_id", constraint_id),
            ("state", state),
            ("evidence", evidence),
        ):
            if value is _UNSET:
                continue
            if name in data:
                raise TypeError(
                    f"Verdict() got multiple values for argument {name!r}"
                )
            data[name] = value
        super().__init__(**data)


class Report(BaseModel):
    """All verdicts for a single plan, stamped with the semantics version."""

    model_config = ConfigDict(extra="forbid")

    plan_id: str
    verdicts: list[Verdict] = Field(default_factory=list)
    semantics_version: str = SEMANTICS_VERSION
    ruleset_sha256: str = ""
