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
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "SEMANTICS_VERSION",
    "Evidence",
    "Report",
    "Verdict",
    "VerdictState",
]

#: Version of the judgement semantics, independent of the package version.
SEMANTICS_VERSION: Final[str] = "semantics-v1"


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
