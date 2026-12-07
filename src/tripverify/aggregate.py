"""Three-convention aggregation of a :class:`~tripverify.verdict.Report`.

A single pass rate cannot honestly summarise five-state judgements, so this
module always reports three of them side by side:

``strict``
    ``UNDECIDABLE`` counts as a failure — the pessimistic reading.
``lenient``
    ``UNDECIDABLE`` counts as a pass — the optimistic reading.
``scoped``
    ``UNDECIDABLE`` is removed from the denominator — "of what we could
    actually decide, how much held?"

Denominator rules, applied uniformly:

* ``NOT_APPLICABLE`` never enters any denominator. A constraint that does not
  apply to this plan is not evidence for or against the plan.
* ``ERROR`` enters neither the numerator nor the denominator of any pass rate:
  a crashed checker tells us nothing about the plan, and silently folding it
  into "failed" would reward brittle checkers with deflated scores. It is
  surfaced separately as :attr:`Aggregation.error_rate`, whose denominator is
  every non-``NOT_APPLICABLE`` verdict.
* ``decidability_rate`` is not a pass rate: it is the share of applicable
  judgements that produced a definite answer, so its denominator is every
  non-``NOT_APPLICABLE`` verdict and ``ERROR`` counts against it just as
  ``UNDECIDABLE`` does.

When a denominator is zero the rate is :data:`math.nan`, never ``0.0``.
Reporting "nothing was decidable" as "everything failed" is the exact defect
this library exists to avoid, and ``NaN`` propagates loudly instead of
masquerading as a measurement.

Element granularity
-------------------

:func:`aggregate` counts one judgement per constraint, so a plan that misses
one opening time out of fifteen scores exactly what a plan that misses all
fifteen scores. :func:`aggregate_elements` counts one judgement per activity
instead, from :attr:`~tripverify.verdict.Evidence.element_states`, which only
constraints declaring ``scope = "activity"`` provide and which
:func:`~tripverify.constraints.base.run_constraint` checks before any verdict
leaves the kernel.

A rate at this granularity divides by the number of activities the plan itself
chose, so it is a fair description of one plan and an unfair comparison
between two: padding an itinerary with harmless activities dilutes a real
violation. Compare plans by :attr:`ElementAggregation.violated` and its
siblings, which is why the counts are reported alongside the rates.

Verdicts without an element breakdown -- plan-scope constraints, ``ERROR``,
and an expected constraint that was never registered -- cannot be counted per
activity. They are not dropped silently: each is named in
:attr:`ElementAggregation.not_counted`, so a reader can see what the element
figures leave out.

This module depends only on :mod:`tripverify.verdict`; it never inspects plans
or constraints.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from tripverify.verdict import Report, VerdictState

__all__ = [
    "ERROR_RATE_THRESHOLD",
    "Aggregation",
    "ElementAggregation",
    "aggregate",
    "aggregate_elements",
]

#: A run whose error rate exceeds this fraction is not trustworthy enough to
#: report scores from; see :attr:`Aggregation.run_valid`.
ERROR_RATE_THRESHOLD: Final[float] = 0.01


def _ratio(numerator: float, denominator: float) -> float:
    """Divide, returning ``NaN`` — not ``0.0`` — on an empty denominator."""
    if denominator == 0:
        return math.nan
    return numerator / denominator


class Aggregation(BaseModel):
    """Summary statistics for one :class:`~tripverify.verdict.Report`.

    Every rate is either a value in ``[0, 1]`` or ``NaN`` when its denominator
    was empty. Callers must test with :func:`math.isnan` before comparing.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    strict: float = Field(
        description="Pass rate counting UNDECIDABLE as a failure."
    )
    lenient: float = Field(
        description="Pass rate counting UNDECIDABLE as a pass."
    )
    scoped: float = Field(
        description="Pass rate over decided verdicts only; UNDECIDABLE is "
        "excluded from the denominator."
    )
    decidability_rate: float = Field(
        description="Share of applicable verdicts that were decided "
        "(SATISFIED or VIOLATED)."
    )
    error_rate: float = Field(
        description="Share of applicable verdicts that were ERROR."
    )
    run_valid: bool = Field(
        description="False when the error rate exceeds 1% or is unknown."
    )


def aggregate(report: Report) -> Aggregation:
    """Compute the three pass-rate conventions plus decidability and errors.

    The report is only read, never modified.
    """
    counts = Counter(verdict.state for verdict in report.verdicts)

    satisfied = counts[VerdictState.SATISFIED]
    violated = counts[VerdictState.VIOLATED]
    undecidable = counts[VerdictState.UNDECIDABLE]
    errored = counts[VerdictState.ERROR]

    # Denominator for the three pass rates: NOT_APPLICABLE and ERROR removed.
    judged = satisfied + violated + undecidable
    # Denominator for decidability and error rates: NOT_APPLICABLE removed.
    applicable = judged + errored
    decided = satisfied + violated

    error_rate = _ratio(errored, applicable)
    run_valid = not math.isnan(error_rate) and error_rate <= ERROR_RATE_THRESHOLD

    return Aggregation(
        strict=_ratio(satisfied, judged),
        lenient=_ratio(satisfied + undecidable, judged),
        scoped=_ratio(satisfied, decided),
        decidability_rate=_ratio(decided, applicable),
        error_rate=error_rate,
        run_valid=run_valid,
    )


class ElementAggregation(BaseModel):
    """Activity-level counts and pass rates for one report.

    The unit is one (constraint, activity) judgement. ``strict``, ``lenient``
    and ``scoped`` follow the same conventions as :class:`Aggregation`, applied
    to those units; each is ``NaN`` on an empty denominator.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    satisfied: int = Field(ge=0)
    violated: int = Field(ge=0)
    undecidable: int = Field(ge=0)
    strict: float
    lenient: float
    scoped: float
    counted: list[str] = Field(
        description="Constraints whose activity judgements are in the counts."
    )
    not_counted: list[str] = Field(
        description="Applicable verdicts with no element breakdown, as "
        "'constraint_id (STATE)'. NOT_APPLICABLE verdicts are omitted, as "
        "they are from every denominator."
    )


def aggregate_elements(report: Report) -> ElementAggregation:
    """Count activity-level judgements across a report's verdicts.

    The report is only read, never modified.
    """
    counts: Counter[VerdictState] = Counter()
    counted: list[str] = []
    not_counted: list[str] = []
    for verdict in report.verdicts:
        states = verdict.evidence.element_states
        if states is None:
            if verdict.state is not VerdictState.NOT_APPLICABLE:
                not_counted.append(f"{verdict.constraint_id} ({verdict.state.value})")
            continue
        counted.append(verdict.constraint_id)
        counts.update(states.values())

    satisfied = counts[VerdictState.SATISFIED]
    violated = counts[VerdictState.VIOLATED]
    undecidable = counts[VerdictState.UNDECIDABLE]
    judged = satisfied + violated + undecidable
    return ElementAggregation(
        satisfied=satisfied,
        violated=violated,
        undecidable=undecidable,
        strict=_ratio(satisfied, judged),
        lenient=_ratio(satisfied + undecidable, judged),
        scoped=_ratio(satisfied, satisfied + violated),
        counted=counted,
        not_counted=not_counted,
    )
