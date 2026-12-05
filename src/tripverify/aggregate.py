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

This module depends only on :mod:`tripverify.verdict`; it never inspects plans
or constraints.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from tripverify.verdict import Report, VerdictState

__all__ = ["ERROR_RATE_THRESHOLD", "Aggregation", "aggregate"]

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
