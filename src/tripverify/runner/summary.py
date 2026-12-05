"""Outcome counts, token totals and failure rates for a run's ledger.

Like :mod:`tripverify.aggregate`, this module reports rates whose denominators
are chosen deliberately, because a rate over the wrong population looks
reasonable and is wrong. There are two populations here:

* ``parse_fail_rate`` and ``refusal_rate`` describe the *model*, so their
  denominator is every record whose outcome is in
  :data:`~tripverify.runner.outcome.MODEL_ATTRIBUTABLE`. A harness failure
  (``TRANSPORT_FAIL``) is excluded: eight gateway timeouts alongside one
  ``OK`` and one ``PARSE_FAIL`` leave the model's parse-failure rate at
  ``0.5``, not ``0.1``. Otherwise a flaky network could make a model look
  more reliable than it is.
* ``transport_fail_rate`` describes the *run's health*, not the model's
  behaviour, so its denominator is every record.

When a denominator is zero the rate is :data:`math.nan`, never ``0.0``, for
the same reason as in :mod:`tripverify.aggregate`: ``0.0`` asserts a
measurement that was never made. A run that only ever hit transport failures
has an unmeasured model parse-failure rate, and ``NaN`` says so loudly.

Counts are reported for every :class:`~tripverify.runner.outcome.Outcome`,
including those with a count of zero, so consumers never need to guard a
missing key.

This module depends only on :mod:`tripverify.runner.outcome`; it never touches
the ledger file, the network, or the verifier.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from tripverify.runner.outcome import MODEL_ATTRIBUTABLE, GenerationRecord, Outcome

__all__ = ["RunSummary", "summarise"]


def _ratio(numerator: float, denominator: float) -> float:
    """Divide, returning ``NaN`` — not ``0.0`` — on an empty denominator."""
    if denominator == 0:
        return math.nan
    return numerator / denominator


def _full_counts(counts: Counter[Outcome]) -> dict[Outcome, int]:
    """Expand ``counts`` so every :class:`Outcome` is present, zeros included."""
    return {outcome: counts[outcome] for outcome in Outcome}


class RunSummary(BaseModel):
    """Summary statistics for a sequence of generation records.

    Every rate is either a value in ``[0, 1]`` or ``NaN`` when its denominator
    was empty. Callers must test with :func:`math.isnan` before comparing.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    total: int = Field(description="Number of records summarised.")
    by_outcome: Mapping[Outcome, int] = Field(
        description="Record count per outcome; every outcome is present."
    )
    by_model: Mapping[str, Mapping[Outcome, int]] = Field(
        description="Per-model outcome counts; each model's counts sum to "
        "its records and all models together sum to ``total``."
    )
    parse_fail_rate: float = Field(
        description="Share of model-attributable records that were "
        "PARSE_FAIL; TRANSPORT_FAIL is excluded from the denominator."
    )
    refusal_rate: float = Field(
        description="Share of model-attributable records that were REFUSED; "
        "TRANSPORT_FAIL is excluded from the denominator."
    )
    transport_fail_rate: float = Field(
        description="Share of all records that were TRANSPORT_FAIL — a "
        "measure of the run's health, not of the model."
    )
    prompt_tokens: int = Field(
        description="Total prompt tokens; records without a count add 0."
    )
    completion_tokens: int = Field(
        description="Total completion tokens; records without a count add 0."
    )


def summarise(records: Sequence[GenerationRecord]) -> RunSummary:
    """Count outcomes, total tokens and compute the three failure rates.

    The records are only read, never modified.
    """
    by_outcome: Counter[Outcome] = Counter()
    per_model: dict[str, Counter[Outcome]] = {}
    prompt_tokens = 0
    completion_tokens = 0

    for record in records:
        by_outcome[record.outcome] += 1
        per_model.setdefault(record.model_id, Counter())[record.outcome] += 1
        prompt_tokens += record.prompt_tokens or 0
        completion_tokens += record.completion_tokens or 0

    # Denominator for the model's rates: harness failures removed.
    attributable = sum(by_outcome[o] for o in MODEL_ATTRIBUTABLE)

    return RunSummary(
        total=len(records),
        by_outcome=_full_counts(by_outcome),
        by_model={model: _full_counts(c) for model, c in per_model.items()},
        parse_fail_rate=_ratio(by_outcome[Outcome.PARSE_FAIL], attributable),
        refusal_rate=_ratio(by_outcome[Outcome.REFUSED], attributable),
        transport_fail_rate=_ratio(by_outcome[Outcome.TRANSPORT_FAIL], len(records)),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )
