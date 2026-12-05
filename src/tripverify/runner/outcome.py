"""Outcome taxonomy, generation record and secret redaction for the runner.

The runner's ledger records one :class:`GenerationRecord` per model call, and
every record carries exactly one :class:`Outcome`. The four states mirror the
verifier's own verdict space (see :class:`tripverify.verdict.VerdictState`):
the point of both is to stop a failure of the *instrument* from being booked
as a failure of the *thing measured*.

This module is pure data and string handling. It has no network dependency
and imports nothing else from the runner, so the ledger, parser, client and
summary can all depend on it without cycles.
"""

from __future__ import annotations

import enum
from collections.abc import Iterable
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "COUNTED_IN_DENOMINATOR",
    "MODEL_ATTRIBUTABLE",
    "GenerationRecord",
    "Outcome",
    "redact",
]

#: Replacement text for any secret found in a string bound for disk or logs.
_REDACTED: Final[str] = "***REDACTED***"


class Outcome(enum.StrEnum):
    """The four — and only four — ways one generation can end.

    ``OK``
        A plan object was parsed and is ready for the verifier.
    ``PARSE_FAIL``
        The model answered, but no JSON plan object could be extracted.
    ``REFUSED``
        The model answered, and the answer was a refusal.
    ``TRANSPORT_FAIL``
        The request never produced a usable answer: timeout, gateway 503,
        exhausted rate-limit retries, missing credentials.

    ``TRANSPORT_FAIL`` is its own state because a gateway 503 is the
    *harness's* failure, not the model's. Charging it to the model under test
    is the same category error this library exists to fix, and is the runner's
    analogue of ``ERROR`` versus ``UNDECIDABLE`` in
    :mod:`tripverify.constraints.base`: one means the instrument broke, the
    other means the subject gave nothing to judge. Keeping them apart is what
    lets a transport-failed generation be retried on resume instead of being
    counted as a model failure.
    """

    OK = "OK"
    PARSE_FAIL = "PARSE_FAIL"
    REFUSED = "REFUSED"
    TRANSPORT_FAIL = "TRANSPORT_FAIL"


#: Outcomes that enter the pass-rate denominator. Only ``OK`` does:
#: ``PARSE_FAIL`` and ``REFUSED`` are reported separately, never folded into
#: the rate, so a model that fails to emit a plan is not silently scored as a
#: plan that violated constraints.
COUNTED_IN_DENOMINATOR: Final[frozenset[Outcome]] = frozenset({Outcome.OK})

#: Outcomes that are the model's doing. ``TRANSPORT_FAIL`` is excluded, and
#: that exclusion is the point: failure rates attributed to a model must be
#: computed over these records only, so harness trouble cannot dilute them.
MODEL_ATTRIBUTABLE: Final[frozenset[Outcome]] = frozenset(
    {Outcome.OK, Outcome.PARSE_FAIL, Outcome.REFUSED}
)


def redact(text: str, secrets: Iterable[str]) -> str:
    """Replace every occurrence of each secret in ``text`` with a marker.

    Empty and ``None`` secrets are ignored. An unset environment variable
    reads as ``""``, and ``""`` is a substring of every string, so honouring
    it would blank the entire message.

    Longer secrets are replaced first so that a secret which happens to
    contain another one is removed whole, not left as a fragment.
    """
    for secret in sorted({s for s in secrets if s}, key=len, reverse=True):
        text = text.replace(secret, _REDACTED)
    return text


class GenerationRecord(BaseModel):
    """One line of the ledger: the full, self-describing result of one call.

    The model is frozen and forbids extra fields on purpose. Frozen, because a
    record that mutates after it is written no longer describes what is on
    disk. ``extra="forbid"``, because a stray ``api_key=`` keyword is then a
    validation error rather than a secret silently serialised into the ledger.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    cache_key: str = Field(
        description="Idempotency key over scaffold version, model, prompt "
        "hash and sample index."
    )
    task_id: str
    model_id: str
    scaffold_version: str
    prompt_sha256: str = Field(
        description="Hash of the rendered prompt, so an edited task cannot "
        "be mistaken for the one that was run."
    )
    k_index: int = Field(description="Which of the k samples this is.")
    outcome: Outcome
    plan_json: dict[str, Any] | None = Field(
        description="The parsed plan object; present only when outcome is OK."
    )
    raw_response: str | None = Field(
        description="The model's reply verbatim, kept so parsing can be "
        "re-audited without re-spending the generation."
    )
    error: str | None = Field(
        description="Failure detail. Already redacted: it is built before "
        "the record is, never at print time."
    )
    prompt_tokens: int | None
    completion_tokens: int | None
    attempts: int = Field(description="Calls made, including retries.")
    elapsed_s: float
    started_at: str = Field(description="ISO 8601 UTC timestamp.")
