"""Tests for the runner's outcome taxonomy, record model and redaction."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from tripverify.runner.outcome import (
    COUNTED_IN_DENOMINATOR,
    MODEL_ATTRIBUTABLE,
    GenerationRecord,
    Outcome,
    redact,
)


def _valid_kwargs() -> dict[str, Any]:
    return {
        "cache_key": "k1",
        "task_id": "t0",
        "model_id": "m",
        "scaffold_version": "scaffold-v1",
        "prompt_sha256": "0" * 64,
        "k_index": 0,
        "outcome": Outcome.PARSE_FAIL,
        "plan_json": None,
        "raw_response": "not json",
        "error": None,
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "attempts": 1,
        "elapsed_s": 0.5,
        "started_at": "2026-12-05T00:00:00+00:00",
    }


def test_outcome_has_exactly_four_states() -> None:
    assert {o.value for o in Outcome} == {
        "OK",
        "PARSE_FAIL",
        "REFUSED",
        "TRANSPORT_FAIL",
    }


def test_transport_fail_is_not_model_attributable() -> None:
    assert Outcome.TRANSPORT_FAIL not in MODEL_ATTRIBUTABLE
    assert Outcome.PARSE_FAIL in MODEL_ATTRIBUTABLE
    assert MODEL_ATTRIBUTABLE == frozenset(
        {Outcome.OK, Outcome.PARSE_FAIL, Outcome.REFUSED}
    )


def test_only_ok_counts_in_denominator() -> None:
    assert COUNTED_IN_DENOMINATOR == frozenset({Outcome.OK})


def test_redact_replaces_every_occurrence() -> None:
    assert redact("key=abc123 retry key=abc123", ["abc123"]) == (
        "key=***REDACTED*** retry key=***REDACTED***"
    )


def test_redact_ignores_empty_secrets() -> None:
    # An unset env var reads as "", and "" is a substring of everything;
    # redacting it would blank the whole message.
    assert redact("hello", ["", None]) == "hello"  # type: ignore[list-item]


def test_redact_handles_multiple_secrets() -> None:
    assert redact("a=one b=two", ["one", "two"]) == (
        "a=***REDACTED*** b=***REDACTED***"
    )


def test_redact_with_no_secrets_is_identity() -> None:
    assert redact("nothing to hide", []) == "nothing to hide"


def test_record_roundtrips_through_json() -> None:
    rec = GenerationRecord(**_valid_kwargs())
    again = GenerationRecord.model_validate_json(rec.model_dump_json())
    assert again == rec


def test_record_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        GenerationRecord(**_valid_kwargs(), api_key="leaked")


def test_record_is_frozen() -> None:
    rec = GenerationRecord(**_valid_kwargs())
    with pytest.raises(ValidationError):
        rec.outcome = Outcome.OK  # type: ignore[misc]
