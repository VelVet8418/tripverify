"""Tests for the runner's run summary and its two distinct denominators."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from tripverify.runner.outcome import GenerationRecord, Outcome
from tripverify.runner.summary import RunSummary, summarise


def _r(
    outcome: Outcome,
    *,
    model_id: str = "m",
    prompt_tokens: int | None = 10,
    completion_tokens: int | None = 5,
) -> GenerationRecord:
    return GenerationRecord(
        cache_key="k",
        task_id="t0",
        model_id=model_id,
        scaffold_version="scaffold-v1",
        prompt_sha256="0" * 64,
        k_index=0,
        outcome=outcome,
        plan_json={} if outcome is Outcome.OK else None,
        raw_response=None,
        error=None,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        attempts=1,
        elapsed_s=0.1,
        started_at="2026-12-05T00:00:00+00:00",
    )


def test_rates_are_nan_on_empty_input() -> None:
    s = summarise([])
    # NaN, not 0.0: zero would assert a measurement that was never made.
    assert math.isnan(s.parse_fail_rate)
    assert math.isnan(s.refusal_rate)
    assert math.isnan(s.transport_fail_rate)
    assert s.total == 0
    assert s.prompt_tokens == 0
    assert s.completion_tokens == 0


def test_parse_fail_rate_excludes_transport_fail_from_denominator() -> None:
    # 1 OK, 1 PARSE_FAIL, 8 TRANSPORT_FAIL -> 0.5, not 0.1. Harness failures
    # cannot dilute a model's measured failure rate.
    recs = [_r(Outcome.OK), _r(Outcome.PARSE_FAIL)] + [_r(Outcome.TRANSPORT_FAIL)] * 8
    assert summarise(recs).parse_fail_rate == 0.5


def test_refusal_rate_excludes_transport_fail_from_denominator() -> None:
    recs = [_r(Outcome.OK), _r(Outcome.REFUSED)] + [_r(Outcome.TRANSPORT_FAIL)] * 8
    assert summarise(recs).refusal_rate == 0.5


def test_transport_fail_rate_is_over_everything() -> None:
    recs = [_r(Outcome.OK)] * 9 + [_r(Outcome.TRANSPORT_FAIL)]
    assert summarise(recs).transport_fail_rate == 0.1


def test_model_rates_are_nan_when_only_transport_failures_exist() -> None:
    # Nothing model-attributable happened: the model's rates are unmeasured,
    # while the run's health is measured and is 1.0.
    s = summarise([_r(Outcome.TRANSPORT_FAIL)] * 3)
    assert math.isnan(s.parse_fail_rate)
    assert math.isnan(s.refusal_rate)
    assert s.transport_fail_rate == 1.0


def test_zero_rate_is_zero_not_nan_when_denominator_is_nonempty() -> None:
    s = summarise([_r(Outcome.OK)] * 4)
    assert s.parse_fail_rate == 0.0
    assert s.refusal_rate == 0.0
    assert s.transport_fail_rate == 0.0


def test_by_outcome_counts_every_state_including_zeros() -> None:
    s = summarise([_r(Outcome.OK), _r(Outcome.OK), _r(Outcome.REFUSED)])
    assert s.by_outcome == {
        Outcome.OK: 2,
        Outcome.PARSE_FAIL: 0,
        Outcome.REFUSED: 1,
        Outcome.TRANSPORT_FAIL: 0,
    }
    assert s.total == 3


def test_by_model_partitions_the_total() -> None:
    recs = [
        _r(Outcome.OK, model_id="a"),
        _r(Outcome.PARSE_FAIL, model_id="a"),
        _r(Outcome.OK, model_id="b"),
        _r(Outcome.TRANSPORT_FAIL, model_id="b"),
        _r(Outcome.REFUSED, model_id="b"),
    ]
    s = summarise(recs)
    assert set(s.by_model) == {"a", "b"}
    assert sum(sum(c.values()) for c in s.by_model.values()) == s.total
    for outcome in Outcome:
        assert sum(c[outcome] for c in s.by_model.values()) == s.by_outcome[outcome]
    assert s.by_model["a"][Outcome.PARSE_FAIL] == 1
    assert s.by_model["b"][Outcome.TRANSPORT_FAIL] == 1


def test_token_totals_ignore_none() -> None:
    recs = [
        _r(Outcome.OK, prompt_tokens=100, completion_tokens=50),
        _r(Outcome.TRANSPORT_FAIL, prompt_tokens=None, completion_tokens=None),
        _r(Outcome.PARSE_FAIL, prompt_tokens=7, completion_tokens=None),
    ]
    s = summarise(recs)
    assert s.prompt_tokens == 107
    assert s.completion_tokens == 50


def test_summary_is_frozen() -> None:
    s = summarise([_r(Outcome.OK)])
    with pytest.raises(ValidationError):
        s.total = 99


def test_input_is_not_modified() -> None:
    recs = [_r(Outcome.OK), _r(Outcome.PARSE_FAIL)]
    before = list(recs)
    summarise(recs)
    assert recs == before


def test_summary_type_is_exported() -> None:
    assert isinstance(summarise([]), RunSummary)
