"""Tests for the runner's run summary and its two distinct denominators."""

from __future__ import annotations

import itertools

import math

import pytest
from pydantic import ValidationError

from tripverify.runner.outcome import GenerationRecord, Outcome
from tripverify.runner.summary import RunSummary, summarise


_counter = itertools.count()


def _r(
    outcome: Outcome,
    *,
    model_id: str = "m",
    prompt_tokens: int | None = 10,
    completion_tokens: int | None = 5,
    cache_key: str | None = None,
) -> GenerationRecord:
    """One record for a *distinct* generation unless ``cache_key`` says otherwise.

    The key is unique per call because these tests are about a grid of
    separate generations: "one OK, one PARSE_FAIL and eight TRANSPORT_FAILs"
    means ten items, not ten lines about one item. Sharing a key would make
    them collapse into a single generation (see
    :func:`~tripverify.runner.summary.current_records`) and the ratios under
    test would vanish. Pass ``cache_key`` explicitly to write several records
    for the same generation on purpose.
    """
    return GenerationRecord(
        cache_key=cache_key if cache_key is not None else f"k{next(_counter)}",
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
    recs = (
        [_r(Outcome.OK), _r(Outcome.PARSE_FAIL)]
        + [_r(Outcome.TRANSPORT_FAIL) for _ in range(8)]
    )
    assert summarise(recs).parse_fail_rate == 0.5


def test_refusal_rate_excludes_transport_fail_from_denominator() -> None:
    recs = (
        [_r(Outcome.OK), _r(Outcome.REFUSED)]
        + [_r(Outcome.TRANSPORT_FAIL) for _ in range(8)]
    )
    assert summarise(recs).refusal_rate == 0.5


def test_transport_fail_rate_is_over_everything() -> None:
    recs = [_r(Outcome.OK) for _ in range(9)] + [_r(Outcome.TRANSPORT_FAIL)]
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


# ---------------------------------------------------------------------------
# append-only ledgers hold superseded records
# ---------------------------------------------------------------------------


def _at(key: str, outcome: Outcome, started: str) -> GenerationRecord:
    return GenerationRecord(
        cache_key=key,
        task_id="t",
        model_id="m",
        scaffold_version="scaffold-v1",
        prompt_sha256="h" * 64,
        k_index=0,
        outcome=outcome,
        plan_json={"days": 1} if outcome is Outcome.OK else None,
        raw_response=None,
        error=None,
        prompt_tokens=10,
        completion_tokens=20,
        attempts=1,
        elapsed_s=0.1,
        started_at=started,
    )


def test_a_repaired_transport_failure_is_not_counted_twice() -> None:
    """One generation, two ledger lines, one of them superseded.

    The ledger is append-only: a generation that hit a 503 and succeeded on
    the next resume leaves both records on disk. Counting each line would
    report a failure that no longer exists and inflate the batch size --
    over a three-day run with retries, systematically, and in the direction
    of making a healthy run look sick.
    """
    ledger = [
        _at("k1", Outcome.TRANSPORT_FAIL, "2026-12-06T00:00:00Z"),
        _at("k1", Outcome.OK, "2026-12-06T01:00:00Z"),
    ]
    s = summarise(ledger)
    assert s.total == 1
    assert s.transport_fail_rate == 0.0
    assert s.by_outcome[Outcome.OK] == 1
    assert s.by_outcome[Outcome.TRANSPORT_FAIL] == 0


def test_a_failure_never_displaces_a_real_answer() -> None:
    # Order on disk is chronological, but a later TRANSPORT_FAIL for a key
    # that already has an answer must not overwrite it.
    ledger = [
        _at("k1", Outcome.OK, "2026-12-06T00:00:00Z"),
        _at("k1", Outcome.TRANSPORT_FAIL, "2026-12-06T01:00:00Z"),
    ]
    assert summarise(ledger).by_outcome[Outcome.OK] == 1
    assert summarise(ledger).transport_fail_rate == 0.0


def test_a_still_failing_generation_is_still_counted() -> None:
    # Collapsing must not hide a failure that was never repaired.
    ledger = [
        _at("k1", Outcome.TRANSPORT_FAIL, "2026-12-06T00:00:00Z"),
        _at("k1", Outcome.TRANSPORT_FAIL, "2026-12-06T01:00:00Z"),
        _at("k2", Outcome.OK, "2026-12-06T00:00:00Z"),
    ]
    s = summarise(ledger)
    assert s.total == 2
    assert s.by_outcome[Outcome.TRANSPORT_FAIL] == 1
    assert s.transport_fail_rate == 0.5


def test_a_parse_failure_is_a_real_answer_and_is_not_superseded() -> None:
    # PARSE_FAIL is the model's result, not the harness's. A later record
    # for the same key should not exist, but if one does, the model's answer
    # stands: resume does not rerun a PARSE_FAIL.
    ledger = [
        _at("k1", Outcome.PARSE_FAIL, "2026-12-06T00:00:00Z"),
        _at("k1", Outcome.OK, "2026-12-06T01:00:00Z"),
    ]
    s = summarise(ledger)
    assert s.total == 1
    assert s.by_outcome[Outcome.PARSE_FAIL] == 1, (
        "a model answer must not be overwritten by a later record"
    )


def test_tokens_are_counted_once_per_generation() -> None:
    ledger = [
        _at("k1", Outcome.TRANSPORT_FAIL, "2026-12-06T00:00:00Z"),
        _at("k1", Outcome.OK, "2026-12-06T01:00:00Z"),
    ]
    s = summarise(ledger)
    assert (s.prompt_tokens, s.completion_tokens) == (10, 20)
