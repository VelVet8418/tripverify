"""Tests for the three-convention aggregator.

The central property under test is that an empty denominator yields ``NaN``
rather than ``0.0``: reporting "nothing could be decided" as "everything
failed" is precisely the defect this project exists to avoid.
"""

from __future__ import annotations

import math

import pytest

from tripverify.aggregate import Aggregation, aggregate
from tripverify.verdict import Evidence, Report, Verdict, VerdictState

S = VerdictState.SATISFIED
V = VerdictState.VIOLATED
U = VerdictState.UNDECIDABLE
NA = VerdictState.NOT_APPLICABLE
E = VerdictState.ERROR


def _report(*states: VerdictState) -> Report:
    """Build a report whose verdicts carry the given states, in order."""
    return Report(
        plan_id="p1",
        verdicts=[
            Verdict(
                f"c{i}",
                state,
                Evidence(rationale=f"fixture verdict {i}: {state}"),
            )
            for i, state in enumerate(states)
        ],
    )


def test_three_conventions_differ_when_undecidable_present() -> None:
    a = aggregate(_report(S, S, V, U))
    assert a.strict == pytest.approx(2 / 4)
    assert a.lenient == pytest.approx(3 / 4)
    assert a.scoped == pytest.approx(2 / 3)


def test_conventions_coincide_without_undecidable() -> None:
    a = aggregate(_report(S, S, S, V))
    assert a.strict == pytest.approx(0.75)
    assert a.lenient == pytest.approx(0.75)
    assert a.scoped == pytest.approx(0.75)
    assert a.decidability_rate == pytest.approx(1.0)


def test_not_applicable_excluded_from_all_denominators() -> None:
    plain = aggregate(_report(S, S, V, U))
    padded = aggregate(_report(S, NA, S, V, NA, U, NA))
    assert padded.strict == pytest.approx(plain.strict)
    assert padded.lenient == pytest.approx(plain.lenient)
    assert padded.scoped == pytest.approx(plain.scoped)
    assert padded.decidability_rate == pytest.approx(plain.decidability_rate)
    assert padded.error_rate == pytest.approx(plain.error_rate)


def test_error_excluded_from_pass_rates_but_counted_separately() -> None:
    # 2 SATISFIED, 1 VIOLATED, 1 ERROR -> pass rates see only the first three.
    a = aggregate(_report(S, S, V, E))
    assert a.strict == pytest.approx(2 / 3)
    assert a.lenient == pytest.approx(2 / 3)
    assert a.scoped == pytest.approx(2 / 3)
    # error_rate denominator is every non-NOT_APPLICABLE verdict.
    assert a.error_rate == pytest.approx(1 / 4)
    # An ERROR is not a decided judgement either.
    assert a.decidability_rate == pytest.approx(3 / 4)


def test_error_rate_denominator_excludes_not_applicable_only() -> None:
    a = aggregate(_report(S, E, NA, NA))
    assert a.error_rate == pytest.approx(1 / 2)


def test_undecidable_lowers_decidability_rate() -> None:
    a = aggregate(_report(S, V, U, U))
    assert a.decidability_rate == pytest.approx(2 / 4)
    assert a.error_rate == pytest.approx(0.0)


def test_run_valid_when_error_rate_at_or_below_one_percent() -> None:
    # 1 ERROR out of 100 non-NOT_APPLICABLE verdicts == exactly 1%.
    a = aggregate(_report(*([S] * 99), E))
    assert a.error_rate == pytest.approx(0.01)
    assert a.run_valid is True


def test_run_invalid_when_error_rate_above_one_percent() -> None:
    # 2 ERROR out of 100 non-NOT_APPLICABLE verdicts == 2%.
    a = aggregate(_report(*([S] * 98), E, E))
    assert a.error_rate == pytest.approx(0.02)
    assert a.run_valid is False


def test_all_undecidable_scoped_is_nan_not_zero() -> None:
    a = aggregate(_report(U, U, U))
    assert math.isnan(a.scoped)
    assert not a.scoped == 0.0
    # strict/lenient still have a denominator: all failed / all passed.
    assert a.strict == pytest.approx(0.0)
    assert a.lenient == pytest.approx(1.0)
    assert a.decidability_rate == pytest.approx(0.0)


def test_all_error_pass_rates_are_nan_not_zero() -> None:
    a = aggregate(_report(E, E))
    assert math.isnan(a.strict)
    assert math.isnan(a.lenient)
    assert math.isnan(a.scoped)
    assert a.error_rate == pytest.approx(1.0)
    assert a.decidability_rate == pytest.approx(0.0)
    assert a.run_valid is False


def test_all_not_applicable_every_rate_is_nan() -> None:
    a = aggregate(_report(NA, NA))
    for rate in (a.strict, a.lenient, a.scoped, a.decidability_rate,
                 a.error_rate):
        assert math.isnan(rate)


def test_empty_report_every_rate_is_nan_and_run_not_valid() -> None:
    a = aggregate(Report(plan_id="empty"))
    for rate in (a.strict, a.lenient, a.scoped, a.decidability_rate,
                 a.error_rate):
        assert math.isnan(rate)
    # An unknown error rate cannot certify a run as valid.
    assert a.run_valid is False


def test_aggregation_is_a_plain_value_object() -> None:
    a = aggregate(_report(S, V))
    assert isinstance(a, Aggregation)
    assert set(a.model_dump()) == {
        "strict",
        "lenient",
        "scoped",
        "decidability_rate",
        "error_rate",
        "run_valid",
    }


def test_aggregate_does_not_mutate_the_report() -> None:
    report = _report(S, U, NA, E)
    before = report.model_dump()
    aggregate(report)
    assert report.model_dump() == before
