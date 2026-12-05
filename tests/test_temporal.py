"""Tests for the temporal self-consistency constraint.

The headline property (Review Focus #2): a naive ``start < end`` comparison
declares the perfectly ordinary 22:00-01:00 night market illegal. Intervals
are therefore normalised onto a trip-relative minute axis where a
cross-midnight end simply lands 1440 minutes further along — but only when the
resulting duration stays within the 8 hour plausibility ceiling, beyond which
``end < start`` is far likelier to be a data-entry error than a genuine
all-night excursion.
"""

from __future__ import annotations

from datetime import time

import pytest

from tripverify.constraints.base import run_constraint
from tripverify.constraints.temporal import (
    MAX_CROSS_MIDNIGHT_MINUTES,
    TemporalConsistency,
)
from tripverify.models import Activity, Plan
from tripverify.verdict import VerdictState

# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def act(
    name: str,
    day: int = 1,
    start: time | None = None,
    end: time | None = None,
) -> Activity:
    return Activity(poi_name=name, day=day, start=start, end=end)


def check(*activities: Activity, days: int = 3) -> object:
    plan = Plan(days=days, activities=list(activities))
    return TemporalConsistency().check(plan, {})


# --------------------------------------------------------------------------
# overlap detection
# --------------------------------------------------------------------------


def test_overlapping_same_day_activities_violated() -> None:
    v = check(
        act("鼓浪屿", 1, time(9, 0), time(12, 0)),
        act("南普陀", 1, time(11, 0), time(13, 0)),
    )
    assert v.state is VerdictState.VIOLATED
    assert v.evidence.elements == [0, 1]
    assert "overlap" in v.evidence.rationale.lower()


def test_non_overlapping_same_day_activities_satisfied() -> None:
    v = check(
        act("鼓浪屿", 1, time(9, 0), time(11, 30)),
        act("南普陀", 1, time(13, 0), time(15, 0)),
    )
    assert v.state is VerdictState.SATISFIED


def test_abutting_intervals_are_not_an_overlap() -> None:
    # Boundary: one ends exactly when the next begins. Touching, not crossing.
    v = check(
        act("鼓浪屿", 1, time(9, 0), time(12, 0)),
        act("南普陀", 1, time(12, 0), time(14, 0)),
    )
    assert v.state is VerdictState.SATISFIED


def test_one_minute_of_intersection_is_an_overlap() -> None:
    v = check(
        act("鼓浪屿", 1, time(9, 0), time(12, 0)),
        act("南普陀", 1, time(11, 59), time(14, 0)),
    )
    assert v.state is VerdictState.VIOLATED


def test_fully_contained_interval_is_an_overlap() -> None:
    # Containment is the case a naive "compare consecutive pairs" scan misses.
    v = check(
        act("环岛路", 1, time(9, 0), time(18, 0)),
        act("咖啡馆", 1, time(10, 0), time(11, 0)),
    )
    assert v.state is VerdictState.VIOLATED
    assert v.evidence.elements == [0, 1]


def test_overlap_detected_regardless_of_declaration_order() -> None:
    # The later-starting activity is listed first; sorting must normalise it.
    v = check(
        act("南普陀", 1, time(11, 0), time(13, 0)),
        act("鼓浪屿", 1, time(9, 0), time(12, 0)),
    )
    assert v.state is VerdictState.VIOLATED
    assert sorted(v.evidence.elements) == [0, 1]


def test_different_days_never_overlap() -> None:
    # Same wall-clock window on two different days is not a conflict.
    v = check(
        act("鼓浪屿", 1, time(9, 0), time(12, 0)),
        act("鼓浪屿", 2, time(9, 0), time(12, 0)),
    )
    assert v.state is VerdictState.SATISFIED


def test_three_activities_report_every_colliding_pair() -> None:
    v = check(
        act("A", 1, time(9, 0), time(12, 0)),
        act("B", 1, time(11, 0), time(13, 0)),
        act("C", 1, time(12, 30), time(14, 0)),
    )
    assert v.state is VerdictState.VIOLATED
    assert v.evidence.elements == [0, 1, 2]


# --------------------------------------------------------------------------
# cross-midnight handling (Review Focus #2)
# --------------------------------------------------------------------------


def test_cross_midnight_interval_is_satisfied() -> None:
    # 22:00-01:00 is a legal three-hour night tour, not an inverted interval.
    v = check(act("夜市", 1, time(22, 0), time(1, 0)))
    assert v.state is VerdictState.SATISFIED


def test_cross_midnight_exactly_eight_hours_is_satisfied() -> None:
    # Boundary: the ceiling is inclusive.
    v = check(act("通宵巴士", 1, time(22, 0), time(6, 0)))
    assert v.state is VerdictState.SATISFIED
    assert MAX_CROSS_MIDNIGHT_MINUTES == 8 * 60


def test_cross_midnight_longer_than_8h_violated() -> None:
    # 22:00-14:00 would be a 16 hour "night tour": a data error, not a plan.
    v = check(act("夜市", 1, time(22, 0), time(14, 0)))
    assert v.state is VerdictState.VIOLATED
    assert v.evidence.elements == [0]
    assert "8" in v.evidence.rationale


def test_cross_midnight_spill_collides_with_next_morning() -> None:
    # The night tour runs into day 2; an 00:30 activity on day 2 conflicts.
    v = check(
        act("夜市", 1, time(22, 0), time(2, 0)),
        act("早茶", 2, time(0, 30), time(1, 30)),
    )
    assert v.state is VerdictState.VIOLATED
    assert v.evidence.elements == [0, 1]


def test_cross_midnight_spill_clear_of_next_morning_is_satisfied() -> None:
    v = check(
        act("夜市", 1, time(22, 0), time(2, 0)),
        act("早茶", 2, time(8, 0), time(9, 0)),
    )
    assert v.state is VerdictState.SATISFIED


def test_zero_length_interval_is_violated() -> None:
    # start == end is neither "start before end" nor a cross-midnight wrap.
    v = check(act("打卡点", 1, time(9, 0), time(9, 0)))
    assert v.state is VerdictState.VIOLATED
    assert "zero-length" in v.evidence.rationale.lower()


# --------------------------------------------------------------------------
# missing data -> UNDECIDABLE (never silently SATISFIED)
# --------------------------------------------------------------------------


def test_missing_times_are_UNDECIDABLE() -> None:
    v = check(act("鼓浪屿", 1), act("南普陀", 1))
    assert v.state is VerdictState.UNDECIDABLE
    assert v.evidence.elements == [0, 1]


def test_only_start_present_is_UNDECIDABLE() -> None:
    v = check(act("鼓浪屿", 1, start=time(9, 0)))
    assert v.state is VerdictState.UNDECIDABLE


def test_only_end_present_is_UNDECIDABLE() -> None:
    v = check(act("鼓浪屿", 1, end=time(12, 0)))
    assert v.state is VerdictState.UNDECIDABLE


def test_partially_timed_plan_without_conflict_is_UNDECIDABLE() -> None:
    # Two placeable activities that do not collide, plus one untimed: the
    # untimed one could sit anywhere, so the plan is not provably consistent.
    v = check(
        act("鼓浪屿", 1, time(9, 0), time(11, 0)),
        act("南普陀", 1, time(13, 0), time(15, 0)),
        act("中山路", 1),
    )
    assert v.state is VerdictState.UNDECIDABLE
    assert v.evidence.elements == [2]


def test_known_overlap_outranks_missing_times() -> None:
    # Decisive partial evidence beats UNDECIDABLE: no assignment of the
    # untimed activity can repair an overlap that already exists.
    v = check(
        act("鼓浪屿", 1, time(9, 0), time(12, 0)),
        act("南普陀", 1, time(11, 0), time(13, 0)),
        act("中山路", 1),
    )
    assert v.state is VerdictState.VIOLATED


# --------------------------------------------------------------------------
# degenerate itineraries
# --------------------------------------------------------------------------


def test_empty_plan_is_NOT_APPLICABLE() -> None:
    # No interval exists, so there is nothing to be consistent or
    # inconsistent about. Returning SATISFIED would reward an empty answer
    # (Review Focus #1).
    v = TemporalConsistency().check(Plan(days=3, activities=[]), {})
    assert v.state is VerdictState.NOT_APPLICABLE
    assert v.evidence.elements == []


def test_single_fully_timed_activity_is_SATISFIED() -> None:
    # Unlike pairwise constraints, a lone interval is still checkable: it can
    # be internally inconsistent. A well-formed one is genuinely SATISFIED.
    v = check(act("鼓浪屿", 1, time(9, 0), time(12, 0)))
    assert v.state is VerdictState.SATISFIED


def test_single_untimed_activity_is_UNDECIDABLE() -> None:
    v = check(act("鼓浪屿", 1))
    assert v.state is VerdictState.UNDECIDABLE


# --------------------------------------------------------------------------
# evidence and plumbing
# --------------------------------------------------------------------------


def test_constraint_id_is_stable() -> None:
    assert TemporalConsistency.constraint_id == "temporal_consistency"
    v = check(act("鼓浪屿", 1, time(9, 0), time(12, 0)))
    assert v.constraint_id == "temporal_consistency"


def test_evidence_records_normalised_windows_and_no_provider() -> None:
    v = check(act("夜市", 1, time(22, 0), time(1, 0)))
    assert v.evidence.provider_version is None
    assert any("22:00" in s for s in v.evidence.source_values.values())


def test_runs_cleanly_through_the_isolation_executor() -> None:
    plan = Plan(days=1, activities=[act("夜市", 1, time(22, 0), time(1, 0))])
    v = run_constraint(TemporalConsistency(), plan, {})
    assert v.state is VerdictState.SATISFIED


@pytest.mark.parametrize("repeat", range(3))
def test_judgement_is_deterministic(repeat: int) -> None:
    plan = Plan(
        days=2,
        activities=[
            act("A", 1, time(9, 0), time(12, 0)),
            act("B", 1, time(11, 0), time(13, 0)),
            act("C", 2),
        ],
    )
    first = TemporalConsistency().check(plan, {})
    second = TemporalConsistency().check(plan, {})
    assert first == second
