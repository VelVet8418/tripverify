"""Tests for logical contradiction and structured-requirement conformance.

Two distinctions carry this module.

1. **Same POI twice vs. two activities at once** (Review Focus #3). Visiting
   Zhongshan Road at noon and again at night is an ordinary itinerary, not a
   contradiction. Being in two places during the *identical* time interval is
   physically impossible. A checker that collapses these two into one rule
   either floods false positives or misses real bilocation.

2. **Omission is not satisfaction** (Review Focus #1). An empty itinerary does
   not satisfy "you must visit Gulangyu". Returning ``NOT_APPLICABLE`` (or,
   worse, ``SATISFIED``) for a plan that simply declined to mention the
   mandated POI reproduces the "rewarded withholding information" defect this
   library exists to fix.
"""

from __future__ import annotations

from datetime import time

import pytest

from tripverify.constraints.structural import LogicalConsistency, RequiredPOI
from tripverify.models import Activity, Plan
from tripverify.verdict import VerdictState


def act(
    name: str,
    day: int = 1,
    start: time | None = None,
    end: time | None = None,
) -> Activity:
    return Activity(poi_name=name, day=day, start=start, end=end)


# ===========================================================================
# LogicalConsistency
# ===========================================================================


def test_constraint_ids_match_entry_point_names() -> None:
    assert LogicalConsistency.constraint_id == "logical_consistency"
    assert RequiredPOI.constraint_id == "required_poi"
    assert LogicalConsistency().check(Plan(days=1), {}).constraint_id == (
        "logical_consistency"
    )
    assert RequiredPOI([]).check(Plan(days=1), {}).constraint_id == (
        "required_poi"
    )


def test_same_poi_twice_same_day_different_times_is_SATISFIED() -> None:
    # Review Focus #3: lunch and dinner on the same street is legal.
    plan = Plan(
        days=1,
        activities=[
            act("中山路", 1, time(12, 0), time(13, 0)),
            act("中山路", 1, time(19, 0), time(21, 0)),
        ],
    )
    v = LogicalConsistency().check(plan, {})
    assert v.state is VerdictState.SATISFIED


def test_same_poi_same_clock_times_on_different_days_is_SATISFIED() -> None:
    # Identical POI *and* identical clock times, but on different days: no one
    # has to be in two places. Each day also carries a second activity so the
    # day is genuinely comparable (see the NOT_APPLICABLE test below).
    plan = Plan(
        days=2,
        activities=[
            act("鼓浪屿", 1, time(9, 0), time(12, 0)),
            act("南普陀", 1, time(14, 0), time(16, 0)),
            act("鼓浪屿", 2, time(9, 0), time(12, 0)),
            act("曾厝垵", 2, time(14, 0), time(16, 0)),
        ],
    )
    assert LogicalConsistency().check(plan, {}).state is VerdictState.SATISFIED


def test_two_activities_identical_timeslot_is_VIOLATED() -> None:
    # A person cannot be in two places during the same interval.
    plan = Plan(
        days=1,
        activities=[
            act("鼓浪屿", 1, time(9, 0), time(12, 0)),
            act("南普陀", 1, time(9, 0), time(12, 0)),
        ],
    )
    v = LogicalConsistency().check(plan, {})
    assert v.state is VerdictState.VIOLATED
    assert v.evidence.elements == [0, 1]
    assert any("鼓浪屿" in s for s in v.evidence.source_values.values())
    assert any("南普陀" in s for s in v.evidence.source_values.values())


def test_identical_timeslot_same_poi_listed_twice_is_VIOLATED() -> None:
    # Same POI *and* same interval is a duplicated record, not a second visit:
    # the plan asserts two activities at one instant either way.
    plan = Plan(
        days=1,
        activities=[
            act("中山路", 1, time(12, 0), time(13, 0)),
            act("中山路", 1, time(12, 0), time(13, 0)),
        ],
    )
    assert LogicalConsistency().check(plan, {}).state is VerdictState.VIOLATED


def test_merely_overlapping_intervals_are_not_this_constraints_business() -> (
    None
):
    # 09:00-12:00 vs 11:00-13:00 overlap but are not *identical*; partial
    # overlap belongs to temporal_consistency, not to bilocation detection.
    plan = Plan(
        days=1,
        activities=[
            act("鼓浪屿", 1, time(9, 0), time(12, 0)),
            act("南普陀", 1, time(11, 0), time(13, 0)),
        ],
    )
    assert LogicalConsistency().check(plan, {}).state is VerdictState.SATISFIED


def test_empty_plan_is_NOT_APPLICABLE() -> None:
    # No pair of activities exists, so no contradiction can be asserted.
    # (Unlike RequiredPOI, this checker verifies nothing was *promised*.)
    v = LogicalConsistency().check(Plan(days=1, activities=[]), {})
    assert v.state is VerdictState.NOT_APPLICABLE


def test_single_activity_is_NOT_APPLICABLE() -> None:
    plan = Plan(days=1, activities=[act("鼓浪屿", 1, time(9, 0), time(12, 0))])
    assert (
        LogicalConsistency().check(plan, {}).state
        is VerdictState.NOT_APPLICABLE
    )


def test_activities_on_distinct_days_only_is_NOT_APPLICABLE() -> None:
    # One activity per day: no same-day pair exists at all.
    plan = Plan(
        days=2,
        activities=[
            act("鼓浪屿", 1, time(9, 0), time(12, 0)),
            act("南普陀", 2, time(9, 0), time(12, 0)),
        ],
    )
    assert (
        LogicalConsistency().check(plan, {}).state
        is VerdictState.NOT_APPLICABLE
    )


def test_missing_times_are_UNDECIDABLE() -> None:
    # Both activities on day 1 have no clock times: they might coincide or
    # might not, and guessing either way is how UNDECIDABLE gets silently
    # folded away.
    plan = Plan(days=1, activities=[act("鼓浪屿", 1), act("南普陀", 1)])
    v = LogicalConsistency().check(plan, {})
    assert v.state is VerdictState.UNDECIDABLE
    assert "<missing>" in v.evidence.source_values.values()


def test_half_specified_interval_is_UNDECIDABLE() -> None:
    # start known, end absent: the interval is not comparable for equality.
    plan = Plan(
        days=1,
        activities=[
            act("鼓浪屿", 1, time(9, 0), time(12, 0)),
            act("南普陀", 1, time(9, 0), None),
        ],
    )
    v = LogicalConsistency().check(plan, {})
    assert v.state is VerdictState.UNDECIDABLE
    assert "time" in v.evidence.rationale.lower()


def test_undecidable_is_not_returned_when_a_real_conflict_exists() -> None:
    # Boundary order: a definite VIOLATED outranks unknown-time pairs.
    plan = Plan(
        days=1,
        activities=[
            act("鼓浪屿", 1, time(9, 0), time(12, 0)),
            act("南普陀", 1, time(9, 0), time(12, 0)),
            act("曾厝垵", 1),
        ],
    )
    v = LogicalConsistency().check(plan, {})
    assert v.state is VerdictState.VIOLATED
    assert v.evidence.elements == [0, 1]


def test_untimed_activity_alone_on_its_day_does_not_taint_the_verdict() -> None:
    # Day 2's untimed activity has no same-day neighbour, so it cannot
    # possibly conflict; day 1 is fully determined and clean.
    plan = Plan(
        days=2,
        activities=[
            act("鼓浪屿", 1, time(9, 0), time(12, 0)),
            act("南普陀", 1, time(14, 0), time(16, 0)),
            act("曾厝垵", 2),
        ],
    )
    assert LogicalConsistency().check(plan, {}).state is VerdictState.SATISFIED


def test_three_way_collision_reports_every_element() -> None:
    plan = Plan(
        days=1,
        activities=[
            act("A", 1, time(9, 0), time(10, 0)),
            act("B", 1, time(9, 0), time(10, 0)),
            act("C", 1, time(9, 0), time(10, 0)),
        ],
    )
    v = LogicalConsistency().check(plan, {})
    assert v.state is VerdictState.VIOLATED
    assert v.evidence.elements == [0, 1, 2]


def test_logical_consistency_is_deterministic() -> None:
    plan = Plan(
        days=1,
        activities=[
            act("A", 1, time(9, 0), time(10, 0)),
            act("B", 1, time(9, 0), time(10, 0)),
        ],
    )
    assert LogicalConsistency().check(plan, {}) == LogicalConsistency().check(
        plan, {}
    )


# ===========================================================================
# RequiredPOI
# ===========================================================================


def test_required_poi_present_satisfied() -> None:
    plan = Plan(days=1, activities=[act("鼓浪屿"), act("南普陀")])
    v = RequiredPOI(["鼓浪屿"]).check(plan, {})
    assert v.state is VerdictState.SATISFIED
    assert v.evidence.elements == [0]


def test_all_required_pois_present_satisfied() -> None:
    plan = Plan(days=2, activities=[act("鼓浪屿"), act("南普陀", 2)])
    v = RequiredPOI(["南普陀", "鼓浪屿"]).check(plan, {})
    assert v.state is VerdictState.SATISFIED
    assert v.evidence.elements == [0, 1]


def test_required_poi_absent_violated() -> None:
    v = RequiredPOI(["鼓浪屿"]).check(
        Plan(days=1, activities=[Activity(poi_name="南普陀", day=1)]), {}
    )
    assert v.state is VerdictState.VIOLATED
    assert v.evidence.source_values["鼓浪屿"] == "<missing>"


def test_required_poi_on_empty_plan_is_VIOLATED() -> None:
    # Review Focus #1: writing nothing must not satisfy "must visit Gulangyu",
    # and must not be excused as NOT_APPLICABLE either.
    v = RequiredPOI(["鼓浪屿"]).check(Plan(days=1, activities=[]), {})
    assert v.state is VerdictState.VIOLATED
    assert v.state is not VerdictState.NOT_APPLICABLE
    assert v.state is not VerdictState.SATISFIED
    assert v.evidence.source_values["鼓浪屿"] == "<missing>"


def test_partially_satisfied_requirement_is_VIOLATED() -> None:
    plan = Plan(days=1, activities=[act("鼓浪屿")])
    v = RequiredPOI(["鼓浪屿", "南普陀"]).check(plan, {})
    assert v.state is VerdictState.VIOLATED
    assert v.evidence.source_values["南普陀"] == "<missing>"
    assert v.evidence.source_values["鼓浪屿"] != "<missing>"
    assert "南普陀" in v.evidence.rationale


def test_no_required_names_is_NOT_APPLICABLE() -> None:
    # Nothing was demanded, so there is nothing to check — distinct from
    # "something was demanded and the plan is empty".
    v = RequiredPOI([]).check(Plan(days=1, activities=[act("鼓浪屿")]), {})
    assert v.state is VerdictState.NOT_APPLICABLE


def test_no_required_names_on_empty_plan_is_NOT_APPLICABLE() -> None:
    v = RequiredPOI([]).check(Plan(days=1, activities=[]), {})
    assert v.state is VerdictState.NOT_APPLICABLE


def test_matching_is_literal_not_fuzzy() -> None:
    # Spec 5.2: only literal matching of structured explicit requirements.
    # "鼓浪屿风景区" is not "鼓浪屿"; no substring, synonym or embedding match.
    plan = Plan(days=1, activities=[act("鼓浪屿风景区")])
    assert RequiredPOI(["鼓浪屿"]).check(plan, {}).state is VerdictState.VIOLATED


def test_matching_is_case_sensitive() -> None:
    plan = Plan(days=1, activities=[act("Gulangyu")])
    assert (
        RequiredPOI(["gulangyu"]).check(plan, {}).state is VerdictState.VIOLATED
    )


def test_required_name_is_stripped_like_poi_name() -> None:
    # Activity.poi_name is stripped at the model boundary; the requirement
    # side must agree or identical strings would fail to match.
    plan = Plan(days=1, activities=[Activity(poi_name="  鼓浪屿 ", day=1)])
    assert plan.activities[0].poi_name == "鼓浪屿"
    assert (
        RequiredPOI([" 鼓浪屿 "]).check(plan, {}).state is VerdictState.SATISFIED
    )


def test_duplicate_required_names_are_deduplicated() -> None:
    v = RequiredPOI(["鼓浪屿", "鼓浪屿"]).check(Plan(days=1), {})
    assert v.state is VerdictState.VIOLATED
    assert list(v.evidence.source_values) == ["鼓浪屿"]


def test_repeated_visit_still_satisfies_and_lists_both_indices() -> None:
    plan = Plan(
        days=1,
        activities=[
            act("中山路", 1, time(12, 0), time(13, 0)),
            act("中山路", 1, time(19, 0), time(21, 0)),
        ],
    )
    v = RequiredPOI(["中山路"]).check(plan, {})
    assert v.state is VerdictState.SATISFIED
    assert v.evidence.elements == [0, 1]


@pytest.mark.parametrize("bad", ["", "   ", "\t"])
def test_blank_required_name_is_rejected_at_construction(bad: str) -> None:
    # Review Focus #4: an empty string is malformed input, not "no
    # requirement". It must not silently degrade into NOT_APPLICABLE.
    with pytest.raises(ValueError):
        RequiredPOI([bad])


def test_required_poi_never_consults_providers() -> None:
    # Pure structural matching: no provider, hence never UNDECIDABLE.
    class Exploding:
        version = "v0"

        def lookup(self, entity: str, field: str) -> object:
            raise AssertionError("RequiredPOI must not pull from providers")

    plan = Plan(days=1, activities=[act("鼓浪屿")])
    v = RequiredPOI(["鼓浪屿"]).check(plan, {"routing": Exploding()})  # type: ignore[dict-item]
    assert v.state is VerdictState.SATISFIED
    assert v.evidence.provider_version is None


def test_required_poi_is_deterministic() -> None:
    plan = Plan(days=1, activities=[act("南普陀")])
    c = RequiredPOI(["鼓浪屿", "南普陀"])
    assert c.check(plan, {}) == c.check(plan, {})
