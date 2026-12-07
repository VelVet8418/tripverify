"""Temporal self-consistency: no overlapping activities, no impossible windows.

Two properties are checked together because they are the same question asked
at two scales: *can one person actually be where this plan says, when it says
it?*

1. **Within one activity** -- ``start`` must precede ``end`` **unless the
   window wraps past midnight**.
2. **Across activities** -- no two windows may intersect. Touching endpoints
   (one ends at 12:00, the next begins at 12:00) is contact, not conflict.

Cross-midnight (Review Focus #2)
--------------------------------
A naive ``start < end`` test rejects ``22:00-01:00``, an ordinary night
market. Treating *every* inverted pair as a wrap is equally wrong: a plan that
says ``22:00-14:00`` is claiming a sixteen hour nocturnal outing, which in
practice means somebody typed the wrong field. The rule adopted here is
therefore bounded: when ``end < start`` the window is read as crossing
midnight with duration ``24h - start + end``, and that reading is accepted
only while the duration stays at or below
:data:`MAX_CROSS_MIDNIGHT_MINUTES` (8 hours). Beyond the ceiling the window is
judged ``VIOLATED`` as malformed data rather than charitably reinterpreted.

Normalisation
-------------
Every window is projected onto a single trip-relative minute axis,
``(day - 1) * 1440 + minutes-since-midnight``, with a cross-midnight end
pushed a further 1440 minutes along. Three consequences follow for free:

* identical clock times on different days cannot collide
  (day 1 09:00 is minute 540, day 2 09:00 is minute 1980);
* a night tour spilling into the small hours of the next day *does* collide
  with an early activity on that day, which per-day bucketing would miss;
* overlap detection reduces to sorting by start and sweeping once, which also
  catches full containment -- the case a "compare neighbours only" scan
  silently passes.

Degenerate itineraries
----------------------
An empty plan has no window to be consistent about, so it is
``NOT_APPLICABLE`` -- not ``SATISFIED``, which would pay out for saying
nothing (Review Focus #1). A single activity, unlike for pairwise constraints,
remains genuinely checkable: its own window can be malformed.

Ordering of states follows the global boundary procedure: ``NOT_APPLICABLE``,
then decisive partial evidence (a conflict among the activities that *are*
timed cannot be undone by filling in the ones that are not), then
``UNDECIDABLE``, then ``SATISFIED``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import time
from typing import Final

from tripverify.constraints.base import Constraint
from tripverify.models import Activity, Plan
from tripverify.providers import Provider
from tripverify.verdict import Evidence, Verdict, VerdictState

__all__ = [
    "MAX_CROSS_MIDNIGHT_MINUTES",
    "MINUTES_PER_DAY",
    "TemporalConsistency",
]

#: Minutes in one day; the stride of the trip-relative time axis.
MINUTES_PER_DAY: Final[int] = 24 * 60

#: Longest ``end < start`` window still read as a genuine cross-midnight
#: activity. Anything longer is treated as a data-entry error.
MAX_CROSS_MIDNIGHT_MINUTES: Final[int] = 8 * 60


@dataclass(frozen=True)
class _Window:
    """One activity projected onto the trip-relative minute axis."""

    index: int
    poi_name: str
    day: int
    start: time
    end: time
    begin: int
    finish: int
    crosses_midnight: bool

    @property
    def duration(self) -> int:
        return self.finish - self.begin

    def describe(self) -> str:
        wrap = " (+1d)" if self.crosses_midnight else ""
        return (
            f"day {self.day} {self.start:%H:%M}-{self.end:%H:%M}{wrap} "
            f"= minutes [{self.begin}, {self.finish}) of trip"
        )


def _minutes(t: time) -> int:
    """Minutes since midnight, discarding sub-minute precision."""
    return t.hour * 60 + t.minute


def _source_key(index: int, activity: Activity) -> str:
    return f"activities[{index}]:{activity.poi_name}"


class TemporalConsistency(Constraint):
    """Activities must occupy non-overlapping, individually possible windows."""

    constraint_id = "temporal_consistency"
    scope = "activity"

    def check(
        self, plan: Plan, providers: Mapping[str, Provider]
    ) -> Verdict:
        activities = plan.activities
        if not activities:
            return self._verdict(
                VerdictState.NOT_APPLICABLE,
                elements=[],
                source_values={"activity_count": "0"},
                rationale=(
                    "Plan contains no activities, so there is no time window "
                    "to be self-consistent or inconsistent about; temporal "
                    "consistency does not apply. Note this is deliberately "
                    "not SATISFIED: an empty itinerary must not earn credit "
                    "for the absence of evidence against it."
                ),
            )

        source_values: dict[str, str] = {}
        windows: list[_Window] = []
        untimed: list[int] = []
        malformed: list[tuple[int, str]] = []

        for index, activity in enumerate(activities):
            key = _source_key(index, activity)
            start, end = activity.start, activity.end
            if start is None or end is None:
                untimed.append(index)
                source_values[key] = (
                    f"day {activity.day} "
                    f"start={'<missing>' if start is None else f'{start:%H:%M}'} "
                    f"end={'<missing>' if end is None else f'{end:%H:%M}'}"
                )
                continue
            window, problem = self._project(index, activity, start, end)
            if window is not None:
                windows.append(window)
                source_values[key] = window.describe()
            else:
                assert problem is not None
                malformed.append((index, problem))
                source_values[key] = (
                    f"day {activity.day} {start:%H:%M}-{end:%H:%M} [{problem}]"
                )

        overlaps = self._find_overlaps(windows)

        if malformed or overlaps:
            return self._violated(
                malformed, overlaps, untimed, len(activities), source_values
            )

        if untimed:
            missing = ", ".join(
                f"activities[{i}]:{activities[i].poi_name}" for i in untimed
            )
            placed = len(windows)
            return self._verdict(
                VerdictState.UNDECIDABLE,
                elements=untimed,
                element_states=_element_states(len(activities), set(), untimed),
                source_values=source_values,
                rationale=(
                    f"{len(untimed)} of {len(activities)} activities lack a "
                    f"start and/or end time ({missing}), so they cannot be "
                    f"placed on the timeline; the {placed} fully timed "
                    f"activities do not conflict, but an unplaced activity "
                    f"could occupy any window, so consistency is not "
                    f"established. Missing and explicitly null times are "
                    f"treated alike: the facts needed are unavailable, which "
                    f"is UNDECIDABLE, not a pass."
                ),
            )

        return self._verdict(
            VerdictState.SATISFIED,
            elements=list(range(len(activities))),
            element_states=_element_states(len(activities), set(), []),
            source_values=source_values,
            rationale=(
                f"All {len(windows)} activities carry a start and an end, "
                f"each window is individually possible (cross-midnight "
                f"windows within the {MAX_CROSS_MIDNIGHT_MINUTES // 60}h "
                f"ceiling are accepted), and no two windows intersect on the "
                f"trip-relative minute axis. Windows that merely touch at an "
                f"endpoint are not counted as overlapping."
            ),
        )

    # -- projection ---------------------------------------------------------

    def _project(
        self, index: int, activity: Activity, start: time, end: time
    ) -> tuple[_Window | None, str | None]:
        """Place one activity on the trip axis, or explain why it cannot be.

        Returns ``(window, None)`` on success and ``(None, reason)`` when the
        window is internally impossible.
        """
        day_offset = (activity.day - 1) * MINUTES_PER_DAY
        start_m, end_m = _minutes(start), _minutes(end)
        begin = day_offset + start_m

        if end_m > start_m:
            return (
                _Window(
                    index=index,
                    poi_name=activity.poi_name,
                    day=activity.day,
                    start=start,
                    end=end,
                    begin=begin,
                    finish=day_offset + end_m,
                    crosses_midnight=False,
                ),
                None,
            )

        if end_m == start_m:
            return None, "zero-length window: start equals end"

        duration = MINUTES_PER_DAY - start_m + end_m
        if duration > MAX_CROSS_MIDNIGHT_MINUTES:
            return None, (
                f"read as cross-midnight it would last {duration} minutes "
                f"({duration / 60:g}h), above the "
                f"{MAX_CROSS_MIDNIGHT_MINUTES // 60}h ceiling"
            )
        return (
            _Window(
                index=index,
                poi_name=activity.poi_name,
                day=activity.day,
                start=start,
                end=end,
                begin=begin,
                finish=begin + duration,
                crosses_midnight=True,
            ),
            None,
        )

    # -- overlap sweep ------------------------------------------------------

    @staticmethod
    def _find_overlaps(windows: list[_Window]) -> list[tuple[_Window, _Window]]:
        """Every intersecting pair, found by one sweep over sorted starts.

        The sweep carries the window with the largest ``finish`` seen so far,
        which is what makes containment (a long window swallowing a short one
        declared later) detectable; comparing only adjacent pairs would miss
        it. Half-open intervals mean ``begin == finish`` is contact, not
        conflict.
        """
        ordered = sorted(windows, key=lambda w: (w.begin, w.finish, w.index))
        collisions: list[tuple[_Window, _Window]] = []
        for position, window in enumerate(ordered):
            for earlier in reversed(ordered[:position]):
                if earlier.finish <= window.begin:
                    continue
                first, second = sorted(
                    (earlier, window), key=lambda w: w.index
                )
                collisions.append((first, second))
        return collisions

    # -- verdict construction ----------------------------------------------

    def _violated(
        self,
        malformed: list[tuple[int, str]],
        overlaps: list[tuple[_Window, _Window]],
        untimed: list[int],
        activity_count: int,
        source_values: dict[str, str],
    ) -> Verdict:
        reasons: list[str] = []
        touched: set[int] = set()

        for index, problem in malformed:
            touched.add(index)
            reasons.append(f"activities[{index}] has an impossible window: {problem}")

        for first, second in overlaps:
            touched.update((first.index, second.index))
            reasons.append(
                f"activities[{first.index}] ({first.describe()}) overlaps "
                f"activities[{second.index}] ({second.describe()})"
            )

        return self._verdict(
            VerdictState.VIOLATED,
            elements=sorted(touched),
            element_states=_element_states(activity_count, touched, untimed),
            source_values=source_values,
            rationale=(
                "Temporal self-consistency fails: "
                + "; ".join(reasons)
                + ". Windows are compared on a trip-relative minute axis, so "
                "identical clock times on different days do not collide, "
                "while a cross-midnight window does extend into the "
                "following day."
            ),
        )

    def _verdict(
        self,
        state: VerdictState,
        *,
        elements: list[int],
        source_values: dict[str, str],
        rationale: str,
        element_states: dict[int, VerdictState] | None = None,
    ) -> Verdict:
        return Verdict(
            constraint_id=self.constraint_id,
            state=state,
            evidence=Evidence(
                elements=elements,
                source_values=source_values,
                rationale=rationale,
                provider_version=None,  # judged from the plan alone
                element_states=element_states,
            ),
        )


def _element_states(
    activity_count: int, violated: set[int], untimed: list[int]
) -> dict[int, VerdictState]:
    """Each activity's own state, counting activities rather than pairs.

    An activity is VIOLATED when it belongs to an overlapping pair or has an
    impossible window, UNDECIDABLE when its own start or end is missing, and
    SATISFIED otherwise. Three mutually overlapping activities therefore
    count three, and two overlapping beside one clean activity count two:
    the unit is the activity, as for every other activity-scope checker,
    never the number of overlapping pairs.

    Uncertainty is attributed to the activity whose facts are missing. A
    timed activity that conflicts with nothing known is SATISFIED even
    though an untimed neighbour might, once placed, collide with it; the
    neighbour carries that doubt, and the plan-level verdict still reports
    the whole as UNDECIDABLE.
    """
    missing = set(untimed)
    states: dict[int, VerdictState] = {}
    for i in range(activity_count):
        if i in violated:
            states[i] = VerdictState.VIOLATED
        elif i in missing:
            states[i] = VerdictState.UNDECIDABLE
        else:
            states[i] = VerdictState.SATISFIED
    return states
