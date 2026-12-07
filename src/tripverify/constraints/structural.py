"""Logical contradiction and structured-requirement conformance.

Two checkers live here, and the reason they share a module is that both judge
the *shape* of a plan rather than any external fact: neither consults a
provider, so neither can ever be ``UNDECIDABLE`` for lack of an outside
lookup. Their only source of uncertainty is the plan's own missing fields.

:class:`LogicalConsistency`
    Detects bilocation — two activities claiming the *identical* interval on
    the same day. The discrimination that matters (Review Focus #3) is that
    *the same POI visited twice at different times is perfectly legal*: a
    lunchtime and an evening stroll down the same street is an ordinary
    itinerary, not a contradiction. Only simultaneity is impossible. A checker
    that flags repeat visits punishes realistic plans; one that only
    deduplicates POI names misses genuine bilocation. They are separate
    questions and are tested separately.

    Partial overlap (09:00–12:00 against 11:00–13:00) is deliberately *not*
    judged here — that is ``temporal_consistency``'s job, and it needs the
    cross-midnight normalisation this checker has no business duplicating.
    Here, equality of intervals is the whole rule, which keeps the verdict
    exact: two identical timestamps cannot be explained away.

:class:`RequiredPOI`
    Judges whether the POIs a query explicitly named appear in the itinerary.
    Per spec 5.2 this is **literal matching of structured explicit
    requirements only** — no fuzzy matching, no synonyms, no embeddings. A
    semantic matcher would make the verdict non-deterministic and would smear
    the boundary between "the plan satisfies the requirement" and "the plan
    says something vaguely related".

    The load-bearing rule (Review Focus #1): an empty itinerary against
    "must visit Gulangyu" is ``VIOLATED``, never ``NOT_APPLICABLE`` and never
    ``SATISFIED``. Writing nothing cannot discharge a requirement. Excusing
    silence is exactly the "rewarded withholding information" defect this
    library exists to fix — the cheapest way to score well would otherwise be
    to emit an empty plan.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import time
from typing import Final

from tripverify.constraints.base import Constraint
from tripverify.models import Activity, Plan
from tripverify.providers import Provider
from tripverify.verdict import Evidence, Verdict, VerdictState

__all__ = ["LogicalConsistency", "RequiredPOI"]

#: Marker used in ``Evidence.source_values`` for a fact the plan never stated.
MISSING: Final[str] = "<missing>"


def _fmt_time(t: time | None) -> str:
    return MISSING if t is None else t.isoformat(timespec="minutes")


def _describe(index: int, a: Activity) -> tuple[str, str]:
    """Render one activity as a ``source_values`` entry."""
    return (
        f"activity[{index}]",
        f"day {a.day} {_fmt_time(a.start)}-{_fmt_time(a.end)} {a.poi_name}",
    )


class LogicalConsistency(Constraint):
    """No two activities may occupy the identical interval on the same day."""

    constraint_id = "logical_consistency"
    scope = "activity"

    def check(
        self, plan: Plan, providers: Mapping[str, Provider]
    ) -> Verdict:
        # Group by day: activities on different days never compete for the
        # same moment, even when their clock times coincide exactly.
        by_day: dict[int, list[int]] = {}
        for i, a in enumerate(plan.activities):
            by_day.setdefault(a.day, []).append(i)

        comparable_days = [d for d, idx in by_day.items() if len(idx) > 1]
        if not comparable_days:
            # Zero or one activity per day: no pair exists, so no
            # contradiction is even expressible. Unlike RequiredPOI, this
            # checker verifies nothing was promised, so an empty plan owes
            # nothing and NOT_APPLICABLE is honest rather than generous.
            return self._verdict(
                VerdictState.NOT_APPLICABLE,
                [],
                {},
                "No day holds two or more activities, so no two activities "
                "can contradict each other.",
            )

        # Collision groups: identical (day, start, end) with both ends known.
        slots: dict[tuple[int, time, time], list[int]] = {}
        unknown: list[int] = []
        for day in sorted(comparable_days):
            for i in by_day[day]:
                a = plan.activities[i]
                if a.start is None or a.end is None:
                    # A half-specified interval is not comparable for
                    # equality, and it shares a day with at least one other
                    # activity, so it *might* collide.
                    unknown.append(i)
                    continue
                slots.setdefault((day, a.start, a.end), []).append(i)

        clashes = sorted(
            (group for group in slots.values() if len(group) > 1),
            key=lambda g: g[0],
        )
        # Each judged activity's own state. Only activities sharing a day with
        # another are judged at all; a lone activity on its day can clash with
        # nothing and is not counted. An untimed activity carries the doubt
        # about whether it collides, not the timed ones beside it.
        judged = sorted(i for d in comparable_days for i in by_day[d])
        clashing = {i for group in clashes for i in group}
        missing = set(unknown)
        element_states: dict[int, VerdictState] = {}
        for i in judged:
            if i in clashing:
                element_states[i] = VerdictState.VIOLATED
            elif i in missing:
                element_states[i] = VerdictState.UNDECIDABLE
            else:
                element_states[i] = VerdictState.SATISFIED
        if clashes:
            # Boundary order: a definite violation outranks unknown-time
            # pairs. Partial evidence already settles the question.
            elements = sorted({i for group in clashes for i in group})
            source_values = dict(
                _describe(i, plan.activities[i]) for i in elements
            )
            descriptions = [
                " and ".join(
                    f"{plan.activities[i].poi_name!r} (activity[{i}])"
                    for i in group
                )
                + f" share day {plan.activities[group[0]].day} "
                + f"{_fmt_time(plan.activities[group[0]].start)}-"
                + f"{_fmt_time(plan.activities[group[0]].end)}"
                for group in clashes
            ]
            return self._verdict(
                VerdictState.VIOLATED,
                elements,
                source_values,
                element_states=element_states,
                rationale="A traveller cannot be in two activities at once: "
                + "; ".join(descriptions)
                + ". (Note this is simultaneity, not repetition: the same POI "
                "at two different times would be legal.)",
            )

        if unknown:
            source_values = dict(
                _describe(i, plan.activities[i]) for i in sorted(unknown)
            )
            for i in sorted(unknown):
                source_values[f"activity[{i}].interval"] = MISSING
            return self._verdict(
                VerdictState.UNDECIDABLE,
                sorted(unknown),
                source_values,
                element_states=element_states,
                rationale="Cannot assert consistency: "
                f"{len(unknown)} activity(ies) sharing a day with others "
                "have no complete start/end time, so an identical-interval "
                "collision can neither be confirmed nor ruled out. Reporting "
                "SATISFIED here would reward omitting the times.",
            )

        return self._verdict(
            VerdictState.SATISFIED,
            judged,
            dict(
                _describe(i, plan.activities[i])
                for d in sorted(comparable_days)
                for i in by_day[d]
            ),
            element_states=element_states,
            rationale="Every activity sharing a day with another has a complete time "
            "interval, and no two of them are identical. Repeat visits to "
            "one POI at different times are not contradictions.",
        )

    def _verdict(
        self,
        state: VerdictState,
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
                provider_version=None,
                element_states=element_states,
            ),
        )


class RequiredPOI(Constraint):
    """Every explicitly mandated POI must appear in the itinerary.

    ``names`` are the POIs a structured query named. They are stripped (to
    match ``Activity.poi_name``, which the model layer strips) and
    de-duplicated while preserving order. A blank name is malformed input and
    is rejected here, at construction, rather than being quietly dropped into
    "no requirement".
    """

    constraint_id = "required_poi"

    def __init__(self, names: Sequence[str]) -> None:
        normalised: list[str] = []
        for raw in names:
            if not isinstance(raw, str):
                raise TypeError(
                    f"required POI names must be strings, got {type(raw).__name__}"
                )
            name = raw.strip()
            if not name:
                # Review Focus #4: "" is malformed, not "nothing required".
                raise ValueError(
                    "required POI name must not be empty or whitespace-only"
                )
            if name not in normalised:
                normalised.append(name)
        self.names: list[str] = normalised

    def check(
        self, plan: Plan, providers: Mapping[str, Provider]
    ) -> Verdict:
        if not self.names:
            # Genuinely nothing to check. Distinct from "something was
            # required and the plan is empty", which is VIOLATED below.
            return self._verdict(
                VerdictState.NOT_APPLICABLE,
                [],
                {},
                "The query named no mandatory POI, so there is no "
                "conformance requirement to verify.",
            )

        # Literal, exact matching only (spec 5.2). Both sides are stripped;
        # nothing else is normalised — no case folding, no substring match,
        # no synonyms, no embeddings.
        occurrences: dict[str, list[int]] = {}
        for i, a in enumerate(plan.activities):
            occurrences.setdefault(a.poi_name, []).append(i)

        source_values: dict[str, str] = {}
        matched: list[int] = []
        missing: list[str] = []
        for name in self.names:
            hits = occurrences.get(name)
            if hits:
                matched.extend(hits)
                source_values[name] = ", ".join(
                    f"activity[{i}]" for i in hits
                )
            else:
                missing.append(name)
                source_values[name] = MISSING

        if missing:
            return self._verdict(
                VerdictState.VIOLATED,
                sorted(set(matched)),
                source_values,
                f"{len(missing)} of {len(self.names)} mandated POI(s) never "
                f"appear in the itinerary: {', '.join(missing)}. "
                f"The plan lists {len(plan.activities)} activity(ies); "
                "omitting a required POI does not satisfy the requirement.",
            )

        return self._verdict(
            VerdictState.SATISFIED,
            sorted(set(matched)),
            source_values,
            f"All {len(self.names)} mandated POI(s) appear in the itinerary "
            "under an exactly matching name.",
        )

    def _verdict(
        self,
        state: VerdictState,
        elements: list[int],
        source_values: dict[str, str],
        rationale: str,
    ) -> Verdict:
        return Verdict(
            constraint_id=self.constraint_id,
            state=state,
            evidence=Evidence(
                elements=elements,
                source_values=source_values,
                rationale=rationale,
                provider_version=None,
            ),
        )
