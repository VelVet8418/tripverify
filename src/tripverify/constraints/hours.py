"""Opening hours: does each visit fall inside the POI's published window?

The check pulls published hours from the provider named ``"poi"`` — the fields
``opentime`` and ``endtime`` — and compares them with the window the itinerary
claims for that visit. Nothing here invents hours: a POI the provider does not
know about is ``UNDECIDABLE``, never a pass.

Why this constraint exists: twelve model-generated itineraries once verified
as fully ``SATISFIED`` while three of them scheduled an island visit after the
last ferry of the day. No opening-hours checker was registered, so the report
never mentioned opening hours, and "I did not look" was indistinguishable from
"I looked and it was fine".

Minutes since midnight, not ``datetime.time``
=============================================
``endtime`` is ``"24:00"`` for a number of real rows, which is not a valid
:class:`datetime.time` and cannot be parsed by the model layer. All arithmetic
here is therefore on integer minutes since midnight, where ``"24:00"`` is
simply 1440, and :func:`parse_clock` accepts it deliberately. The asymmetry
with the degenerate window below is the whole point: ``00:00``-``24:00`` says
"all day" in six characters that mean one thing, while ``00:00``-``00:00``
says nothing in six characters that mean two.

Cross-midnight, on both sides
=============================
A window whose end is less than or equal to its start -- *except* when both
are ``0`` -- is read as crossing midnight, and its end gains 1440 minutes. So
``17:00-02:00`` becomes minutes ``[1020, 1560]`` and a 20:00-23:00 visit sits
inside it. The same rule is applied to the *visit*: an activity whose end
precedes its start is read as running into the small hours.

That ``+24h`` reading is the same one the ChinaTravel benchmark's
``Is_attractions_correct`` applies, and it is adopted here deliberately rather
than by coincidence. This library is measured against that checker, so a
disagreement between the two must never turn out to be an artefact of how
either side reads an inverted window: when they differ, the difference should
be about judgement, not about arithmetic.

One case needs the comparison tried twice. A visit written ``00:30-01:30``
against a ``17:00-02:00`` window reads, on the clock, as starting sixteen and a
half hours *before* opening -- yet it plainly belongs to the previous
evening's session. So when the opening window crosses midnight and the visit
starts before the opening time, the comparison is retried with the visit
shifted forward by 1440 minutes. The retry is not an amnesty: a ``01:00-03:00``
visit still overruns a market that closes at ``02:00``, and is ``VIOLATED``.

Agreement with ``temporal_consistency``
=======================================
The inverted-visit reading is bounded by the *same* constant
:data:`~tripverify.constraints.temporal.MAX_CROSS_MIDNIGHT_MINUTES` that
:mod:`~tripverify.constraints.temporal` uses, imported rather than restated,
so the kernel holds one cross-midnight ceiling and not two. A visit whose
inverted reading would exceed that ceiling (``22:00-14:00``, i.e. somebody
typed the wrong field) is not charitably reinterpreted here; neither is it
re-punished. ``temporal_consistency`` owns that defect and reports it
``VIOLATED``. This constraint reports that it cannot place such a visit on the
clock at all, which is ``UNDECIDABLE``: an incoherent claim about *when* is
not evidence about *opening hours*, and counting the same malformed window as
two independent violations would double its weight in every aggregate.

Why ``00:00``-``00:00`` is ``UNDECIDABLE``
==========================================
Two rows in the real sandbox data publish ``opentime`` ``00:00`` and
``endtime`` ``00:00``. Those six characters carry two incompatible meanings
and the data gives no way to choose between them:

* *open around the clock* -- the generic reading of a 24-hour venue, in which
  case every visit is inside the window; or
* *hours were never recorded* -- a zero-filled cell, in which case nothing at
  all is known.

Three readings were available and two of them are indefensible.
``SATISFIED`` adopts the first meaning as fact and would launder a visit to a
POI whose hours nobody ever wrote down into positive evidence of compliance --
a guess promoted to a pass, which is the exact failure mode this library
exists to measure. ``VIOLATED`` adopts the second meaning *and then blames the
plan for it*: nothing about the itinerary has been shown to be wrong, and a
generator cannot repair a verdict caused by a gap in the reference data.
``UNDECIDABLE`` is the only state that reports the situation as it is -- the
question is well posed, the checker ran, and the facts needed to answer are
not available -- and it is the only one that stays honest under either
meaning, because it does not pick one. Downstream, the strict convention
counts it against the score and the scoped convention drops it from the
denominator, which is precisely the choice a reader of the results should be
allowed to make for themselves.

The asymmetry is worth restating, since it is the first thing a reviewer
challenges: this is not a rule about zero-length windows. ``09:00-09:00`` is
read as crossing midnight (an all-day venue opening at nine), and
``00:00-24:00`` is read as all day. Only the literal pair ``0``/``0`` is
treated as unreadable, because only there do "all day" and "never recorded"
produce the same characters.

Missing, malformed, broken
==========================
Three different states, as elsewhere in the kernel. No ``"poi"`` provider
configured, or a provider answering :data:`~tripverify.providers.NoData`, is
``UNDECIDABLE``: a fact is unavailable. Published hours that are *present* and
unparseable (``"9am"``) are a broken data source and raise, which
:func:`~tripverify.constraints.base.run_constraint` classifies as ``ERROR`` --
reporting ``UNDECIDABLE`` there would let the scoped convention quietly drop
the case from the denominator and hide the breakage. A provider returning
something that is neither a :class:`~tripverify.providers.ProviderValue` nor
``NoData`` has breached its contract and raises for the same reason.

State precedence: any ``VIOLATED`` wins, because a demonstrated violation
cannot be undone by facts still unknown about other activities; else any
``UNDECIDABLE``, because the answerable subset is not a pass; else
``SATISFIED``. ``NOT_APPLICABLE`` only when the itinerary holds no activity at
all -- there is then no visit to place inside any window, and ``SATISFIED``
would pay out for planning nothing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import time
from typing import Any, Final

from tripverify.constraints.base import Constraint
from tripverify.constraints.temporal import (
    MAX_CROSS_MIDNIGHT_MINUTES,
    MINUTES_PER_DAY,
)
from tripverify.models import Activity, Plan
from tripverify.providers import NoData, Provider, ProviderValue
from tripverify.verdict import Evidence, Verdict, VerdictState

__all__ = [
    "CLOSE_FIELD",
    "OPEN_FIELD",
    "POI_PROVIDER",
    "OpeningHours",
    "parse_clock",
]

#: Name of the provider consulted for published opening hours.
POI_PROVIDER: Final[str] = "poi"

#: Fields requested from that provider.
OPEN_FIELD: Final[str] = "opentime"
CLOSE_FIELD: Final[str] = "endtime"

#: Evidence keys. Fixed strings: downstream analysis joins on them.
PLAN_KEY: Final[str] = "plan"
PROVIDER_KEY: Final[str] = f"provider:{POI_PROVIDER}"


# ---------------------------------------------------------------------------
# clock arithmetic
# ---------------------------------------------------------------------------


def parse_clock(text: str) -> int:
    """Minutes since midnight for a ``"HH:MM"`` reading, with ``"24:00"`` = 1440.

    ``datetime.time`` cannot hold ``"24:00"``, yet the source data uses it for
    "until the end of the day", so published hours are never routed through
    the model layer's time type. Anything that is not a two-field clock
    reading in ``0:00``-``24:00`` raises :class:`ValueError`: hours that are
    present but unreadable are a broken data source, reported as ``ERROR``,
    not as the ``UNDECIDABLE`` that belongs to data which is simply absent.
    """
    if not isinstance(text, str):  # pragma: no cover - defended at the caller
        raise TypeError(f"clock reading must be a string, got {type(text).__name__}")
    stripped = text.strip()
    hour, _, minute = stripped.partition(":")
    if not hour.isdigit() or not minute.isdigit() or len(minute) != 2:
        raise ValueError(f"not a clock reading: {text!r}; expected HH:MM")
    hours, minutes = int(hour), int(minute)
    if hours > 24 or minutes > 59:
        raise ValueError(f"clock reading out of range: {text!r}")
    total = hours * 60 + minutes
    if total > MINUTES_PER_DAY:
        raise ValueError(
            f"clock reading past the end of the day: {text!r} "
            f"(only 24:00 exactly is accepted as 1440)"
        )
    return total


def _minutes(t: time) -> int:
    """Minutes since midnight, discarding sub-minute precision."""
    return t.hour * 60 + t.minute


def _published_window(open_m: int, close_m: int) -> tuple[int, int] | None:
    """Project a published window onto minutes since midnight.

    Returns ``None`` for the degenerate ``00:00``-``00:00`` pair, which the
    module docstring argues is unreadable. Otherwise a closing time at or
    before the opening time gains a day, which is the benchmark's reading of
    a venue open past midnight.
    """
    if open_m == 0 and close_m == 0:
        return None
    if close_m <= open_m:
        close_m += MINUTES_PER_DAY
    return open_m, close_m


def _visit_window(start: time, end: time) -> tuple[int, int] | None:
    """Project an activity's own window onto minutes since midnight.

    Returns ``None`` when the claim cannot be placed on a clock at all: a
    zero-length visit, or an inverted one whose cross-midnight reading would
    exceed :data:`MAX_CROSS_MIDNIGHT_MINUTES`. The ceiling and its reasoning
    are imported from :mod:`~tripverify.constraints.temporal` rather than
    restated, so the two modules cannot drift apart.
    """
    start_m, end_m = _minutes(start), _minutes(end)
    if end_m > start_m:
        return start_m, end_m
    if end_m == start_m:
        return None
    duration = MINUTES_PER_DAY - start_m + end_m
    if duration > MAX_CROSS_MIDNIGHT_MINUTES:
        return None
    return start_m, start_m + duration


# ---------------------------------------------------------------------------
# per-visit result
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _VisitResult:
    """Judgement for one activity, before aggregation."""

    index: int
    label: str
    state: VerdictState
    reason: str
    plan_claim: str | None = None
    provider_claim: str | None = None


def _join(entries: Sequence[tuple[str, str]]) -> str | None:
    """Render per-visit values: bare when one visit, ``label=value`` when several."""
    if not entries:
        return None
    if len(entries) == 1:
        return entries[0][1]
    return "; ".join(f"{label}={value}" for label, value in entries)


def _published_text(raw: Any, entity: str, field: str) -> str:
    """Accept the provider's payload as text, or declare the source broken."""
    if isinstance(raw, str):
        return raw
    raise TypeError(
        f"poi provider returned {type(raw).__name__} for {entity!r}.{field}; "
        f"expected a clock reading such as '08:30'"
    )


# ---------------------------------------------------------------------------
# the constraint
# ---------------------------------------------------------------------------


class OpeningHours(Constraint):
    """Every visit must fall inside the POI's published opening window."""

    constraint_id = "opening_hours"
    scope = "activity"

    def check(self, plan: Plan, providers: Mapping[str, Provider]) -> Verdict:
        activities = plan.activities
        if not activities:
            return self._verdict(
                VerdictState.NOT_APPLICABLE,
                elements=[],
                rationale=(
                    "The itinerary holds no activities, so there is no visit "
                    "to place inside any opening window and opening hours do "
                    "not apply. This is NOT_APPLICABLE rather than SATISFIED: "
                    "an empty plan must not earn credit for never having gone "
                    "anywhere."
                ),
            )

        provider = providers.get(POI_PROVIDER)
        if provider is None:
            return self._verdict(
                VerdictState.UNDECIDABLE,
                elements=list(range(len(activities))),
                element_states=dict.fromkeys(
                    range(len(activities)), VerdictState.UNDECIDABLE
                ),
                rationale=(
                    f"No provider named {POI_PROVIDER!r} is configured, so no "
                    f"published opening hours are available for any of the "
                    f"{len(activities)} activities and compliance can neither "
                    f"be confirmed nor refuted. The checker invents no hours "
                    f"of its own. An absent data source is missing "
                    f"information, not a malfunction, so this is UNDECIDABLE "
                    f"and not ERROR."
                ),
            )

        visits = [
            self._check_visit(index, activity, provider)
            for index, activity in enumerate(activities)
        ]
        return self._aggregate(visits, provider)

    # -- per-visit ----------------------------------------------------------

    def _check_visit(
        self, index: int, activity: Activity, provider: Provider
    ) -> _VisitResult:
        label = f"activities[{index}]:{activity.poi_name}"
        published = self._published(activity.poi_name, provider)
        if published is None:
            return _VisitResult(
                index=index,
                label=label,
                state=VerdictState.UNDECIDABLE,
                reason=(
                    f"{label}: the poi provider returned NoData for the "
                    f"published hours, so the opening window of this POI is "
                    f"unknown"
                ),
                plan_claim=_describe_claim(activity),
            )

        open_text, close_text, open_m, close_m = published
        provider_claim = f"{open_text}-{close_text}"

        window = _published_window(open_m, close_m)
        if window is None:
            return _VisitResult(
                index=index,
                label=label,
                state=VerdictState.UNDECIDABLE,
                reason=(
                    f"{label}: the published window is 00:00-00:00, which "
                    f"means either 'open around the clock' or 'hours were "
                    f"never recorded' and the data does not say which; "
                    f"neither reading is justified, so nothing follows about "
                    f"this visit. Not VIOLATED: nothing about the plan has "
                    f"been shown to be wrong"
                ),
                plan_claim=_describe_claim(activity),
                provider_claim=provider_claim,
            )
        opens, closes = window

        start, end = activity.start, activity.end
        if start is None or end is None:
            if start is None and end is None:
                missing = "neither a start nor an end time"
            elif start is None:
                missing = "no start time"
            else:
                missing = "no end time"
            return _VisitResult(
                index=index,
                label=label,
                state=VerdictState.UNDECIDABLE,
                reason=(
                    f"{label}: the itinerary gives {missing} for this visit, "
                    f"so it cannot be compared with the published "
                    f"{provider_claim} window; the plan never said when, "
                    f"which is missing information and not a violation"
                ),
                plan_claim=_describe_claim(activity),
                provider_claim=provider_claim,
            )

        visit = _visit_window(start, end)
        if visit is None:
            return _VisitResult(
                index=index,
                label=label,
                state=VerdictState.UNDECIDABLE,
                reason=(
                    f"{label}: the visit's own window {start:%H:%M}-"
                    f"{end:%H:%M} cannot be placed on a clock (a zero-length "
                    f"window, or an inverted one longer than the "
                    f"{MAX_CROSS_MIDNIGHT_MINUTES // 60}h cross-midnight "
                    f"ceiling), so it cannot be compared with the published "
                    f"{provider_claim} window; temporal_consistency reports "
                    f"that malformed claim as VIOLATED and this checker does "
                    f"not count it twice"
                ),
                plan_claim=_describe_claim(activity),
                provider_claim=provider_claim,
            )
        arrive, leave = visit

        inside, shifted = _inside(arrive, leave, opens, closes)
        detail = (
            f"minutes [{arrive + MINUTES_PER_DAY}, {leave + MINUTES_PER_DAY}] "
            f"read as the previous evening's session"
            if shifted
            else f"minutes [{arrive}, {leave}]"
        )
        return _VisitResult(
            index=index,
            label=label,
            state=VerdictState.SATISFIED if inside else VerdictState.VIOLATED,
            reason=(
                f"{label}: the visit {start:%H:%M}-{end:%H:%M} ({detail}) "
                + (
                    f"lies inside the published {provider_claim} window "
                    f"= minutes [{opens}, {closes}] (touching an endpoint "
                    f"counts as inside)"
                    if inside
                    else f"falls outside the published {provider_claim} "
                    f"window = minutes [{opens}, {closes}]"
                )
            ),
            plan_claim=_describe_claim(activity),
            provider_claim=provider_claim,
        )

    def _published(
        self, poi_name: str, provider: Provider
    ) -> tuple[str, str, int, int] | None:
        """Both ends of the published window, or ``None`` when unavailable.

        Raises when the provider breaches its contract or hands back hours
        that are present but unreadable: both are broken sources, reported as
        ``ERROR`` rather than as missing data.
        """
        texts: list[str] = []
        for field in (OPEN_FIELD, CLOSE_FIELD):
            answer = provider.lookup(poi_name, field)
            if answer is NoData:
                return None
            if not isinstance(answer, ProviderValue):
                raise TypeError(
                    f"poi provider returned {type(answer).__name__} for "
                    f"{poi_name!r}.{field}; expected ProviderValue or NoData"
                )
            texts.append(_published_text(answer.value, poi_name, field))
        open_text, close_text = texts
        return open_text, close_text, parse_clock(open_text), parse_clock(close_text)

    # -- aggregation --------------------------------------------------------

    def _aggregate(
        self, visits: Sequence[_VisitResult], provider: Provider
    ) -> Verdict:
        violated = [v for v in visits if v.state is VerdictState.VIOLATED]
        undecidable = [v for v in visits if v.state is VerdictState.UNDECIDABLE]

        if violated:
            state = VerdictState.VIOLATED
            reported = violated
            headline = (
                f"{len(violated)} of {len(visits)} visit(s) fall outside the "
                f"POI's published opening hours; a demonstrated violation "
                f"stands whatever remains unknown about the others"
            )
        elif undecidable:
            state = VerdictState.UNDECIDABLE
            reported = undecidable
            headline = (
                f"{len(visits) - len(undecidable)} of {len(visits)} visit(s) "
                f"are inside their POI's published hours, but the remaining "
                f"{len(undecidable)} lack the facts needed to judge them, so "
                f"the itinerary as a whole is undecided; the answerable half "
                f"is not a pass"
            )
        else:
            state = VerdictState.SATISFIED
            reported = list(visits)
            headline = (
                f"All {len(visits)} visit(s) fall inside the opening hours "
                f"published for their POI, and every window came from the "
                f"poi provider rather than being assumed"
            )

        source_values: dict[str, str] = {}
        for key, entries in (
            (PLAN_KEY, [(v.label, v.plan_claim) for v in reported]),
            (PROVIDER_KEY, [(v.label, v.provider_claim) for v in reported]),
        ):
            joined = _join([(lbl, val) for lbl, val in entries if val is not None])
            if joined is not None:
                source_values[key] = joined

        return self._verdict(
            state,
            elements=[v.index for v in reported],
            element_states={v.index: v.state for v in visits},
            rationale=". ".join([headline, *(v.reason for v in reported)]) + ".",
            source_values=source_values,
            provider_version=_provider_version(provider),
        )

    # -- construction -------------------------------------------------------

    def _verdict(
        self,
        state: VerdictState,
        *,
        elements: list[int],
        rationale: str,
        source_values: dict[str, str] | None = None,
        provider_version: str | None = None,
        element_states: dict[int, VerdictState] | None = None,
    ) -> Verdict:
        return Verdict(
            constraint_id=self.constraint_id,
            state=state,
            evidence=Evidence(
                elements=elements,
                source_values=source_values or {},
                rationale=rationale,
                provider_version=provider_version,
                element_states=element_states,
            ),
        )


def _inside(
    arrive: int, leave: int, opens: int, closes: int
) -> tuple[bool, bool]:
    """Containment on one axis, retried for a visit after midnight.

    Returns ``(inside, shifted)``. The retry applies only when the published
    window itself crosses midnight and the visit appears to start before
    opening: a ``00:30`` arrival at a market open ``17:00-02:00`` belongs to
    the previous evening. It is a second reading of the same claim, not a
    waiver -- a ``01:00-03:00`` visit still overruns that market.
    """
    if opens <= arrive and leave <= closes:
        return True, False
    if closes > MINUTES_PER_DAY and arrive < opens:
        day = MINUTES_PER_DAY
        if opens <= arrive + day and leave + day <= closes:
            return True, True
    return False, False


def _describe_claim(activity: Activity) -> str:
    """The plan's own account of a visit, recorded unreconciled beside the provider's."""
    start = "<missing>" if activity.start is None else f"{activity.start:%H:%M}"
    end = "<missing>" if activity.end is None else f"{activity.end:%H:%M}"
    return f"day {activity.day} {start}-{end}"


def _provider_version(provider: Provider) -> str | None:
    """Read ``provider.version`` defensively; provenance must not crash a run."""
    try:
        version = provider.version
    except Exception:  # noqa: BLE001 - a version property is third-party code
        return None
    return version if isinstance(version, str) else None
