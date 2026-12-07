"""Transit feasibility: can the traveller actually get from one stop to the next?

The check is deliberately narrow. For every pair of adjacent activities it
asks a routing provider how many minutes the leg takes and compares that with
the idle time the itinerary leaves between the two stops. Nothing here guesses
distances, speeds, or modes — the only source of travel times is the provider
named ``"routing"``.

Three decisions in this module are semantic rather than mechanical:

**Missing provider, missing data, broken provider — three different states.**
No ``"routing"`` key in the provider mapping means the deployment has no
routing data at all: that is ``UNDECIDABLE``, the same as the provider
answering :data:`~tripverify.providers.NoData`, and emphatically not ``ERROR``
(nothing is broken; a fact is simply unavailable). A provider that *raises*, or
hands back a value that is not a number of minutes, is a broken data source and
propagates as ``ERROR`` through :func:`~tripverify.constraints.base.run_constraint`.

**Partial decidability is not satisfaction.** A plan whose first leg is
comfortably feasible and whose second leg has no routing data is
``UNDECIDABLE`` as a whole. Reporting ``SATISFIED`` on the strength of the
answerable half would be precisely the silent fold of ``UNDECIDABLE`` into a
pass that the five-state semantics exists to prevent. Only ``VIOLATED``
outranks it, because a demonstrated violation cannot be undone by facts still
unknown elsewhere.

**Conflicting sources are reported, never reconciled** (Review Focus #5). When
the plan asserts ``transport_minutes=20`` for a leg and the routing provider
says 50, the checker does not pick the "better" number, nor does it quietly
prefer the provider. Both values are recorded side by side in
``Evidence.source_values`` under the keys ``"plan"`` and ``"provider:routing"``,
and the verdict is ``VIOLATED`` — not because either value necessarily breaks
the schedule (they may both fit), but because the plan misstates its own
itinerary, and a plan that is wrong about its own travel times has not been
shown to be executable. Silently trusting either side would let a generator
launder an infeasible schedule past the checker by simply asserting a
convenient number.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import time
from decimal import Decimal, DecimalException
from typing import Any, Final

from tripverify.constraints.base import Constraint
from tripverify.models import Activity, Plan
from tripverify.providers import NoData, Provider, ProviderValue
from tripverify.verdict import Evidence, Verdict, VerdictState, fold_states

__all__ = ["TransitFeasibility"]

#: Name of the provider consulted for travel times.
ROUTING_PROVIDER: Final[str] = "routing"

#: Field name requested from that provider.
MINUTES_FIELD: Final[str] = "minutes"

#: Evidence keys. Fixed strings: downstream analysis joins on them.
PLAN_KEY: Final[str] = "plan"
PROVIDER_KEY: Final[str] = f"provider:{ROUTING_PROVIDER}"
GAP_KEY: Final[str] = "gap_minutes"

_MINUTES_PER_DAY: Final[int] = 24 * 60


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _minutes_of_day(t: time) -> int:
    return t.hour * 60 + t.minute


def _format(value: Decimal) -> str:
    """Render minutes compactly: ``Decimal("50")`` -> ``"50"``."""
    if value == value.to_integral_value():
        return str(int(value))
    return str(value.normalize())


def _as_minutes(raw: Any, entity: str) -> Decimal:
    """Coerce a provider payload into a non-negative number of minutes.

    Anything else is a corrupt data source, not missing data: it raises, and
    the framework classifies the run as ``ERROR``. Returning ``UNDECIDABLE``
    here would hide a broken provider behind a respectable state.
    """
    if isinstance(raw, bool):
        raise TypeError(
            f"routing provider returned a bool for {entity!r}; "
            f"expected a number of minutes"
        )
    if isinstance(raw, Decimal):
        minutes = raw
    elif isinstance(raw, (int, float, str)):
        try:
            minutes = Decimal(str(raw))
        except (DecimalException, ValueError) as exc:
            raise TypeError(
                f"routing provider returned {raw!r} for {entity!r}; "
                f"expected a number of minutes"
            ) from exc
    else:
        raise TypeError(
            f"routing provider returned {type(raw).__name__} for {entity!r}; "
            f"expected a number of minutes"
        )
    if not minutes.is_finite():
        raise ValueError(
            f"routing provider returned a non-finite duration for {entity!r}"
        )
    if minutes < 0:
        raise ValueError(
            f"routing provider returned a negative duration "
            f"({_format(minutes)} min) for {entity!r}"
        )
    return minutes


def _departure_offset(a: Activity) -> int | None:
    """Absolute minute offset at which the traveller leaves activity ``a``.

    ``None`` when the itinerary does not say. An interval whose ``end`` falls
    before its ``start`` is read as crossing midnight (Review Focus #2), so the
    departure lands on the following day rather than 23 hours in the past.
    """
    if a.end is None:
        return None
    base = (a.day - 1) * _MINUTES_PER_DAY
    end = _minutes_of_day(a.end)
    if a.start is not None and end < _minutes_of_day(a.start):
        end += _MINUTES_PER_DAY
    return base + end


def _arrival_offset(b: Activity) -> int | None:
    """Absolute minute offset at which the traveller must reach activity ``b``."""
    if b.start is None:
        return None
    return (b.day - 1) * _MINUTES_PER_DAY + _minutes_of_day(b.start)


@dataclass(frozen=True, slots=True)
class _LegResult:
    """Judgement for one adjacent pair, before aggregation."""

    first: int
    second: int
    label: str
    state: VerdictState
    reason: str
    plan_claim: str | None = None
    provider_claim: str | None = None
    gap: str | None = None


def _join(entries: Sequence[tuple[str, str]]) -> str | None:
    """Render per-leg values: bare when one leg, ``label=value`` when several."""
    present = [(label, value) for label, value in entries if value is not None]
    if not present:
        return None
    if len(present) == 1:
        return present[0][1]
    return "; ".join(f"{label}={value}" for label, value in present)


# ---------------------------------------------------------------------------
# the constraint
# ---------------------------------------------------------------------------


class TransitFeasibility(Constraint):
    """Every adjacent pair of stops must be reachable within the idle time."""

    constraint_id = "transit_feasibility"
    scope = "activity"

    def check(
        self, plan: Plan, providers: Mapping[str, Provider]
    ) -> Verdict:
        activities = plan.activities
        if len(activities) < 2:
            return self._verdict(
                VerdictState.NOT_APPLICABLE,
                elements=list(range(len(activities))),
                rationale=(
                    f"The itinerary holds {len(activities)} activity(ies), so "
                    f"there is no pair of consecutive stops and therefore no "
                    f"transit leg to assess; transit feasibility does not "
                    f"apply. This is NOT_APPLICABLE rather than SATISFIED: "
                    f"a plan with nothing to travel between has demonstrated "
                    f"nothing about its own executability."
                ),
            )

        provider = providers.get(ROUTING_PROVIDER)
        if provider is None:
            return self._verdict(
                VerdictState.UNDECIDABLE,
                elements=list(range(len(activities))),
                element_states=dict.fromkeys(
                    range(len(activities)), VerdictState.UNDECIDABLE
                ),
                rationale=(
                    f"No provider named {ROUTING_PROVIDER!r} is configured, so "
                    f"no travel time is available for any leg and feasibility "
                    f"can neither be confirmed nor refuted. The checker "
                    f"estimates nothing of its own: distances, speeds and "
                    f"modes are never guessed. An absent data source is "
                    f"missing information, not a malfunction, so this is "
                    f"UNDECIDABLE and not ERROR."
                ),
            )

        legs = [
            self._check_leg(i, activities[i], activities[i + 1], provider)
            for i in range(len(activities) - 1)
        ]
        return self._aggregate(legs, provider)

    # -- per-leg ------------------------------------------------------------

    def _check_leg(
        self, index: int, a: Activity, b: Activity, provider: Provider
    ) -> _LegResult:
        label = f"{a.poi_name}->{b.poi_name}"
        answer = provider.lookup(label, MINUTES_FIELD)
        if answer is NoData:
            return _LegResult(
                first=index,
                second=index + 1,
                label=label,
                state=VerdictState.UNDECIDABLE,
                reason=(
                    f"{label}: the routing provider returned NoData, so the "
                    f"travel time for this leg is unknown"
                ),
            )
        if not isinstance(answer, ProviderValue):
            # Contract breach by the provider: a broken run, not missing data.
            raise TypeError(
                f"routing provider returned {type(answer).__name__} for "
                f"{label!r}; expected ProviderValue or NoData"
            )

        required = _as_minutes(answer.value, label)
        required_text = _format(required)

        # Review Focus #5 -- conflicting sources decide before anything else,
        # and before the gap is even consulted: a plan that misstates its own
        # travel time has not demonstrated feasibility, whichever value is
        # "nicer". Neither side is adopted.
        claimed = b.transport_minutes
        if claimed is not None and Decimal(claimed) != required:
            return _LegResult(
                first=index,
                second=index + 1,
                label=label,
                state=VerdictState.VIOLATED,
                reason=(
                    f"{label}: the plan asserts {claimed} min while the "
                    f"routing provider gives {required_text} min; the two "
                    f"sources conflict and both are recorded side by side, "
                    f"neither adopted"
                ),
                plan_claim=str(claimed),
                provider_claim=required_text,
            )

        departure = _departure_offset(a)
        arrival = _arrival_offset(b)
        if departure is None or arrival is None:
            missing = (
                "the preceding activity has no end time"
                if departure is None
                else "the following activity has no start time"
            )
            return _LegResult(
                first=index,
                second=index + 1,
                label=label,
                state=VerdictState.UNDECIDABLE,
                reason=(
                    f"{label}: {missing}, so the idle time between the two "
                    f"stops cannot be computed and the required "
                    f"{required_text} min can be compared against nothing"
                ),
                plan_claim=None if claimed is None else str(claimed),
                provider_claim=required_text,
            )

        gap = arrival - departure
        feasible = Decimal(gap) >= required
        return _LegResult(
            first=index,
            second=index + 1,
            label=label,
            state=VerdictState.SATISFIED if feasible else VerdictState.VIOLATED,
            reason=(
                f"{label}: the itinerary leaves {gap} min between the two "
                f"stops, which "
                + (
                    f"covers the {required_text} min the leg requires "
                    f"(an exactly equal gap counts as feasible)"
                    if feasible
                    else f"falls short of the {required_text} min the leg "
                    f"requires"
                )
            ),
            plan_claim=None if claimed is None else str(claimed),
            provider_claim=required_text,
            gap=str(gap),
        )

    # -- aggregation --------------------------------------------------------

    def _aggregate(
        self, legs: Sequence[_LegResult], provider: Provider
    ) -> Verdict:
        violated = [leg for leg in legs if leg.state is VerdictState.VIOLATED]
        undecidable = [
            leg for leg in legs if leg.state is VerdictState.UNDECIDABLE
        ]

        if violated:
            state = VerdictState.VIOLATED
            reported = violated
            headline = (
                f"{len(violated)} of {len(legs)} transit leg(s) are not "
                f"executable as scheduled; a demonstrated violation stands "
                f"whatever remains unknown elsewhere"
            )
        elif undecidable:
            # Not SATISFIED: some legs were answerable, but an unanswered leg
            # leaves the plan unproven. Partial evidence is not a pass.
            state = VerdictState.UNDECIDABLE
            reported = undecidable
            headline = (
                f"{len(legs) - len(undecidable)} of {len(legs)} transit "
                f"leg(s) are feasible, but the remaining {len(undecidable)} "
                f"lack the travel-time facts needed to judge them, so the "
                f"itinerary as a whole is undecided; the answerable half is "
                f"not a pass"
            )
        else:
            state = VerdictState.SATISFIED
            reported = list(legs)
            headline = (
                f"All {len(legs)} transit leg(s) leave enough time between "
                f"consecutive stops, and every leg's travel time came from "
                f"the routing provider rather than being estimated"
            )

        source_values: dict[str, str] = {}
        for key, entries in (
            (PLAN_KEY, [(leg.label, leg.plan_claim) for leg in reported]),
            (PROVIDER_KEY, [(leg.label, leg.provider_claim) for leg in reported]),
            (GAP_KEY, [(leg.label, leg.gap) for leg in reported]),
        ):
            joined = _join([(lbl, val) for lbl, val in entries if val is not None])
            if joined is not None:
                source_values[key] = joined

        elements = sorted({idx for leg in reported for idx in (leg.first, leg.second)})
        rationale = ". ".join([headline, *(leg.reason for leg in reported)]) + "."
        return self._verdict(
            state,
            elements=elements,
            element_states=_activity_states(legs),
            rationale=rationale,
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


def _activity_states(legs: Sequence[_LegResult]) -> dict[int, VerdictState]:
    """Each activity's own state: the fold of the legs it is an endpoint of.

    A leg joins two activities and is judged once; at activity granularity
    both endpoints carry its outcome. An activity is VIOLATED if either of
    its legs is, UNDECIDABLE if neither is violated but one is unknown, and
    SATISFIED otherwise. Counting activities rather than legs keeps this
    checker's unit the same as every other activity-scope checker's, so the
    element counts of different constraints can be added.
    """
    incident: dict[int, list[VerdictState]] = {}
    for leg in legs:
        for idx in (leg.first, leg.second):
            incident.setdefault(idx, []).append(leg.state)
    return {idx: fold_states(states) for idx, states in sorted(incident.items())}


def _provider_version(provider: Provider) -> str | None:
    """Read ``provider.version`` defensively; provenance must not crash a run."""
    try:
        version = provider.version
    except Exception:  # noqa: BLE001 - a version property is third-party code
        return None
    return version if isinstance(version, str) else None
