"""Hypothesis strategies for property-based verification tests.

Two generators live here and they are built on opposite principles.

:func:`feasible_plan` is **constructive** (spec D26). It never asks the code
under test whether a plan is legal; it builds the plan so that legality is a
theorem of the construction:

* time windows are produced by drawing *distinct* minute marks inside one day
  and pairing them in sorted order, so within a day the windows are strictly
  increasing and pairwise disjoint, every window has positive length, and no
  window wraps past midnight;
* activities are emitted in (day, start) order, so the idle gap before every
  successor is non-negative;
* every activity carries a cost in the same currency, and the budget is drawn
  as ``sum(costs) + slack`` with ``slack >= 0``, so the total is under the
  limit by construction rather than by inspection;
* POI names are drawn unique, and ``transport_minutes`` is left unset so that
  no plan-versus-provider contradiction can be manufactured.

Generating at random and then filtering with ``verify_all`` would be circular:
the legality predicate is precisely the thing under test, so a bug in it would
silently redefine the sample space and the property could never fail.

:func:`any_plan` is the opposite: unconstrained, adversarial input used for the
properties that must hold for *every* plan (determinism, total absence of
escaping exceptions, non-folding of ``UNDECIDABLE``). It only respects the
model-layer invariants that a ``ValidationError`` would otherwise enforce
(non-blank ``poi_name``, ``day >= 1``, ``days >= 1``,
``transport_minutes >= 0``, finite ``Decimal`` amounts), since rejected input
never reaches a checker at all.
"""

from __future__ import annotations

from datetime import time
from decimal import Decimal
from typing import Any, Final

from hypothesis import strategies as st

from tripverify.models import Activity, Money, Plan
from tripverify.providers import NoData, NoDataType, Provider, ProviderValue

__all__ = [
    "AngryProvider",
    "FixedMinutesProvider",
    "activities_for_day",
    "any_plan",
    "feasible_plan",
    "provider_sets",
]

#: Upper bound on minutes-of-day; windows stay strictly inside one calendar
#: day so that no ``end < start`` cross-midnight reading is ever produced.
_LAST_MINUTE: Final[int] = 24 * 60 - 1

_MAX_DAYS: Final[int] = 3
_MAX_ACTIVITIES_PER_DAY: Final[int] = 3

#: Deterministic, strip-stable POI names. Realistic duplicates are generated
#: by ``any_plan``; ``feasible_plan`` draws them unique.
_POI_NAMES: Final[tuple[str, ...]] = (
    "鼓浪屿",
    "南普陀寺",
    "中山路步行街",
    "曾厝垵",
    "厦门大学",
    "环岛路",
    "胡里山炮台",
    "沙坡尾",
    "八市",
    "白城沙滩",
)

_CURRENCIES: Final[tuple[str, ...]] = ("CNY", "USD")

_TRANSPORT_MODES: Final[tuple[str | None, ...]] = (
    None,
    "walk",
    "metro",
    "taxi",
    "drive",
)


def _as_time(minute_of_day: int) -> time:
    return time(hour=minute_of_day // 60, minute=minute_of_day % 60)


# ---------------------------------------------------------------------------
# constructive: feasible_plan
# ---------------------------------------------------------------------------


@st.composite
def _disjoint_windows(draw: st.DrawFn, count: int) -> list[tuple[time, time]]:
    """``count`` strictly increasing, pairwise disjoint windows in one day.

    Drawing ``2 * count`` *distinct* minute marks and pairing them in sorted
    order is what makes disjointness constructive: mark ``2k+1`` is strictly
    below mark ``2k+2``, so window ``k`` finishes before window ``k+1`` starts,
    and ``start < end`` holds within every window (ruling out both the
    zero-length window and the cross-midnight reading).
    """
    if count == 0:
        return []
    marks = draw(
        st.lists(
            st.integers(min_value=0, max_value=_LAST_MINUTE),
            min_size=2 * count,
            max_size=2 * count,
            unique=True,
        )
    )
    marks.sort()
    return [
        (_as_time(marks[2 * i]), _as_time(marks[2 * i + 1]))
        for i in range(count)
    ]


@st.composite
def activities_for_day(
    draw: st.DrawFn, day: int, names: list[str]
) -> list[Activity]:
    """Activities for a single day, in chronological order, costs all known."""
    windows = draw(_disjoint_windows(len(names)))
    activities: list[Activity] = []
    for name, (start, end) in zip(names, windows, strict=True):
        cents = draw(st.integers(min_value=0, max_value=50_000))
        activities.append(
            Activity(
                poi_name=name,
                day=day,
                start=start,
                end=end,
                cost=Money(amount=Decimal(cents) / Decimal(100)),
                transport_mode=draw(st.sampled_from(_TRANSPORT_MODES)),
                # Left unset on purpose: a self-declared travel time can
                # contradict a routing provider, and that contradiction is a
                # VIOLATED this generator must not be able to manufacture.
                transport_minutes=None,
            )
        )
    return activities


@st.composite
def feasible_plan(draw: st.DrawFn) -> Plan:
    """A plan that satisfies every constraint *by construction*.

    Guarantees, each traceable to a checker rule rather than to a check:

    ``temporal_consistency``
        every window has ``start < end`` and positive length; windows within a
        day are pairwise disjoint; windows never wrap past midnight, so the
        trip-relative projection of day *d* stays inside
        ``[(d-1)*1440, d*1440)`` and cross-day collisions are impossible.
    ``logical_consistency``
        disjoint windows cannot be identical windows.
    ``budget_total``
        every activity carries an amount in the budget's currency, and the
        limit is the exact total plus a non-negative slack.
    ``transit_feasibility``
        activities are emitted in (day, start) order, so every inter-activity
        gap is non-negative; no ``transport_minutes`` is declared, so no
        source conflict exists.
    """
    days = draw(st.integers(min_value=1, max_value=_MAX_DAYS))
    per_day = [
        draw(st.integers(min_value=0, max_value=_MAX_ACTIVITIES_PER_DAY))
        for _ in range(days)
    ]
    total = sum(per_day)

    names = draw(
        st.lists(
            st.sampled_from(_POI_NAMES),
            min_size=total,
            max_size=total,
            unique=True,
        )
    )

    activities: list[Activity] = []
    cursor = 0
    for offset, count in enumerate(per_day):
        day_names = names[cursor : cursor + count]
        cursor += count
        activities.extend(draw(activities_for_day(offset + 1, day_names)))

    spent = sum(
        (a.cost.amount for a in activities if a.cost and a.cost.amount),
        Decimal(0),
    )
    slack_cents = draw(st.integers(min_value=0, max_value=100_000))
    budget = Money(amount=spent + Decimal(slack_cents) / Decimal(100))
    return Plan(activities=activities, days=days, budget=budget)


# ---------------------------------------------------------------------------
# adversarial: any_plan
# ---------------------------------------------------------------------------

#: Finite, model-acceptable amounts. ``NaN``/``Infinity`` are rejected by the
#: model layer, so generating them would only exercise pydantic. Negative and
#: very large values *are* generated: they reach the checkers.
_amounts = st.decimals(
    min_value=Decimal("-10000"),
    max_value=Decimal("1000000"),
    allow_nan=False,
    allow_infinity=False,
    places=2,
)

_money = st.builds(
    Money,
    amount=st.one_of(st.none(), _amounts),
    currency=st.sampled_from(_CURRENCIES),
)

#: Budgets are drawn with a quantified amount most of the time: an envelope
#: with no number makes ``budget_total`` NOT_APPLICABLE, which would starve the
#: interesting states (lower-bound VIOLATED, currency-mismatch ERROR) of
#: examples.
_budget = st.one_of(
    st.none(),
    _money,
    st.builds(
        Money,
        amount=st.decimals(
            min_value=Decimal("0"),
            max_value=Decimal("2000"),
            allow_nan=False,
            allow_infinity=False,
            places=2,
        ),
        currency=st.sampled_from(_CURRENCIES),
    ),
)

_any_activity = st.builds(
    Activity,
    poi_name=st.sampled_from(_POI_NAMES),
    day=st.integers(min_value=1, max_value=4),
    start=st.one_of(st.none(), st.times()),
    end=st.one_of(st.none(), st.times()),
    cost=st.one_of(st.none(), _money),
    transport_mode=st.sampled_from(_TRANSPORT_MODES),
    transport_minutes=st.one_of(
        st.none(), st.integers(min_value=0, max_value=600)
    ),
)


@st.composite
def any_plan(draw: st.DrawFn) -> Plan:
    """An arbitrary plan: overlaps, duplicates, gaps and nonsense allowed.

    The only invariants honoured are the model layer's own, because a plan the
    model rejects never reaches a checker and so cannot witness anything about
    checker behaviour.
    """
    return Plan(
        activities=draw(st.lists(_any_activity, min_size=0, max_size=6)),
        days=draw(st.integers(min_value=1, max_value=4)),
        budget=draw(_budget),
    )


# ---------------------------------------------------------------------------
# providers (deterministic by construction; no network, no clock, no RNG)
# ---------------------------------------------------------------------------


class FixedMinutesProvider(Provider):
    """Answers every routing query with the same number of minutes."""

    def __init__(self, minutes: int = 0, version: str = "fixed@test") -> None:
        self._minutes = minutes
        self._version = version

    @property
    def version(self) -> str:
        return self._version

    def lookup(self, entity: str, field: str) -> ProviderValue | NoDataType:
        return ProviderValue(
            value=self._minutes, source="fixed", version=self._version
        )


class AngryProvider(Provider):
    """Always raises: the framework must convert this into ``ERROR``."""

    @property
    def version(self) -> str:
        return "angry@test"

    def lookup(self, entity: str, field: str) -> ProviderValue | NoDataType:
        raise RuntimeError(f"provider is down (asked for {field} of {entity})")


class _Nullish(Provider):
    """Local stand-in for ``NullProvider`` with an explicit version string."""

    @property
    def version(self) -> str:
        return "null@test"

    def lookup(self, entity: str, field: str) -> ProviderValue | NoDataType:
        return NoData


def provider_sets() -> st.SearchStrategy[dict[str, Provider]]:
    """Provider mappings covering no-data, usable-data and broken-data runs."""
    options: list[dict[str, Any]] = [
        {},
        {"routing": _Nullish()},
        {"routing": FixedMinutesProvider(0)},
        {"routing": FixedMinutesProvider(45)},
        {"routing": AngryProvider()},
    ]
    return st.sampled_from(options)
