"""Tests for the opening-hours constraint.

Four properties dominate this suite:

* **Both windows live on one axis.** A night market published ``17:00-02:00``
  and a visit written ``22:00-01:00`` must agree; so must a visit written
  ``00:30-01:30``, which belongs to the previous evening's session even though
  its clock reading is sixteen hours before opening. Both directions are
  pinned, because only one of them is caught by the obvious implementation.
* **``00:00``-``00:00`` is undecidable.** Two such rows exist in the real
  sandbox data, where "open around the clock" and "hours were never recorded"
  are the same six characters. Neither reading is justified, so the verdict is
  ``UNDECIDABLE`` — not ``VIOLATED`` (nothing has been shown to be wrong) and
  not ``SATISFIED`` (that would be a guess).
* **``24:00`` is not degenerate.** It appears in the real data and is not a
  valid :class:`datetime.time`, so the arithmetic is in minutes since
  midnight, where it is simply 1440.
* **Malformed is not missing.** ``"9am"`` from the provider is present and
  unparseable: ``ERROR``. ``NoData`` is absent: ``UNDECIDABLE``.

The provider used here is a local stub on purpose. ``TableProvider`` is the
production source of these facts, but this module must not depend on it: the
constraint depends on the ``Provider`` protocol, and nothing else.
"""

from __future__ import annotations

from datetime import time
from typing import Any, Final, Mapping

from hypothesis import given, settings
from hypothesis import strategies as st

from tripverify.constraints.base import run_constraint
from tripverify.constraints.hours import (
    CLOSE_FIELD,
    OPEN_FIELD,
    POI_PROVIDER,
    OpeningHours,
    parse_clock,
)
from tripverify.models import Activity, Plan
from tripverify.providers import NoData, NoDataType, Provider, ProviderValue
from tripverify.verdict import VerdictState

import pytest

POI_VERSION: Final[str] = "sandbox@885c7dad14"


# --------------------------------------------------------------------------
# provider stubs (local to this test module on purpose)
# --------------------------------------------------------------------------


class PoiStub(Provider):
    """Answers published hours from a table; anything unlisted is ``NoData``."""

    def __init__(
        self,
        table: Mapping[str, Mapping[str, Any]],
        version: str = POI_VERSION,
    ) -> None:
        self._table = {name: dict(row) for name, row in table.items()}
        self._version = version
        self.calls: list[tuple[str, str]] = []

    @property
    def version(self) -> str:
        return self._version

    def lookup(self, entity: str, field: str) -> ProviderValue | NoDataType:
        self.calls.append((entity, field))
        row = self._table.get(entity)
        if row is None or field not in row:
            return NoData
        return ProviderValue(
            value=row[field], source="sandbox", version=self._version
        )


class NullPoi(Provider):
    """Never has data."""

    version = "null@v1"

    def lookup(self, entity: str, field: str) -> NoDataType:
        return NoData


class RudePoi(Provider):
    """Breaks the provider contract: returns neither ProviderValue nor NoData."""

    version = "rude@v0"

    def lookup(self, entity: str, field: str) -> Any:
        return "08:30"


class AngryPoi(Provider):
    """A broken data source: raises instead of answering."""

    version = "angry@v0"

    def lookup(self, entity: str, field: str) -> ProviderValue | NoDataType:
        raise RuntimeError("poi table unreadable")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def hours(**rows: tuple[str | None, str | None]) -> PoiStub:
    """``hours(A=("08:30", "17:00"))`` -> a stub publishing that window.

    ``None`` on either side means the column is absent for that POI.
    """
    table: dict[str, dict[str, Any]] = {}
    for name, (opens, closes) in rows.items():
        row: dict[str, Any] = {}
        if opens is not None:
            row[OPEN_FIELD] = opens
        if closes is not None:
            row[CLOSE_FIELD] = closes
        table[name] = row
    return PoiStub(table)


def act(
    name: str,
    start: str | None = "09:00",
    end: str | None = "11:00",
    day: int = 1,
) -> Activity:
    return Activity(
        poi_name=name,
        day=day,
        start=None if start is None else time.fromisoformat(start),
        end=None if end is None else time.fromisoformat(end),
    )


def plan_of(*activities: Activity, days: int = 1) -> Plan:
    return Plan(activities=list(activities), days=days)


def state(
    plan: Plan, providers: Mapping[str, Provider] | None = None
) -> VerdictState:
    return run_constraint(OpeningHours(), plan, providers).state


def with_poi(provider: Provider) -> dict[str, Provider]:
    return {POI_PROVIDER: provider}


# --------------------------------------------------------------------------
# parse_clock
# --------------------------------------------------------------------------


def test_parse_clock_reads_minutes_since_midnight() -> None:
    assert parse_clock("00:00") == 0
    assert parse_clock("08:30") == 510
    assert parse_clock("23:59") == 1439


def test_parse_clock_accepts_2400_which_datetime_time_cannot() -> None:
    # Review Focus #1: "24:00" is a real value in the source data.
    assert parse_clock("24:00") == 1440
    with pytest.raises(ValueError):
        time.fromisoformat("24:00")


def test_parse_clock_refuses_anything_that_is_not_a_clock_reading() -> None:
    for bad in ["9am", "", "24:01", "25:00", "08:60", "8-30", "08:30:00", "-1:00"]:
        with pytest.raises(ValueError):
            parse_clock(bad)


# --------------------------------------------------------------------------
# the plain cases
# --------------------------------------------------------------------------


def test_a_visit_inside_the_window_is_satisfied() -> None:
    plan = plan_of(act("A", "09:00", "11:00"))
    assert state(plan, with_poi(hours(A=("08:30", "17:00")))) is (
        VerdictState.SATISFIED
    )


def test_a_visit_starting_before_opening_is_violated() -> None:
    plan = plan_of(act("A", "08:00", "09:00"))
    assert state(plan, with_poi(hours(A=("08:30", "17:00")))) is (
        VerdictState.VIOLATED
    )


def test_a_visit_ending_after_closing_is_violated() -> None:
    plan = plan_of(act("A", "16:00", "18:00"))
    assert state(plan, with_poi(hours(A=("08:30", "17:00")))) is (
        VerdictState.VIOLATED
    )


def test_a_visit_touching_both_edges_is_satisfied() -> None:
    # Arriving exactly at opening and leaving exactly at closing is allowed:
    # the window is closed on both ends, as published hours are read.
    plan = plan_of(act("A", "08:30", "17:00"))
    assert state(plan, with_poi(hours(A=("08:30", "17:00")))) is (
        VerdictState.SATISFIED
    )


def test_endtime_2400_is_accepted_as_the_end_of_the_day() -> None:
    # Review Focus #1. A visit 22:00-23:30 against 00:00-24:00 is SATISFIED,
    # and 00:00-24:00 is emphatically not the degenerate window below.
    plan = plan_of(act("A", "22:00", "23:30"))
    assert state(plan, with_poi(hours(A=("00:00", "24:00")))) is (
        VerdictState.SATISFIED
    )


# --------------------------------------------------------------------------
# the degenerate window
# --------------------------------------------------------------------------


def test_a_degenerate_0000_to_0000_window_is_undecidable() -> None:
    # Review Focus #2. Two such rows exist in the real sandbox. "Open around
    # the clock" and "hours were never recorded" are the same six characters,
    # so neither reading is justified and the honest answer is UNDECIDABLE.
    # It is emphatically not VIOLATED: nothing has been shown to be wrong.
    plan = plan_of(act("A", "09:00", "11:00"))
    verdict = run_constraint(
        OpeningHours(), plan, with_poi(hours(A=("00:00", "00:00")))
    )
    assert verdict.state is VerdictState.UNDECIDABLE
    assert "00:00" in verdict.evidence.rationale


def test_a_degenerate_window_does_not_swallow_a_visit_outside_any_reading() -> None:
    # Even a visit that no reading of 00:00-00:00 could place inside stays
    # UNDECIDABLE: the window says nothing, so nothing follows from it.
    plan = plan_of(act("A", "03:00", "04:00"))
    assert state(plan, with_poi(hours(A=("00:00", "00:00")))) is (
        VerdictState.UNDECIDABLE
    )


# --------------------------------------------------------------------------
# cross-midnight, both sides
# --------------------------------------------------------------------------


def test_a_window_whose_end_precedes_its_start_is_read_as_crossing_midnight() -> None:
    plan = plan_of(act("Market", "20:00", "23:00"))
    assert state(plan, with_poi(hours(Market=("17:00", "02:00")))) is (
        VerdictState.SATISFIED
    )


def test_both_windows_crossing_midnight_are_compared_on_one_axis() -> None:
    # Review Focus #3. Visit 22:00-01:00 against a 17:00-02:00 window is
    # SATISFIED. Projected naively, the visit's end (01:00) reads as before
    # the window's start and the verdict flips.
    plan = plan_of(act("Market", "22:00", "01:00"))
    assert state(plan, with_poi(hours(Market=("17:00", "02:00")))) is (
        VerdictState.SATISFIED
    )


def test_a_visit_wholly_after_midnight_belongs_to_the_previous_session() -> None:
    # The other direction of the same trap: 00:30-01:30 reads as starting
    # sixteen and a half hours before opening unless the comparison is
    # retried with the visit shifted forward by one day.
    plan = plan_of(act("Market", "00:30", "01:30"))
    assert state(plan, with_poi(hours(Market=("17:00", "02:00")))) is (
        VerdictState.SATISFIED
    )


def test_a_visit_after_midnight_overrunning_the_cross_midnight_close_is_violated() -> (
    None
):
    # The shift must not be a blanket amnesty: 01:00-03:00 against
    # 17:00-02:00 still ends an hour after the market closes.
    plan = plan_of(act("Market", "01:00", "03:00"))
    assert state(plan, with_poi(hours(Market=("17:00", "02:00")))) is (
        VerdictState.VIOLATED
    )


def test_a_cross_midnight_visit_to_a_daytime_window_is_violated() -> None:
    # No shift applies when the window does not cross midnight.
    plan = plan_of(act("A", "23:00", "01:00"))
    assert state(plan, with_poi(hours(A=("08:30", "17:00")))) is (
        VerdictState.VIOLATED
    )


# --------------------------------------------------------------------------
# missing facts on either side
# --------------------------------------------------------------------------


def test_a_missing_start_or_end_on_the_activity_is_undecidable() -> None:
    # The plan never said when. Not the provider's fault and not a violation.
    table = with_poi(hours(A=("08:30", "17:00")))
    assert state(plan_of(act("A", None, "11:00")), table) is (
        VerdictState.UNDECIDABLE
    )
    assert state(plan_of(act("A", "09:00", None)), table) is (
        VerdictState.UNDECIDABLE
    )


def test_a_poi_absent_from_the_provider_is_undecidable() -> None:
    # NoData is the sole route here.
    plan = plan_of(act("不存在的景点ZZZ", "09:00", "11:00"))
    assert state(plan, with_poi(hours(A=("08:30", "17:00")))) is (
        VerdictState.UNDECIDABLE
    )


def test_one_side_of_the_window_missing_is_undecidable() -> None:
    plan = plan_of(act("A", "09:00", "11:00"))
    assert state(plan, with_poi(hours(A=("08:30", None)))) is (
        VerdictState.UNDECIDABLE
    )
    assert state(plan, with_poi(hours(A=(None, "17:00")))) is (
        VerdictState.UNDECIDABLE
    )


def test_no_provider_configured_at_all_is_undecidable() -> None:
    # Mirrors transit_feasibility under the null provider.
    plan = plan_of(act("A", "09:00", "11:00"))
    assert state(plan, {}) is VerdictState.UNDECIDABLE
    assert state(plan, None) is VerdictState.UNDECIDABLE
    assert state(plan, with_poi(NullPoi())) is VerdictState.UNDECIDABLE


# --------------------------------------------------------------------------
# malformed, not missing
# --------------------------------------------------------------------------


def test_unparseable_hours_from_the_provider_are_an_error_not_undecidable() -> None:
    # "9am" is present and malformed. UNDECIDABLE would let the scoped
    # convention drop it from the denominator, hiding a broken data source.
    plan = plan_of(act("A", "09:00", "11:00"))
    assert state(plan, with_poi(hours(A=("9am", "17:00")))) is VerdictState.ERROR


def test_a_provider_breaking_the_return_contract_is_an_error() -> None:
    plan = plan_of(act("A", "09:00", "11:00"))
    assert state(plan, with_poi(RudePoi())) is VerdictState.ERROR


def test_a_provider_that_raises_is_an_error() -> None:
    plan = plan_of(act("A", "09:00", "11:00"))
    assert state(plan, with_poi(AngryPoi())) is VerdictState.ERROR


# --------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------


def test_one_violation_outranks_several_undecidables() -> None:
    # Partial evidence is decisive in the sound direction only.
    plan = plan_of(
        act("A", "08:00", "09:00"),  # before opening -> VIOLATED
        act("Unknown1", "09:00", "11:00"),  # NoData
        act("Unknown2", "09:00", "11:00"),  # NoData
    )
    assert state(plan, with_poi(hours(A=("08:30", "17:00")))) is (
        VerdictState.VIOLATED
    )


def test_a_single_undecidable_beside_satisfied_visits_undecides_the_whole() -> None:
    plan = plan_of(
        act("A", "09:00", "11:00"),
        act("Unknown", "09:00", "11:00"),
    )
    assert state(plan, with_poi(hours(A=("08:30", "17:00")))) is (
        VerdictState.UNDECIDABLE
    )


def test_an_empty_itinerary_is_not_applicable() -> None:
    # There is no visit to place inside any window.
    assert state(plan_of(), with_poi(hours(A=("08:30", "17:00")))) is (
        VerdictState.NOT_APPLICABLE
    )


def test_an_empty_itinerary_is_not_applicable_even_without_a_provider() -> None:
    # Nothing to judge outranks nothing to judge it with.
    assert state(plan_of(), {}) is VerdictState.NOT_APPLICABLE


# --------------------------------------------------------------------------
# evidence
# --------------------------------------------------------------------------


def test_evidence_names_every_offending_activity_index_and_both_windows() -> None:
    # elements carries the indices; source_values carries the plan's claim and
    # the provider's window side by side, neither reconciled.
    plan = plan_of(
        act("A", "09:00", "11:00"),  # fine
        act("B", "08:00", "09:00"),  # before opening
        act("C", "16:00", "18:00"),  # after closing
    )
    provider = hours(
        A=("08:30", "17:00"), B=("08:30", "17:00"), C=("08:30", "17:00")
    )
    verdict = run_constraint(OpeningHours(), plan, with_poi(provider))

    assert verdict.state is VerdictState.VIOLATED
    assert verdict.evidence.elements == [1, 2]
    assert verdict.evidence.provider_version == POI_VERSION

    claims = verdict.evidence.source_values
    plan_side = claims["plan"]
    provider_side = claims[f"provider:{POI_PROVIDER}"]
    assert "08:00-09:00" in plan_side and "16:00-18:00" in plan_side
    assert "08:30-17:00" in provider_side
    # The two readings are reported separately; nothing is reconciled.
    assert plan_side != provider_side


# --------------------------------------------------------------------------
# the boundary property (D45)
# --------------------------------------------------------------------------

_GRID: Final[int] = 15
_MINUTES_PER_DAY: Final[int] = 24 * 60


@st.composite
def _boundary_case(draw: st.DrawFn) -> tuple[int, int, int, int]:
    """A daytime window plus a visit drawn from its endpoints and ±1 minute.

    Uniform sampling inside the day essentially never lands on an endpoint,
    and an endpoint is exactly where two statements of one rule diverge --
    this project has been burned by that once already. So the window is on a
    15-minute grid and the visit is drawn only from ``{open, close}`` and
    those values ±1 minute.
    """
    open_m = draw(st.integers(min_value=0, max_value=_MINUTES_PER_DAY // _GRID - 1)) * _GRID
    close_m = draw(
        st.integers(
            min_value=open_m // _GRID + 1, max_value=_MINUTES_PER_DAY // _GRID
        )
    ) * _GRID
    candidates = sorted(
        {
            value
            for endpoint in (open_m, close_m)
            for value in (endpoint - 1, endpoint, endpoint + 1)
            if 0 <= value <= _MINUTES_PER_DAY - 1
        }
    )
    # The largest candidate cannot start a window with a later end, so it is
    # excluded as a start; an inverted or zero-length visit is a different
    # rule's business (see temporal_consistency) and not what this pins.
    start_m = draw(st.sampled_from(candidates[:-1]))
    end_m = draw(st.sampled_from([c for c in candidates if c > start_m]))
    return open_m, close_m, start_m, end_m


def _clock(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


@settings(max_examples=400, deadline=None)
@given(_boundary_case())
def test_satisfaction_is_exactly_containment_on_the_boundary(
    case: tuple[int, int, int, int],
) -> None:
    open_m, close_m, start_m, end_m = case
    plan = plan_of(act("A", _clock(start_m), _clock(end_m)))
    provider = hours(A=(_clock(open_m), _clock(close_m)))
    verdict = run_constraint(OpeningHours(), plan, with_poi(provider))
    expected = (
        VerdictState.SATISFIED
        if open_m <= start_m and end_m <= close_m
        else VerdictState.VIOLATED
    )
    assert verdict.state is expected, verdict.evidence.rationale
