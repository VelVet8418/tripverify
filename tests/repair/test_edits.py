"""Edit vocabulary and RepairResult: the dishonest states are unconstructible."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from tripverify.models import Activity, Plan
from tripverify.repair.edits import Edit, EditKind, Exclusion, RepairResult
from tripverify.repair.weights import EditWeights


def _plan() -> Plan:
    return Plan(days=1, activities=[Activity(poi_name="Gulangyu Islet", day=1)])


def _shift(cost: int = 30, index: int = 0) -> Edit:
    return Edit(
        kind=EditKind.SHIFT_TIME,
        activity_index=index,
        poi_name="Gulangyu Islet",
        before="10:30",
        after="11:00",
        cost=cost,
    )


def _result(**overrides: Any) -> RepairResult:
    """A valid feasible result, with any field overridden."""
    fields: dict[str, Any] = {
        "feasible": True,
        "proven_minimal": True,
        "edits": [],
        "total_cost": 0,
        "repaired_plan": _plan(),
        "weights": EditWeights(),
        "solve_seconds": 0.01,
        "status": "OPTIMAL",
        "solver_version": "9.15.6755",
    }
    fields.update(overrides)
    return RepairResult(**fields)


def _infeasible(**overrides: Any) -> RepairResult:
    fields: dict[str, Any] = {
        "feasible": False,
        "proven_minimal": False,
        "repaired_plan": None,
        "status": "INFEASIBLE",
        "conflict_core": ["Activity 0 must fit inside its day"],
        "conflict_proven_minimal": True,
    }
    fields.update(overrides)
    return _result(**fields)


# -- vocabulary ---------------------------------------------------------------


def test_edit_kinds_are_exactly_the_three_repairs() -> None:
    assert {k.value for k in EditKind} == {"SHIFT_TIME", "CHANGE_DAY", "DROP_ACTIVITY"}


def test_edit_carries_the_poi_name_so_it_reads_without_the_plan() -> None:
    e = _shift()
    assert e.poi_name == "Gulangyu Islet"
    assert e.kind is EditKind.SHIFT_TIME


def test_edit_is_frozen() -> None:
    with pytest.raises(ValidationError):
        _shift().cost = 0  # type: ignore[misc]


def test_edit_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        Edit(
            kind=EditKind.DROP_ACTIVITY,
            activity_index=0,
            poi_name="X",
            before=None,
            after=None,
            cost=240,
            reason="because",  # type: ignore[call-arg]
        )


def test_edit_cost_and_index_cannot_be_negative() -> None:
    with pytest.raises(ValidationError):
        _shift(cost=-1)
    with pytest.raises(ValidationError):
        _shift(index=-1)


def test_a_shift_that_changes_nothing_is_not_an_edit() -> None:
    # A no-op listed as an edit would make "edits == []" stop meaning "the
    # plan was already fine".
    with pytest.raises(ValidationError):
        Edit(
            kind=EditKind.SHIFT_TIME,
            activity_index=0,
            poi_name="X",
            before="10:00",
            after="10:00",
            cost=0,
        )


def test_shift_and_change_day_need_both_sides() -> None:
    for kind in (EditKind.SHIFT_TIME, EditKind.CHANGE_DAY):
        with pytest.raises(ValidationError):
            Edit(kind=kind, activity_index=0, poi_name="X", before="1", after=None, cost=1)
        with pytest.raises(ValidationError):
            Edit(kind=kind, activity_index=0, poi_name="X", before=None, after="2", cost=1)


def test_a_drop_has_no_after() -> None:
    drop = Edit(
        kind=EditKind.DROP_ACTIVITY,
        activity_index=1,
        poi_name="Nanputuo Temple",
        before="day 1 14:00",
        after=None,
        cost=240,
    )
    assert drop.after is None
    with pytest.raises(ValidationError):
        Edit(
            kind=EditKind.DROP_ACTIVITY,
            activity_index=1,
            poi_name="Nanputuo Temple",
            before="14:00",
            after="15:00",
            cost=240,
        )


def test_exclusion_is_frozen_and_complete() -> None:
    x = Exclusion(
        activity_index=2, poi_name="Zengcuo'an", field="start", reason="start is unknown"
    )
    assert (x.activity_index, x.field) == (2, "start")
    with pytest.raises(ValidationError):
        x.reason = "other"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        Exclusion(activity_index=2, poi_name="Z", field="start")  # type: ignore[call-arg]


# -- RepairResult -------------------------------------------------------------


def test_result_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        _result(minimal=True)  # near-miss of proven_minimal


def test_an_infeasible_result_carries_no_plan() -> None:
    # A caller must not be able to read a repaired_plan off a failed repair.
    with pytest.raises(ValidationError):
        _infeasible(repaired_plan=_plan())


def test_a_valid_infeasible_result_constructs() -> None:
    r = _infeasible()
    assert not r.feasible and r.repaired_plan is None and r.conflict_core


def test_an_infeasible_result_carries_no_edits() -> None:
    # Edits describe how to reach a repaired plan; there is none to reach.
    with pytest.raises(ValidationError):
        _infeasible(edits=[_shift()], total_cost=30)


def test_an_infeasible_result_cannot_claim_to_be_proven_minimal() -> None:
    # "Minimal" is a claim about a repair, and there is none. Infeasibility
    # proven by the solver is carried by status and conflict_core instead.
    with pytest.raises(ValidationError):
        _infeasible(proven_minimal=True)


def test_a_feasible_result_must_carry_its_plan() -> None:
    # The mirror image: "feasible" with nothing to show for it is just as
    # unusable, and would crash the first caller that trusts the flag.
    with pytest.raises(ValidationError):
        _result(repaired_plan=None)


def test_a_feasible_result_has_no_conflict_core() -> None:
    with pytest.raises(ValidationError):
        _result(
            conflict_core=["Activity 0 must fit inside its day"],
            conflict_proven_minimal=True,
        )


def test_a_conflict_core_must_say_whether_it_is_proven_minimal() -> None:
    # A reader told "these requirements conflict" assumes every one is needed.
    # A core whose minimality is unstated is therefore not constructible.
    with pytest.raises(ValidationError):
        _infeasible(conflict_proven_minimal=None)


def test_a_core_that_is_not_proven_minimal_is_representable() -> None:
    r = _infeasible(conflict_proven_minimal=False)
    assert r.conflict_proven_minimal is False


def test_minimality_of_a_core_that_does_not_exist_cannot_be_stated() -> None:
    # Infeasible with no core computed (e.g. a timeout): neither True nor
    # False is a claim anyone can stand behind.
    assert _infeasible(
        conflict_core=[], conflict_proven_minimal=None
    ).conflict_proven_minimal is None
    with pytest.raises(ValidationError):
        _infeasible(conflict_core=[], conflict_proven_minimal=True)
    with pytest.raises(ValidationError):
        _result(conflict_proven_minimal=False)


def test_a_result_that_is_not_proven_minimal_still_carries_its_edits() -> None:
    # A timed-out repair that works is still a repair; it is merely unproven.
    r = _result(
        proven_minimal=False,
        edits=[_shift()],
        total_cost=30,
        status="FEASIBLE",
    )
    assert r.feasible and not r.proven_minimal
    assert r.edits == [_shift()]


def test_total_cost_must_equal_the_sum_of_edit_costs() -> None:
    # A headline number that disagrees with its own breakdown is the kind of
    # discrepancy a reader finds only after quoting it.
    with pytest.raises(ValidationError):
        _result(edits=[_shift(cost=30)], total_cost=29)
    ok = _result(edits=[_shift(cost=30), _shift(cost=15, index=1)], total_cost=45)
    assert ok.total_cost == 45


def test_the_weights_are_mandatory() -> None:
    # Any published result must report the weights that produced it, so there
    # is deliberately no default to fall back on.
    fields: dict[str, Any] = {
        "feasible": True,
        "proven_minimal": True,
        "total_cost": 0,
        "repaired_plan": _plan(),
        "solve_seconds": 0.0,
        "status": "OPTIMAL",
    }
    with pytest.raises(ValidationError):
        RepairResult(**fields)


def test_negative_solve_time_is_rejected() -> None:
    with pytest.raises(ValidationError):
        _result(solve_seconds=-0.1)


def test_exclusions_ride_along_on_either_outcome() -> None:
    x = Exclusion(activity_index=0, poi_name="X", field="cost", reason="cost is unknown")
    assert _result(exclusions=[x]).exclusions == [x]
    assert _infeasible(exclusions=[x]).exclusions == [x]


def test_result_is_frozen() -> None:
    with pytest.raises(ValidationError):
        _result().feasible = False  # type: ignore[misc]


def test_result_round_trips_through_json() -> None:
    # The CLI's --format json output must load back into the same model.
    r = _result(
        proven_minimal=False,
        edits=[_shift()],
        total_cost=30,
        status="FEASIBLE",
        exclusions=[
            Exclusion(activity_index=1, poi_name="Y", field="start", reason="start is unknown")
        ],
    )
    assert RepairResult.model_validate_json(r.model_dump_json()) == r
    f = _infeasible()
    assert RepairResult.model_validate_json(f.model_dump_json()) == f


def test_a_result_must_name_the_solver_that_produced_it() -> None:
    """Two OR-Tools builds can return different equal-cost repairs.

    The cost does not identify which repair came back, so a result without
    its solver version cannot be reproduced. This is the same omission D20
    fixed for OSM extracts and OSRM parameters: a component that changes the
    answer, missing from what is supposed to pin the answer.
    """
    fields = {
        "feasible": True,
        "proven_minimal": True,
        "edits": [],
        "total_cost": 0,
        "repaired_plan": _plan(),
        "weights": EditWeights(),
        "solve_seconds": 0.01,
        "status": "OPTIMAL",
    }
    with pytest.raises(ValidationError):
        RepairResult(**fields)


def test_an_empty_solver_version_is_rejected() -> None:
    # "" would satisfy a naive presence check while recording nothing.
    with pytest.raises(ValidationError):
        _result(solver_version="")


def test_an_unexplained_infeasibility_may_say_why_there_is_no_core() -> None:
    r = _infeasible(
        conflict_core=[],
        conflict_proven_minimal=None,
        conflict_unavailable="feasibility was not decided in time",
    )
    assert r.conflict_unavailable and not r.conflict_core


def test_a_reason_for_a_missing_core_cannot_sit_beside_a_core_or_a_repair() -> None:
    with pytest.raises(ValidationError):
        _infeasible(conflict_unavailable="timed out")  # a core is present
    with pytest.raises(ValidationError):
        _result(conflict_unavailable="timed out")  # feasible
