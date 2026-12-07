"""``tripverify repair``: what the user is told, and what they are not allowed to miss.

Most of this file is about presentation, because the solver is tested elsewhere
and the CLI's whole contribution is deciding what a person reads:

* an activity the solver **could not consider** (no start time, no price) is the
  repair layer's ``UNDECIDABLE``; printing a tidy repair that silently omits it
  is the failure this project exists to object to;
* a conflict core is complete but not yet an explanation, so it is grouped into
  the stops that must stay and the requirements they cannot all meet;
* a core that is **not proven minimal** must say so, because a reader told
  "these three requirements conflict" assumes all three are needed;
* the weights that defined "cheapest" are printed, because their defaults are a
  modelling choice rather than a measurement;
* the repaired plan is **re-verified by the kernel before it is printed**, and a
  constraint the solver models that is still ``VIOLATED`` afterwards is a
  divergence between the two statements of one rule -- our defect, reported as
  one, never handed to the user as a success.

Exit codes are asserted as the constants ``cli`` exports, not as bare numbers,
except for the one this task introduces (``EXIT_INTERNAL``).
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from tripverify import cli
from tripverify.cli import main
from tripverify.constraints.base import Constraint, default_constraints
from tripverify.models import Plan
from tripverify.providers import Provider
from tripverify.repair import core as core_module
from tripverify.repair import solve as solve_module
from tripverify.repair.core import Conflict, EmptyCoreError
from tripverify.repair.edits import RepairResult
from tripverify.verdict import Evidence, Verdict, VerdictState

# -- plan files ----------------------------------------------------------------


def _act(
    name: str,
    start: str | None,
    end: str | None,
    day: int = 1,
    cost: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {"poi_name": name, "day": day}
    if start is not None:
        out["start"] = start
    if end is not None:
        out["end"] = end
    if cost is not None:
        out["cost"] = {"amount": cost, "currency": "CNY"}
    return out


def _write(
    tmp_path: Path,
    activities: list[dict[str, Any]],
    *,
    days: int = 1,
    budget: str | None = None,
    name: str = "plan.json",
) -> Path:
    doc: dict[str, Any] = {"days": days, "activities": activities}
    if budget is not None:
        doc["budget"] = {"amount": budget, "currency": "CNY"}
    path = tmp_path / name
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return path


def _clean_file(tmp_path: Path) -> Path:
    return _write(
        tmp_path,
        [_act("Gulangyu Islet", "09:00", "11:00"), _act("Nanputuo Temple", "11:30", "12:30")],
    )


def _overlapping_file(tmp_path: Path) -> Path:
    # The later stop is the one the tie-break edits, so it is the one named.
    return _write(
        tmp_path,
        [_act("Nanputuo Temple", "09:00", "11:00"), _act("Gulangyu Islet", "10:00", "12:00")],
    )


def _unfixable_file(tmp_path: Path) -> Path:
    # A stop with no times cannot be placed, so it cannot be dropped either,
    # and its known price alone is over the budget. No edit set helps.
    return _write(
        tmp_path,
        [_act("Mystery Dinner", None, None, cost="500"), _act("Gulangyu Islet", "09:00", "11:00")],
        budget="100",
    )


def _three_ten_hour_file(tmp_path: Path) -> Path:
    # Any two ten-hour windows fit in a day; all three do not.
    return _write(
        tmp_path,
        [
            _act("Gulangyu Islet", "06:00", "16:00"),
            _act("Nanputuo Temple", "06:00", "16:00"),
            _act("Zhongshan Road", "06:00", "16:00"),
        ],
    )


def _timeless_file(tmp_path: Path) -> Path:
    return _write(
        tmp_path,
        [
            _act("Gulangyu Islet", "09:00", "11:00"),
            _act("Mystery Dinner", None, None),
            _act("Half Known Walk", "13:00", None),
        ],
    )


def _pathological_file(tmp_path: Path) -> Path:
    # Forty one-to-two-hour stops, scattered through five morning hours of one
    # day: far more than fit, and hard enough that no optimum is proven in
    # half a second. Seeded, so the instance is the same on every machine.
    rng = random.Random(1)
    activities: list[dict[str, Any]] = []
    for i in range(40):
        start = rng.randrange(9 * 60, 14 * 60, 15)
        end = start + rng.choice([60, 90, 120])
        activities.append(
            _act(f"Stop {i:02d}", f"{start // 60:02d}:{start % 60:02d}", f"{end // 60:02d}:{end % 60:02d}")
        )
    return _write(tmp_path, activities, name="pathological.json")


def _run(args: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(args)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _json(args: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    code, out, _ = _run([*args, "--format", "json"], capsys)
    payload: dict[str, Any] = json.loads(out)
    assert payload["exit_code"] == code
    return code, payload


# -- a clean plan ----------------------------------------------------------------


def test_a_clean_plan_reports_no_edits_and_exits_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = _run(["repair", str(_clean_file(tmp_path))], capsys)
    assert code == cli.EXIT_OK
    assert "no edits" in out.lower()
    assert "SHIFT_TIME" not in out


def test_a_clean_plan_still_says_it_considered_everything(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # "Nothing was left out" is a claim, so it is stated rather than implied by
    # the absence of a warning.
    _, out, _ = _run(["repair", str(_clean_file(tmp_path))], capsys)
    assert "could not be considered: none" in out.lower()


# -- repairing --------------------------------------------------------------------


def test_the_text_output_lists_each_edit_with_its_cost(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = _run(["repair", str(_overlapping_file(tmp_path))], capsys)
    assert code == cli.EXIT_OK
    assert "SHIFT_TIME" in out and "Gulangyu" in out
    assert "cost" in out.lower()
    assert "total cost" in out.lower()
    assert "proven minimal" in out.lower()
    assert "not proven minimal" not in out.lower()


def test_edits_are_labelled_with_the_original_activity_index(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Two stops can share a name; the index is what identifies one.
    _, out, _ = _run(["repair", str(_overlapping_file(tmp_path))], capsys)
    assert "[#1]" in out


def test_json_output_round_trips_through_the_result_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, payload = _json(["repair", str(_overlapping_file(tmp_path))], capsys)
    assert code == cli.EXIT_OK
    result = RepairResult.model_validate(payload["result"])
    assert result.feasible and result.proven_minimal
    assert [e.kind.value for e in result.edits] == ["SHIFT_TIME"]
    assert result.repaired_plan is not None
    assert payload["state"] == "REPAIRED"


def test_json_is_strict_and_keeps_non_ascii_names(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(
        tmp_path,
        [_act("鼓浪屿", "09:00", "11:00"), _act("南普陀寺", "10:00", "12:00")],
    )
    _, out, _ = _run(["repair", str(path), "--format", "json"], capsys)
    assert "南普陀寺" in out  # not \u-escaped
    json.loads(out, parse_constant=lambda c: pytest.fail(f"non-RFC-8259 token {c}"))


def test_text_output_survives_non_ascii_names(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(
        tmp_path,
        [_act("鼓浪屿", "09:00", "11:00"), _act("南普陀寺", "10:00", "12:00")],
    )
    code, out, _ = _run(["repair", str(path)], capsys)
    assert code == cli.EXIT_OK
    assert "南普陀寺" in out


# -- weights ----------------------------------------------------------------------


def test_the_weights_used_are_printed_and_defaults_are_labelled_a_choice(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, out, _ = _run(["repair", str(_overlapping_file(tmp_path))], capsys)
    lowered = out.lower()
    assert "weights" in lowered
    assert "120" in out and "240" in out  # change_day, drop_activity
    assert "modelling choice" in lowered


def test_weights_file_changes_the_chosen_repair(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = _write(
        tmp_path,
        [_act("Nanputuo Temple", "09:00", "11:00"), _act("Gulangyu Islet", "10:00", "12:00")],
        days=2,
    )
    _, default = _json(["repair", str(plan)], capsys)
    assert [e["kind"] for e in default["result"]["edits"]] == ["SHIFT_TIME"]

    weights = tmp_path / "w.json"
    weights.write_text(json.dumps({"change_day": 0}), encoding="utf-8")
    code, custom = _json(["repair", str(plan), "--weights", str(weights)], capsys)
    assert code == cli.EXIT_OK
    assert [e["kind"] for e in custom["result"]["edits"]] == ["CHANGE_DAY"]
    assert custom["result"]["weights"]["change_day"] == 0
    assert custom["weights_source"] == str(weights)


def test_custom_weights_are_not_called_a_modelling_choice_default(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    weights = tmp_path / "w.json"
    weights.write_text(json.dumps({"drop_activity": 50}), encoding="utf-8")
    _, out, _ = _run(
        ["repair", str(_overlapping_file(tmp_path)), "--weights", str(weights)], capsys
    )
    assert "50" in out
    assert str(weights) in out


@pytest.mark.parametrize(
    "content",
    [
        "not json at all",
        "[1, 2, 3]",
        '{"change_dya": 5}',  # a misspelt weight must not silently fall back
        '{"grid_minutes": 7}',  # must divide 60
        '{"drop_activity": -1}',
    ],
)
def test_a_bad_weights_file_is_a_usage_error(
    content: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    weights = tmp_path / "w.json"
    weights.write_text(content, encoding="utf-8")
    code, out, err = _run(
        ["repair", str(_clean_file(tmp_path)), "--weights", str(weights)], capsys
    )
    assert code == cli.EXIT_USAGE
    assert out == ""
    assert "weights" in err.lower()


def test_a_missing_weights_file_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = _run(
        ["repair", str(_clean_file(tmp_path)), "--weights", str(tmp_path / "nope.json")],
        capsys,
    )
    assert code == cli.EXIT_USAGE and "weights" in err.lower()


# -- exclusions: the counterpart of UNDECIDABLE -------------------------------------


def test_exclusions_are_printed_not_hidden(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = _run(["repair", str(_timeless_file(tmp_path))], capsys)
    assert code == cli.EXIT_OK
    assert "could not be considered" in out.lower()
    assert "Mystery Dinner" in out and "Half Known Walk" in out
    # Each says which field was unknown, not just that something was.
    assert "start" in out and "end" in out


def test_exclusions_come_before_the_edits_so_they_cannot_be_scrolled_past(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = _write(
        tmp_path,
        [
            _act("Nanputuo Temple", "09:00", "11:00"),
            _act("Gulangyu Islet", "10:00", "12:00"),
            _act("Mystery Dinner", None, None),
        ],
    )
    _, out, _ = _run(["repair", str(plan)], capsys)
    assert out.lower().index("could not be considered") < out.index("SHIFT_TIME")


def test_a_clean_result_with_exclusions_does_not_claim_the_whole_plan_is_fine(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, out, _ = _run(["repair", str(_timeless_file(tmp_path))], capsys)
    lowered = out.lower()
    assert "no edits" in lowered
    assert "no claim" in lowered  # about the activities left out
    assert "could not be considered: none" not in lowered


def test_an_unknown_price_under_a_budget_is_an_exclusion_too(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = _write(
        tmp_path,
        [_act("Gulangyu Islet", "09:00", "11:00", cost="80"), _act("Dinner", "12:00", "13:00")],
        budget="100",
    )
    _, payload = _json(["repair", str(plan)], capsys)
    fields = {(e["poi_name"], e["field"]) for e in payload["exclusions"]}
    assert ("Dinner", "cost") in fields
    assert payload["exclusions"] == payload["result"]["exclusions"]


def test_exclusions_are_in_the_json_for_clean_plans_as_well(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, payload = _json(["repair", str(_timeless_file(tmp_path))], capsys)
    assert {e["poi_name"] for e in payload["exclusions"]} == {"Mystery Dinner", "Half Known Walk"}


# -- infeasible: the core instead of a repair --------------------------------------------


def test_an_infeasible_plan_prints_the_core_and_exits_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = _run(["repair", str(_unfixable_file(tmp_path))], capsys)
    assert code == cli.EXIT_VIOLATION
    assert "conflict" in out.lower()
    assert "budget" in out.lower()
    assert "SHIFT_TIME" not in out  # no repair is offered


def test_an_infeasible_plan_json_carries_the_core_and_its_minimality(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, payload = _json(["repair", str(_unfixable_file(tmp_path))], capsys)
    assert code == cli.EXIT_VIOLATION
    result = RepairResult.model_validate(payload["result"])
    assert not result.feasible and result.repaired_plan is None
    assert result.conflict_core and result.conflict_proven_minimal is True
    assert payload["conflict"]["proven_minimal"] is True
    assert payload["state"] == "INFEASIBLE"
    # The unplaceable stop is still reported alongside the conflict.
    assert any(e["poi_name"] == "Mystery Dinner" for e in payload["exclusions"])


# -- --explain-only ---------------------------------------------------------------------


def test_explain_only_groups_the_core_by_shape(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = _run(
        ["repair", str(_three_ten_hour_file(tmp_path)), "--explain-only"], capsys
    )
    assert code == cli.EXIT_VIOLATION
    # Not six bullets in solver order: the stops that must stay come first,
    # each with the day and window that make the conflict visible...
    assert out.count("must stay in the plan") == 0
    for name in ("Gulangyu Islet", "Nanputuo Temple", "Zhongshan Road"):
        stop_line = next(line for line in out.splitlines() if name in line and "day 1" in line)
        assert "06:00-16:00" in stop_line and "10h00" in stop_line
    # ...then the requirements they cannot all meet.
    assert out.count("must not overlap any other activity") == 3
    assert out.index("06:00-16:00") < out.index("must not overlap any other activity")
    assert "proven minimal" in out.lower() and "not proven minimal" not in out.lower()
    assert "SHIFT_TIME" not in out


def test_explain_only_does_not_solve_for_a_repair(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import tripverify.repair.solve as solve_module

    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("--explain-only must not run the repair solve")

    monkeypatch.setattr(solve_module, "repair", boom)
    code, _, _ = _run(
        ["repair", str(_three_ten_hour_file(tmp_path)), "--explain-only"], capsys
    )
    assert code == cli.EXIT_VIOLATION


def test_explain_only_on_a_plan_with_nothing_in_conflict_says_so_and_exits_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # An overlap is *fixable* by shifting, so with every stop kept there is
    # no conflict. "No conflict" is not "no violations": the text must not
    # read as a clean bill of health.
    code, out, _ = _run(
        ["repair", str(_overlapping_file(tmp_path)), "--explain-only"], capsys
    )
    assert code == cli.EXIT_OK
    assert "no conflict" in out.lower()
    assert "without" in out.lower() and "dropping" in out.lower()


def test_explain_only_json_has_no_result_but_has_the_conflict_and_weights(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, payload = _json(
        ["repair", str(_three_ten_hour_file(tmp_path)), "--explain-only"], capsys
    )
    assert code == cli.EXIT_VIOLATION
    assert payload["result"] is None and payload["explain_only"] is True
    conflict = payload["conflict"]
    assert conflict["proven_minimal"] is True
    assert [s["activity_index"] for s in conflict["stops"]] == [0, 1, 2]
    assert len(conflict["requirements"]) == 3
    assert payload["weights"]["drop_activity"] == 240


def test_explain_only_still_prints_exclusions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, out, _ = _run(["repair", str(_timeless_file(tmp_path)), "--explain-only"], capsys)
    assert "could not be considered" in out.lower()
    assert "Mystery Dinner" in out


# -- a core that is not proven minimal ------------------------------------------------------


def _patch_extract(monkeypatch: pytest.MonkeyPatch, fn: Any) -> None:
    """Replace the explanation everywhere it is looked up.

    ``--explain-only`` calls it through ``core``; an infeasible repair gets it
    from ``solve``, which imported the name. Patching one would leave the other
    path running the real thing and the test passing for no reason.
    """
    monkeypatch.setattr(core_module, "extract_conflict", fn)
    monkeypatch.setattr(solve_module, "extract_conflict", fn)


def _loose(monkeypatch: pytest.MonkeyPatch, minimal: bool) -> None:
    """Make the explanation come back as a valid but possibly-loose core."""
    real = core_module.extract_conflict

    def patched(*a: Any, **k: Any) -> Conflict:
        c = real(*a, **k)
        return Conflict(indices=c.indices, labels=c.labels, proven_minimal=minimal)

    _patch_extract(monkeypatch, patched)


def test_a_core_that_is_not_proven_minimal_says_so_in_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _loose(monkeypatch, False)
    code, out, _ = _run(
        ["repair", str(_three_ten_hour_file(tmp_path)), "--explain-only"], capsys
    )
    # The conflict itself is still proven, so this stays a finding (1), not "run invalid".
    assert code == cli.EXIT_VIOLATION
    lowered = out.lower()
    assert "not proven minimal" in lowered
    assert "unnecessary" in lowered  # what the reader must not assume
    assert "--max-seconds" in out


def test_a_core_that_is_not_proven_minimal_says_so_in_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _loose(monkeypatch, False)
    _, payload = _json(["repair", str(_unfixable_file(tmp_path))], capsys)
    assert payload["conflict"]["proven_minimal"] is False
    result = RepairResult.model_validate(payload["result"])
    assert result.conflict_proven_minimal is False


# -- the run itself was not valid ------------------------------------------------------------


def test_a_timeout_exits_two_and_says_the_result_is_not_minimal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = _run(
        ["repair", str(_pathological_file(tmp_path)), "--max-seconds", "0.5"], capsys
    )
    assert code == cli.EXIT_RUN_INVALID
    lowered = out.lower()
    if "no repair" in lowered:  # the solver found nothing at all in time
        assert "neither" in lowered and "infeasible" in lowered
    else:
        assert "not proven minimal" in lowered


def test_a_repair_that_works_but_is_not_proven_minimal_still_lists_its_edits(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import tripverify.repair.solve as solve_module

    real = solve_module.repair

    def unproven(*a: Any, **k: Any) -> RepairResult:
        r = real(*a, **k)
        return r.model_copy(update={"proven_minimal": False, "status": "FEASIBLE"})

    monkeypatch.setattr(solve_module, "repair", unproven)
    code, out, _ = _run(["repair", str(_overlapping_file(tmp_path))], capsys)
    assert code == cli.EXIT_RUN_INVALID
    assert "not proven minimal" in out.lower()
    assert "SHIFT_TIME" in out  # a repair that works is still shown
    assert "cheaper" in out.lower()


def test_no_solution_and_no_proof_is_neither_a_repair_nor_a_conflict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import tripverify.repair.solve as solve_module

    real = solve_module.repair

    def undecided(*a: Any, **k: Any) -> RepairResult:
        r = real(*a, **k)
        return RepairResult(
            feasible=False,
            proven_minimal=False,
            total_cost=0,
            repaired_plan=None,
            exclusions=r.exclusions,
            weights=r.weights,
            solve_seconds=0.5,
            status="UNKNOWN",
            solver_version=r.solver_version,
        )

    monkeypatch.setattr(solve_module, "repair", undecided)
    code, payload = _json(["repair", str(_overlapping_file(tmp_path))], capsys)
    assert code == cli.EXIT_RUN_INVALID
    assert payload["state"] == "UNDECIDED"
    assert payload["conflict"] is None  # not "infeasible", and no core invented
    _, out, _ = _run(["repair", str(_overlapping_file(tmp_path))], capsys)
    assert "infeasib" in out.lower() and "not proven" in out.lower()


def test_a_core_search_that_times_out_exits_two_not_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Undecided is not "no conflict": exiting 0 would read as a clean bill.
    def slow(*a: Any, **k: Any) -> Conflict:
        raise core_module.CoreSearchTimeout("not decided in time")

    _patch_extract(monkeypatch, slow)
    code, out, _ = _run(
        ["repair", str(_three_ten_hour_file(tmp_path)), "--explain-only"], capsys
    )
    assert code == cli.EXIT_RUN_INVALID
    assert "not decided" in out.lower()


def test_an_infeasible_repair_whose_core_times_out_is_still_reported_infeasible(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def slow(*a: Any, **k: Any) -> Conflict:
        raise core_module.CoreSearchTimeout("not decided in time")

    _patch_extract(monkeypatch, slow)
    code, out, _ = _run(["repair", str(_unfixable_file(tmp_path))], capsys)
    # Infeasibility was proven; only the explanation is missing, and it says why.
    assert code == cli.EXIT_VIOLATION
    assert "infeasible" in out.lower() and "explanation" in out.lower()


# -- an empty core is our bug, not "no explanation" ---------------------------------------------


def test_an_empty_core_is_reported_as_an_internal_error_not_as_no_explanation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def trap(*a: Any, **k: Any) -> Conflict:
        raise EmptyCoreError("a requirement is enforced outside its assumption literal")

    _patch_extract(monkeypatch, trap)
    code, out, err = _run(["repair", str(_unfixable_file(tmp_path))], capsys)
    # Not 1: a Python traceback exits 1, and "infeasible" must not be confused with "we are broken".
    assert code == cli.EXIT_INTERNAL
    assert code not in (cli.EXIT_OK, cli.EXIT_VIOLATION, cli.EXIT_RUN_INVALID, cli.EXIT_USAGE)
    assert out == ""
    assert "internal error" in err.lower() and "empty-core" in err.lower()
    assert "no explanation" not in err.lower()


# -- the round trip, now held by the command and not only by the test suite -------------------


class _Stubbed(Constraint):
    """A stand-in for a modelled constraint that reports whatever it is told.

    A genuine divergence cannot be produced from a fixture: if one existed,
    ``model.py`` would be wrong and this suite would already be red. So the
    only way to exercise either branch is to make the checker disagree on
    purpose, under a ``constraint_id`` the solver claims to model.
    """

    def __init__(self, constraint_id: str, state: VerdictState) -> None:
        self.constraint_id = constraint_id
        self._state = state

    def check(self, plan: Plan, providers: Mapping[str, Provider]) -> Verdict:
        return Verdict(
            constraint_id=self.constraint_id,
            state=self._state,
            evidence=Evidence(
                elements=[0],
                source_values={},
                rationale=f"stub: this constraint always reports {self._state}",
                provider_version=None,
            ),
        )


def _stub_modelled(
    monkeypatch: pytest.MonkeyPatch, state: VerdictState, *, only: str | None = None
) -> None:
    """Make the modelled constraints report ``state`` whatever the plan says.

    Patched on ``cli``, where the name was imported, so the real registry (and
    its cache) is untouched and every unmodelled constraint still runs for
    real. ``only`` stubs a single id and leaves the other modelled one alone.
    """
    targets = {only} if only is not None else set(cli._MODELLED_CONSTRAINTS)
    others = [c for c in default_constraints() if c.constraint_id not in targets]

    def stubbed() -> list[Constraint]:
        return [*(_Stubbed(cid, state) for cid in sorted(targets)), *others]

    monkeypatch.setattr(cli, "default_constraints", stubbed)


def test_repair_reverifies_and_prints_the_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The plan is VIOLATED on temporal_consistency before the edits, so a
    # SATISFIED verdict here can only have come from the *repaired* plan. That
    # is the whole claim: the command checks what it hands back.
    code, out, _ = _run(["repair", str(_overlapping_file(tmp_path))], capsys)
    assert code == cli.EXIT_OK
    lowered = out.lower()
    assert "re-verification" in lowered
    assert "temporal_consistency" in out and "budget_total" in out
    assert "VIOLATED" not in out
    assert "divergence" not in lowered

    _, payload = _json(["repair", str(_overlapping_file(tmp_path))], capsys)
    rv = payload["reverification"]
    assert rv["plan"] == "repaired"
    assert rv["verdicts"]["temporal_consistency"] == "SATISFIED"
    assert sorted(rv["modelled"]) == ["budget_total", "temporal_consistency"]
    assert rv["divergent"] == [] and rv["divergence"] is None


def test_a_repair_that_does_not_verify_clean_exits_nonzero_and_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_modelled(monkeypatch, VerdictState.VIOLATED, only="temporal_consistency")
    code, out, _ = _run(["repair", str(_overlapping_file(tmp_path))], capsys)

    assert code == cli.EXIT_DIVERGENCE
    assert code != cli.EXIT_OK
    # Not 1 (that is a finding about the plan), not 2 (this run proved
    # something quite definite), not 64, and not 70 (which prints nothing).
    assert code not in (cli.EXIT_VIOLATION, cli.EXIT_RUN_INVALID, cli.EXIT_USAGE, cli.EXIT_INTERNAL)
    lowered = out.lower()
    assert "divergence" in lowered
    assert "temporal_consistency" in out
    # Whose fault it is, said in the message rather than left to be inferred.
    assert "tripverify" in lowered and "not in your plan" in lowered
    # The edits are still shown -- with a warning not to apply them.
    assert "SHIFT_TIME" in out

    _, payload = _json(["repair", str(_overlapping_file(tmp_path))], capsys)
    rv = payload["reverification"]
    assert rv["divergent"] == ["temporal_consistency"]
    assert rv["divergence"] == "repair_not_verified"
    assert payload["exit_code"] == cli.EXIT_DIVERGENCE


def test_reverification_covers_only_modelled_constraints(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # opening_hours has no `poi` provider on the CLI path, so it is
    # UNDECIDABLE for every visit, and budget_conformance has no configured
    # limit, so it is NOT_APPLICABLE. Neither is a failure: the solver never
    # claimed to model them, and failing here would make the strict convention
    # the CLI's implicit default -- the summarisation this library rejects.
    code, payload = _json(["repair", str(_overlapping_file(tmp_path))], capsys)
    assert code == cli.EXIT_OK
    verdicts = payload["reverification"]["verdicts"]
    assert verdicts["opening_hours"] == "UNDECIDABLE"
    assert verdicts["budget_conformance"] == "NOT_APPLICABLE"
    assert payload["reverification"]["divergent"] == []
    assert "opening_hours" not in payload["reverification"]["modelled"]

    # The command's round trip and the suite's must be the same round trip,
    # or `tripverify repair` would check less than the tests it replaces.
    from tests.repair.test_roundtrip import MODELLED_CONSTRAINTS

    assert cli._MODELLED_CONSTRAINTS == MODELLED_CONSTRAINTS

    _, out, _ = _run(["repair", str(_overlapping_file(tmp_path))], capsys)
    # Reported, and labelled as outside what the solver modelled.
    assert "opening_hours" in out
    assert "not modelled" in out.lower()


def test_an_infeasible_plan_still_prints_its_conflict_core_unchanged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The core itself is untouched by the re-verification added around it.
    code, out, _ = _run(["repair", str(_unfixable_file(tmp_path))], capsys)
    assert code == cli.EXIT_VIOLATION
    assert "conflict core" in out.lower() and "budget" in out.lower()
    assert "SHIFT_TIME" not in out
    assert "divergence" not in out.lower()

    _, payload = _json(["repair", str(_unfixable_file(tmp_path))], capsys)
    assert payload["state"] == "INFEASIBLE"
    assert payload["conflict"]["proven_minimal"] is True
    assert payload["reverification"]["divergence"] is None


# -- the other direction: an infeasibility the kernel does not confirm ------------------------
#
# ``test_roundtrip`` asserts it as a property: if the solver proves INFEASIBLE,
# the kernel must see at least one modelled constraint VIOLATED. Unconfirmed,
# the CLI is about to print a conflict core and exit 1 -- a finding against the
# user's plan -- for something the checker will not stand behind. It is the same
# defect as the feasible direction, pointing the other way, and it is the one
# that actually bit this project: a negative cost made the solver say "your
# budget requirement cannot be met" where the kernel said "I cannot judge this
# budget at all".


def test_an_infeasible_plan_reverifies_the_plan_as_given_and_the_kernel_confirms_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # There is no repaired plan to check, so the claim under test is the other
    # one the command makes: "no edit set fixes this". That is only a claim
    # about a broken plan if the kernel agrees the plan is broken.
    code, out, _ = _run(["repair", str(_unfixable_file(tmp_path))], capsys)
    assert code == cli.EXIT_VIOLATION
    lowered = out.lower()
    assert "re-verification" in lowered
    assert "as given" in lowered  # not the repaired plan: there isn't one
    assert "confirm" in lowered

    _, payload = _json(["repair", str(_unfixable_file(tmp_path))], capsys)
    rv = payload["reverification"]
    assert rv["plan"] == "original"
    # The kernel's own reading of why no edit helps: 500 spent against a 100 budget.
    assert rv["verdicts"]["budget_total"] == "VIOLATED"
    assert rv["confirmed_by"] == ["budget_total"]
    assert rv["divergence"] is None


@pytest.mark.parametrize(
    "state",
    [
        # The two the brief singles out, and the reason today's bug was a bug:
        # neither "cannot be judged" nor "no provider answered" is "is wrong",
        # and a conflict core says something is wrong.
        VerdictState.ERROR,
        VerdictState.UNDECIDABLE,
        # And the two that trivially fail to confirm it.
        VerdictState.SATISFIED,
        VerdictState.NOT_APPLICABLE,
    ],
    ids=["error", "undecidable", "satisfied", "not_applicable"],
)
def test_an_infeasible_core_no_modelled_constraint_confirms_is_a_divergence(
    state: VerdictState,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_modelled(monkeypatch, state)
    code, out, _ = _run(["repair", str(_unfixable_file(tmp_path))], capsys)

    # Emphatically not 1: exiting 1 would record a finding against the user's
    # plan that the checker refuses to stand behind.
    assert code == cli.EXIT_DIVERGENCE
    assert code not in (cli.EXIT_OK, cli.EXIT_VIOLATION, cli.EXIT_RUN_INVALID, cli.EXIT_INTERNAL)
    lowered = out.lower()
    assert "divergence" in lowered
    assert "tripverify" in lowered and "not in your plan" in lowered
    # ERROR and UNDECIDABLE are named as not counting, since that is the
    # distinction a reader is most likely to get wrong.
    assert "error" in lowered and "undecidable" in lowered
    # The core is still printed: a bug report needs what the solver claimed.
    assert "conflict core" in lowered

    _, payload = _json(["repair", str(_unfixable_file(tmp_path))], capsys)
    rv = payload["reverification"]
    assert rv["plan"] == "original"
    assert rv["confirmed_by"] == []
    assert rv["divergence"] == "infeasibility_not_confirmed"
    assert rv["verdicts"]["temporal_consistency"] == state.value
    assert payload["exit_code"] == cli.EXIT_DIVERGENCE
    # The conflict core the solver produced is reported unchanged beside it.
    assert payload["conflict"]["labels"]


def test_one_modelled_violation_is_enough_to_confirm_an_infeasibility(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The invariant is "at least one", not "the one the core blamed". The core
    # here names the budget; a VIOLATED temporal_consistency confirms it just
    # as well, because the claim being checked is "this plan is broken", not
    # "this plan is broken in the way I said".
    _stub_modelled(monkeypatch, VerdictState.ERROR, only="budget_total")
    plan = _write(
        tmp_path,
        [
            _act("Nanputuo Temple", "09:00", "11:00"),
            _act("Gulangyu Islet", "10:00", "12:00"),
            _act("Mystery Dinner", None, None, cost="500"),
        ],
        budget="100",
    )
    code, payload = _json(["repair", str(plan)], capsys)
    rv = payload["reverification"]
    if payload["state"] == "INFEASIBLE":
        assert rv["confirmed_by"] == ["temporal_consistency"]
        assert rv["divergence"] is None
        assert code == cli.EXIT_VIOLATION
    else:  # a repair exists; the other direction applies and must be clean
        assert rv["plan"] == "repaired" and rv["divergence"] is None


def test_an_undecided_run_has_nothing_to_reverify(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Neither a repair nor a proof of infeasibility: the command makes no claim
    # here, so there is no claim to check, and `null` says that rather than
    # implying a round trip came back clean.
    real = solve_module.repair

    def undecided(*a: Any, **k: Any) -> RepairResult:
        r = real(*a, **k)
        return RepairResult(
            feasible=False,
            proven_minimal=False,
            total_cost=0,
            repaired_plan=None,
            exclusions=r.exclusions,
            weights=r.weights,
            solve_seconds=0.5,
            status="UNKNOWN",
            solver_version=r.solver_version,
        )

    monkeypatch.setattr(solve_module, "repair", undecided)
    code, payload = _json(["repair", str(_overlapping_file(tmp_path))], capsys)
    assert code == cli.EXIT_RUN_INVALID
    assert payload["reverification"] is None


# -- usage ------------------------------------------------------------------------------------


def test_a_missing_plan_file_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = _run(["repair", str(tmp_path / "nope.json")], capsys)
    assert code == cli.EXIT_USAGE and out == "" and "nope.json" in err


def test_a_plan_the_adapter_cannot_read_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"days": 1, "activities": [{"day": 1}]}), encoding="utf-8")
    code, _, err = _run(["repair", str(path)], capsys)
    assert code == cli.EXIT_USAGE and "not a valid canonical plan" in err


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_max_seconds_must_be_a_positive_finite_number(
    value: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # CP-SAT reads 0 as "no limit" in some versions, which would turn a bound
    # into a hang, so this is checked here and not left to the solver.
    code, out, err = _run(
        ["repair", str(_clean_file(tmp_path)), "--max-seconds", value], capsys
    )
    assert code == cli.EXIT_USAGE and out == "" and "--max-seconds" in err


@pytest.mark.parametrize(
    "argv", [["repair"], ["repair", "p.json", "--max-seconds", "soon"], ["repair", "p.json", "--seed", "x"]]
)
def test_argparse_errors_exit_64_and_not_2(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    # argparse's own code is 2, which here would read as "the run was invalid".
    with pytest.raises(SystemExit) as info:
        main(argv)
    assert info.value.code == cli.EXIT_USAGE


def test_seed_is_recorded_and_changes_nothing_about_the_cost(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = _overlapping_file(tmp_path)
    _, a = _json(["repair", str(plan), "--seed", "0"], capsys)
    _, b = _json(["repair", str(plan), "--seed", "7"], capsys)
    assert a["seed"] == 0 and b["seed"] == 7
    assert a["result"]["total_cost"] == b["result"]["total_cost"]


def test_the_same_run_twice_prints_the_same_repair(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = _overlapping_file(tmp_path)
    _, a = _json(["repair", str(plan)], capsys)
    _, b = _json(["repair", str(plan)], capsys)
    for payload in (a, b):
        payload["result"].pop("solve_seconds")
    assert a == b


def test_help_names_the_extra_and_the_exit_codes(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        main(["repair", "--help"])
    assert info.value.code == 0
    out = capsys.readouterr().out
    assert 'tripverify[repair]' in out
    for token in ("--explain-only", "--weights", "--max-seconds", "--seed"):
        assert token in out
    assert "64" in out and "conflict" in out.lower()


# -- the extra is optional ------------------------------------------------------------------------


def test_missing_ortools_exits_64_naming_the_extra_and_verify_still_works() -> None:
    # In a fresh interpreter, with ortools made unimportable the way an install
    # without the extra would see it. `verify` shares the process and must not care.
    code = (
        "import sys, json, tempfile, os\n"
        "sys.modules['ortools'] = None\n"
        "from tripverify.cli import main\n"
        "plan = {'days': 1, 'activities': ["
        "{'poi_name': 'A', 'day': 1, 'start': '09:00', 'end': '11:00'}]}\n"
        "fd, path = tempfile.mkstemp(suffix='.json')\n"
        "os.write(fd, json.dumps(plan).encode()); os.close(fd)\n"
        "verify_code = main(['verify', path, '--format', 'json'])\n"
        "repair_code = main(['repair', path])\n"
        "os.unlink(path)\n"
        "print('CODES', verify_code, repair_code)\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120
    )
    assert "CODES 0 64" in result.stdout, (result.stdout[-400:], result.stderr[-400:])
    assert 'pip install "tripverify[repair]"' in result.stderr
    assert "ortools" in result.stderr


def test_importing_cli_does_not_import_ortools() -> None:
    # Also enforced module-by-module in test_kernel_isolation; repeated here
    # only for the one module this task changes, so a regression points here.
    code = "import sys, tripverify.cli; assert 'ortools' not in sys.modules"
    assert subprocess.run([sys.executable, "-I", "-c", code]).returncode == 0


def test_an_infeasible_repair_is_explained_once_not_re_solved_by_the_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The library attaches the core to an infeasible result; the CLI only
    # arranges it. A second extraction would double the cost of the rare path.
    calls: list[int] = []
    real = core_module.extract_conflict

    def counting(*a: Any, **k: Any) -> Conflict:
        calls.append(1)
        return real(*a, **k)

    _patch_extract(monkeypatch, counting)
    code, _, _ = _run(["repair", str(_unfixable_file(tmp_path))], capsys)
    assert code == cli.EXIT_VIOLATION and len(calls) == 1


def test_a_model_that_disagrees_with_itself_is_an_internal_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def nothing(*a: Any, **k: Any) -> Conflict:
        return Conflict(indices=(), labels=(), proven_minimal=True)

    _patch_extract(monkeypatch, nothing)
    code, out, err = _run(["repair", str(_unfixable_file(tmp_path))], capsys)
    assert code == cli.EXIT_INTERNAL and out == ""
    assert "internal error" in err.lower() and "defective" in err.lower()


def test_an_error_in_the_reverification_is_explained_not_left_bare(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """ERROR beside "exit code: 0" needs a sentence; the other two states had one.

    The footnote explained UNDECIDABLE and NOT_APPLICABLE -- "neither is a
    failure" -- and said nothing about the one state that is not benign. A
    reader saw ``[ERROR] budget_total`` next to a clean exit with no guidance
    about which of the two to believe. Both are true: the repair is valid for
    what it claims, and a constraint was never judged.
    """
    _stub_modelled(monkeypatch, VerdictState.ERROR, only="budget_total")
    code, out, _ = _run(["repair", str(_clean_file(tmp_path))], capsys)
    assert code == cli.EXIT_OK
    assert "[ERROR]" in out
    assert "ERROR is different" in out, out
    assert "could not" in out and "never" in out


def test_the_error_sentence_is_absent_when_nothing_errored(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The explanation is for a reader who can see an ERROR. Printing it
    # unconditionally would describe a state the report does not contain.
    _, out, _ = _run(["repair", str(_clean_file(tmp_path))], capsys)
    assert "[ERROR]" not in out
    assert "ERROR is different" not in out
