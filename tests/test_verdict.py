"""Tests for the five-state verdict semantics (Task 2)."""

from __future__ import annotations

import ast
import json
import pathlib

import pytest
from pydantic import ValidationError

from tripverify.verdict import (
    SEMANTICS_VERSION,
    Evidence,
    Report,
    Verdict,
    VerdictState,
)


# --- VerdictState ----------------------------------------------------------


def test_verdict_state_has_exactly_five_members() -> None:
    assert set(VerdictState) == {
        VerdictState.SATISFIED,
        VerdictState.VIOLATED,
        VerdictState.UNDECIDABLE,
        VerdictState.NOT_APPLICABLE,
        VerdictState.ERROR,
    }
    assert len(VerdictState) == 5


def test_verdict_state_is_a_str_enum_with_stable_values() -> None:
    assert isinstance(VerdictState.SATISFIED, str)
    assert {s.value for s in VerdictState} == {
        "SATISFIED",
        "VIOLATED",
        "UNDECIDABLE",
        "NOT_APPLICABLE",
        "ERROR",
    }
    assert json.dumps(VerdictState.UNDECIDABLE) == '"UNDECIDABLE"'


def test_undecidable_is_distinct_from_error_and_violated() -> None:
    # Global Constraints: UNDECIDABLE must never be folded into another state.
    assert VerdictState.UNDECIDABLE is not VerdictState.ERROR
    assert VerdictState.UNDECIDABLE != VerdictState.ERROR
    assert VerdictState.UNDECIDABLE != VerdictState.VIOLATED


def test_verdict_state_round_trips_through_its_value() -> None:
    for state in VerdictState:
        assert VerdictState(state.value) is state


# --- Evidence --------------------------------------------------------------


def test_evidence_records_conflicting_sources() -> None:
    e = Evidence(
        elements=[0],
        rationale="票价冲突",
        source_values={"plan": "100", "provider:osm": "200"},
        provider_version="osm@2026-12-01",
    )
    assert len(e.source_values) == 2
    assert e.source_values["plan"] == "100"
    assert e.source_values["provider:osm"] == "200"
    assert e.elements == [0]
    assert e.provider_version == "osm@2026-12-01"


def test_evidence_provider_version_is_optional() -> None:
    e = Evidence(rationale="纯内核判定")
    assert e.provider_version is None
    assert e.elements == []
    assert e.source_values == {}


def test_evidence_requires_a_rationale() -> None:
    with pytest.raises(ValidationError):
        Evidence()  # type: ignore[call-arg]


def test_evidence_elements_are_integer_activity_indices() -> None:
    with pytest.raises(ValidationError):
        Evidence(rationale="x", elements=["鼓浪屿"])  # type: ignore[list-item]


def test_evidence_instances_are_independent() -> None:
    a = Evidence(rationale="a")
    b = Evidence(rationale="b")
    a.elements.append(1)
    a.source_values["plan"] = "1"
    assert b.elements == []
    assert b.source_values == {}


# --- Verdict ---------------------------------------------------------------


def test_verdict_carries_constraint_id_state_and_evidence() -> None:
    v = Verdict(
        constraint_id="budget_total",
        state=VerdictState.VIOLATED,
        evidence=Evidence(rationale="超预算", elements=[0, 1]),
    )
    assert v.constraint_id == "budget_total"
    assert v.state is VerdictState.VIOLATED
    assert v.evidence.elements == [0, 1]


def test_verdict_accepts_positional_arguments() -> None:
    v = Verdict("u", VerdictState.SATISFIED, Evidence(rationale="ok"))
    assert v.constraint_id == "u"
    assert v.state is VerdictState.SATISFIED


def test_verdict_state_accepts_the_plain_string_form() -> None:
    v = Verdict(
        constraint_id="c", state="ERROR", evidence=Evidence(rationale="boom")
    )
    assert v.state is VerdictState.ERROR


def test_verdict_rejects_an_unknown_state() -> None:
    with pytest.raises(ValidationError):
        Verdict(
            constraint_id="c", state="MAYBE", evidence=Evidence(rationale="r")
        )


def test_verdict_rejects_empty_constraint_id() -> None:
    with pytest.raises(ValidationError):
        Verdict(
            constraint_id="",
            state=VerdictState.SATISFIED,
            evidence=Evidence(rationale="r"),
        )


def test_verdict_json_round_trip_preserves_the_evidence_tuple() -> None:
    v = Verdict(
        constraint_id="transit_feasibility",
        state=VerdictState.VIOLATED,
        evidence=Evidence(
            elements=[0, 1],
            source_values={"plan": "20", "provider:routing": "50"},
            rationale="plan 自述 20 分钟，provider 给出 50 分钟",
            provider_version="osrm@2026-12-01",
        ),
    )
    assert Verdict.model_validate_json(v.model_dump_json()) == v
    assert json.loads(v.model_dump_json())["state"] == "VIOLATED"


# --- Report ----------------------------------------------------------------


def test_report_carries_semantics_version() -> None:
    r = Report(
        plan_id="p1",
        verdicts=[],
        semantics_version="semantics-v1",
        ruleset_sha256="0" * 64,
    )
    assert r.semantics_version == "semantics-v1"
    assert r.verdicts == []
    assert r.ruleset_sha256 == "0" * 64


def test_semantics_version_constant_is_semantics_v1_1() -> None:
    # v1.1 = v1 plus element_states and the scope contract. Pinned so that a
    # change to the semantics cannot ship without a deliberate edit here.
    assert SEMANTICS_VERSION == "semantics-v1.1"


def test_report_defaults_to_the_module_semantics_version() -> None:
    r = Report(plan_id="p1")
    assert r.semantics_version == SEMANTICS_VERSION
    assert r.verdicts == []
    assert r.ruleset_sha256 == ""


def test_report_json_round_trip() -> None:
    r = Report(
        plan_id="p1",
        verdicts=[
            Verdict(
                constraint_id="budget_total",
                state=VerdictState.UNDECIDABLE,
                evidence=Evidence(
                    rationale="两项 cost 缺失", source_values={"鼓浪屿": "<missing>"}
                ),
            )
        ],
        ruleset_sha256="f" * 64,
    )
    assert Report.model_validate_json(r.model_dump_json()) == r


# --- Module hygiene --------------------------------------------------------


def test_verdict_module_does_not_import_models() -> None:
    # Evidence.elements uses integer activity indices precisely so that the
    # verdict layer stays independent of models.py.
    source = pathlib.Path(
        __import__("tripverify.verdict", fromlist=["__file__"]).__file__
    ).read_text(encoding="utf-8")
    imported: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module or "")
    assert not any("models" in name for name in imported), imported
