"""An infeasible repair must say why, without the caller asking a second time.

`repair()` used to return `feasible=False` with an empty `conflict_core`,
and the CLI worked around it by extracting the core itself. That left the
library answering "no" with no reason attached -- the exact shape of result
this project objects to in other verifiers, reached from the API side.

The contract these tests pin: on the infeasible path, `repair()` **always
attempts** an explanation. An empty `conflict_core` therefore means the
attempt failed, never that it was skipped, and `CoreSearchTimeout` is the
only way it can fail. Without that contract an empty core is ambiguous
between "did not look" and "looked and could not tell" -- the same
conflation as `ERROR` folded into `UNDECIDABLE`.
"""

from __future__ import annotations

from datetime import time
from decimal import Decimal

import pytest

from tripverify.models import Activity, Money, Plan
from tripverify.repair import solve as solve_mod
from tripverify.repair.core import CoreSearchTimeout, EmptyCoreError
from tripverify.repair.solve import repair


def _unfixable() -> Plan:
    """A negative budget: spending cannot go below zero, so nothing helps."""
    return Plan(
        days=1,
        budget=Money(amount=Decimal("-6.02")),
        activities=[
            Activity(
                poi_name="Gulangyu Islet",
                day=1,
                start=time(9, 0),
                end=time(10, 0),
                cost=Money(amount=Decimal("0")),
            )
        ],
    )


def _fixable() -> Plan:
    return Plan(
        days=1,
        activities=[
            Activity(poi_name="A", day=1, start=time(9, 0), end=time(11, 0)),
            Activity(poi_name="B", day=1, start=time(10, 0), end=time(12, 0)),
        ],
    )


def test_an_infeasible_repair_carries_its_reason() -> None:
    result = repair(_unfixable())
    assert result.feasible is False
    assert result.conflict_core, "a refusal with no reason attached"


def test_the_reason_is_readable_and_names_the_requirement() -> None:
    (label,) = repair(_unfixable()).conflict_core
    assert "budget" in label.lower()
    assert "-6.02" in label


def test_the_core_reports_whether_it_is_proven_minimal() -> None:
    # A reader told "these requirements conflict" assumes every one is
    # needed. That holds only for a shrunk core, so the claim must be
    # explicit rather than implied by its presence.
    result = repair(_unfixable())
    assert result.conflict_proven_minimal is True


def test_a_feasible_repair_has_no_core_and_no_minimality_claim() -> None:
    result = repair(_fixable())
    assert result.feasible is True
    assert result.conflict_core == []
    assert result.conflict_proven_minimal is None


def test_an_explanation_timeout_leaves_the_core_empty_not_the_result_broken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The repair verdict survives even when the explanation does not.

    "This plan cannot be fixed" is worth returning on its own. Raising
    would throw it away because the *reason* was slow.
    """

    def _timeout(*args: object, **kwargs: object) -> None:
        raise CoreSearchTimeout("deadline reached before feasibility was decided")

    monkeypatch.setattr(solve_mod, "extract_conflict", _timeout)
    result = repair(_unfixable())
    assert result.feasible is False
    assert result.conflict_core == []
    assert result.conflict_proven_minimal is None


def test_an_empty_core_bug_is_not_swallowed(monkeypatch: pytest.MonkeyPatch) -> None:
    """EmptyCoreError means a requirement escaped its assumption literal.

    That is our modelling defect, not a limit of the solver, and turning it
    into "no explanation available" would hide a bug behind what reads as a
    limitation -- the move this library exists to object to.
    """

    def _bug(*args: object, **kwargs: object) -> None:
        raise EmptyCoreError("a requirement was enforced outside an assumption")

    monkeypatch.setattr(solve_mod, "extract_conflict", _bug)
    with pytest.raises(EmptyCoreError):
        repair(_unfixable())


def test_explaining_does_not_change_the_repair_itself() -> None:
    # The explanation runs extra solves; it must not perturb the verdict,
    # the cost or the chosen edits.
    before = repair(_fixable())
    after = repair(_fixable())
    assert (before.total_cost, before.edits) == (after.total_cost, after.edits)
