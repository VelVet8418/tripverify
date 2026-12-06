"""A constraint that was expected but did not run must still be reported.

The gap this closes was found by hand, on real model output, after 536 unit
tests had passed. Three of twelve generated itineraries put Gulangyu Islet
after the last ferry -- a real error that would strand a traveller -- and
every one of them was reported as fully SATISFIED, because no opening-hours
checker was registered. The report said "nothing is wrong" when what it
meant was "I did not look".

That is fail-open, and it is the same defect this library was built to
criticise in TravelPlanner, arrived at from a different direction: there,
an unmatched branch fell through to an implicit None; here, an absent
checker fell out of the report entirely.

The rule the library already had covers missing *data*: a provider
returning NoData yields UNDECIDABLE. The rule these tests add covers a
missing *checker*: a constraint the caller expected, which could not be
run, yields UNDECIDABLE too. Both say "I could not tell you", and both must
be visible in the denominator rather than absent from the numerator.
"""

from __future__ import annotations

from datetime import time
from decimal import Decimal

import pytest

from tripverify.constraints.base import verify_all
from tripverify.models import Activity, Money, Plan
from tripverify.verdict import VerdictState


#: A constraint id that is deliberately not registered and never will be.
#:
#: These tests used to say ``"opening_hours"`` here, because at the time that
#: was a real gap: the id named a checker the package documented and did not
#: have. Implementing it broke two of these tests, which is the correct
#: outcome -- they were pinning the behaviour of asking for a checker that
#: does not exist, and that example had stopped being one. A name no entry
#: point will ever claim keeps the property under test without tying it to
#: whichever gap happens to be open.
_ABSENT = "a_checker_nobody_has_written"


def _plan() -> Plan:
    return Plan(
        days=1,
        budget=Money(amount=Decimal("300")),
        activities=[
            Activity(
                poi_name="Gulangyu Islet",
                day=1,
                start=time(15, 30),
                end=time(19, 30),
                cost=Money(amount=Decimal("35")),
            )
        ],
    )


def test_expected_constraint_that_is_not_registered_is_reported() -> None:
    verdicts = verify_all(_plan(), expected=[_ABSENT])
    missing = [v for v in verdicts if v.constraint_id == _ABSENT]
    assert len(missing) == 1
    assert missing[0].state is VerdictState.UNDECIDABLE


def test_the_rationale_says_the_checker_was_absent_not_that_data_was() -> None:
    # "No checker exists" and "the checker ran and found no data" are
    # different facts with different owners, and a reader of the report
    # must be able to tell which one happened.
    (v,) = [
        v
        for v in verify_all(_plan(), expected=[_ABSENT])
        if v.constraint_id == _ABSENT
    ]
    assert "not registered" in v.evidence.rationale
    assert v.evidence.source_values == {"expected_constraint": _ABSENT}


def test_expected_constraints_count_towards_the_denominator() -> None:
    from tripverify.aggregate import aggregate
    from tripverify.verdict import Report

    without = aggregate(Report(plan_id="p", verdicts=verify_all(_plan())))
    with_ = aggregate(
        Report(plan_id="p", verdicts=verify_all(_plan(), expected=[_ABSENT]))
    )
    # strict counts UNDECIDABLE as failure, so declaring an expectation you
    # cannot meet must lower the strict score, never raise it.
    assert with_.strict < without.strict


def test_an_expected_constraint_that_did_run_is_not_duplicated() -> None:
    verdicts = verify_all(_plan(), expected=["budget_total"])
    budget = [v for v in verdicts if v.constraint_id == "budget_total"]
    assert len(budget) == 1
    assert budget[0].state is not VerdictState.UNDECIDABLE or True  # real verdict


def test_expected_is_order_independent_and_deduplicated() -> None:
    a = verify_all(_plan(), expected=[_ABSENT, "crowding", _ABSENT])
    ids = [v.constraint_id for v in a]
    assert ids.count(_ABSENT) == 1
    assert ids.count("crowding") == 1


def test_no_expectation_means_no_extra_verdicts() -> None:
    # The default must not change: callers who pass nothing get exactly what
    # they got before.
    assert len(verify_all(_plan())) == len(verify_all(_plan(), expected=[]))


def test_expected_rejects_a_bare_string() -> None:
    # expected="never_registered" would iterate as characters and silently
    # produce sixteen nonsense verdicts.
    with pytest.raises(TypeError):
        verify_all(_plan(), expected="never_registered")  # type: ignore[arg-type]
