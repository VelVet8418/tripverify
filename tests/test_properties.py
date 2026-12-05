"""Property-based tests for the verification kernel.

Four properties, each targeting a failure mode that example-based tests are
structurally bad at catching:

1. **Soundness on feasible input** — a plan built to satisfy the constraints
   must never be judged ``VIOLATED``. The generator is constructive
   (see :mod:`tests.strategies`), so this is a genuine check of the checkers
   and not a tautology closed over ``verify_all``.
2. **Determinism** — the kernel claims "same input, same version, same
   output". Running the same plan twice must produce byte-identical verdicts,
   evidence included.
3. **Total fault isolation** — no checker, and no provider a checker pulls
   from, may let an exception escape ``verify_all``; every outcome must be one
   of the five states.
4. **UNDECIDABLE is never silently folded** — the aggregation must keep
   ``UNDECIDABLE`` observable from the outside: the strict and lenient
   conventions differ *if and only if* at least one verdict was
   ``UNDECIDABLE``.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Final

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tests.strategies import any_plan, feasible_plan, provider_sets
from tripverify.aggregate import aggregate
from tripverify.constraints.base import (
    Constraint,
    default_constraints,
    verify_all,
)
from tripverify.constraints.structural import RequiredPOI
from tripverify.models import Plan
from tripverify.providers import Provider
from tripverify.verdict import Report, Verdict, VerdictState

_SETTINGS = settings(
    max_examples=200,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

#: Entry-point discovery costs ~80 ms per call, which at 200 examples per
#: property would dominate the suite runtime. The registry is immutable within
#: a process, so it is resolved once and the resulting instances are passed to
#: ``verify_all`` explicitly. ``test_registry_default_path_agrees`` pins that
#: this list really is what ``constraints=None`` resolves to.
_CONSTRAINTS: Final[list[Constraint]] = default_constraints()


def _same(a: float, b: float) -> bool:
    """Equality that treats ``NaN`` as equal to ``NaN``.

    Both conventions are ``NaN`` exactly when their shared denominator is
    empty, and ``nan != nan`` would otherwise report a spurious difference.
    """
    return (math.isnan(a) and math.isnan(b)) or a == b


def _report(verdicts: list[Verdict]) -> Report:
    return Report(plan_id="property", verdicts=verdicts)


# ---------------------------------------------------------------------------
# Property 1: constructively feasible plans are never VIOLATED
# ---------------------------------------------------------------------------


@_SETTINGS
@given(plan=feasible_plan())
def test_constructively_feasible_plan_never_violated(plan: Plan) -> None:
    for verdict in verify_all(plan, {}, _CONSTRAINTS):
        assert verdict.state is not VerdictState.VIOLATED, (
            f"{verdict.constraint_id} violated a plan that was built to "
            f"satisfy it: {verdict.evidence.rationale}"
        )


@_SETTINGS
@given(plan=feasible_plan())
def test_feasible_plan_never_violated_with_routing_data(plan: Plan) -> None:
    """Same property with travel times available.

    The generator emits activities in chronological order and declares no
    ``transport_minutes``, so a provider reporting instant transfers can
    neither exhaust a gap nor contradict the plan.
    """
    from tests.strategies import FixedMinutesProvider

    providers: dict[str, Provider] = {"routing": FixedMinutesProvider(0)}
    for verdict in verify_all(plan, providers, _CONSTRAINTS):
        assert verdict.state is not VerdictState.VIOLATED, (
            f"{verdict.constraint_id}: {verdict.evidence.rationale}"
        )


@_SETTINGS
@given(plan=feasible_plan())
def test_feasible_plan_satisfies_required_pois_it_contains(plan: Plan) -> None:
    """POIs the plan actually lists cannot be reported as missing."""
    names = sorted({a.poi_name for a in plan.activities})
    if not names:
        return
    verdict = RequiredPOI(names).check(plan, {})
    assert verdict.state is VerdictState.SATISFIED


# ---------------------------------------------------------------------------
# Property 2: verification is deterministic
# ---------------------------------------------------------------------------


@_SETTINGS
@given(plan=any_plan(), providers=provider_sets())
def test_verification_is_deterministic(
    plan: Plan, providers: dict[str, Provider]
) -> None:
    first = verify_all(plan, providers, _CONSTRAINTS)
    second = verify_all(plan, providers, _CONSTRAINTS)
    assert first == second
    # Evidence, not merely the states, must be reproducible: a report is only
    # auditable if its justification is stable too.
    assert [v.model_dump() for v in first] == [v.model_dump() for v in second]


@_SETTINGS
@given(plan=any_plan())
def test_determinism_is_independent_of_constraint_ordering(
    plan: Plan,
) -> None:
    """Each constraint's verdict depends on the plan alone, not on its peers."""
    forward = {v.constraint_id: v for v in verify_all(plan, {}, _CONSTRAINTS)}
    backward = {
        v.constraint_id: v
        for v in verify_all(plan, {}, list(reversed(_CONSTRAINTS)))
    }
    assert forward == backward


# ---------------------------------------------------------------------------
# Property 3: no checker ever raises; every state is a legal VerdictState
# ---------------------------------------------------------------------------


@_SETTINGS
@given(plan=any_plan(), providers=provider_sets())
def test_no_checker_ever_raises(
    plan: Plan, providers: dict[str, Provider]
) -> None:
    verdicts = verify_all(plan, providers, _CONSTRAINTS)
    assert len(verdicts) == len(_CONSTRAINTS)
    for verdict in verdicts:
        assert isinstance(verdict.state, VerdictState)
        assert verdict.state in set(VerdictState)
        assert verdict.constraint_id
        assert verdict.evidence.rationale


@_SETTINGS
@given(plan=any_plan())
def test_broken_provider_becomes_error_never_undecidable(plan: Plan) -> None:
    """A crash must not be laundered into "missing data"."""
    from tests.strategies import AngryProvider

    providers: dict[str, Provider] = {"routing": AngryProvider()}
    transit = [
        v
        for v in verify_all(plan, providers, _CONSTRAINTS)
        if v.constraint_id == "transit_feasibility"
    ]
    assert len(transit) == 1
    state = transit[0].state
    # Fewer than two activities short-circuits before the provider is ever
    # consulted; otherwise the exception must surface as ERROR.
    if len(plan.activities) >= 2:
        assert state is VerdictState.ERROR
    else:
        assert state is VerdictState.NOT_APPLICABLE


# ---------------------------------------------------------------------------
# Property 4: UNDECIDABLE survives aggregation
# ---------------------------------------------------------------------------


@_SETTINGS
@given(plan=any_plan(), providers=provider_sets())
def test_undecidable_never_silently_folded(
    plan: Plan, providers: dict[str, Provider]
) -> None:
    verdicts = verify_all(plan, providers, _CONSTRAINTS)
    counts = Counter(v.state for v in verdicts)
    undecidable = counts[VerdictState.UNDECIDABLE]
    agg = aggregate(_report(verdicts))

    # The existence of UNDECIDABLE is recoverable from the three conventions
    # alone: strict charges it as a failure and lenient credits it as a pass,
    # so the two can only coincide when there is none to charge or credit.
    conventions_agree = _same(agg.strict, agg.lenient)
    assert conventions_agree == (undecidable == 0), (
        f"strict={agg.strict} lenient={agg.lenient} "
        f"undecidable={undecidable} states={dict(counts)}"
    )

    # And its *quantity* is recoverable, not just its existence.
    judged = (
        counts[VerdictState.SATISFIED]
        + counts[VerdictState.VIOLATED]
        + undecidable
    )
    if judged:
        assert agg.lenient - agg.strict == pytest.approx(undecidable / judged)


@_SETTINGS
@given(plan=any_plan(), providers=provider_sets())
def test_undecidable_is_never_counted_as_decided(
    plan: Plan, providers: dict[str, Provider]
) -> None:
    verdicts = verify_all(plan, providers, _CONSTRAINTS)
    counts = Counter(v.state for v in verdicts)
    agg = aggregate(_report(verdicts))

    applicable = sum(
        counts[s] for s in VerdictState if s is not VerdictState.NOT_APPLICABLE
    )
    decided = counts[VerdictState.SATISFIED] + counts[VerdictState.VIOLATED]
    if applicable == 0:
        assert math.isnan(agg.decidability_rate)
        assert math.isnan(agg.error_rate)
    else:
        assert agg.decidability_rate == decided / applicable
        assert agg.error_rate == counts[VerdictState.ERROR] / applicable
    # An all-UNDECIDABLE run must read as NaN, never as "everything failed".
    if decided == 0:
        assert math.isnan(agg.scoped)


@_SETTINGS
@given(
    states=st.lists(st.sampled_from(list(VerdictState)), min_size=0, max_size=12)
)
def test_fold_property_holds_for_arbitrary_state_multisets(
    states: list[VerdictState],
) -> None:
    """The same invariant, decoupled from any particular checker.

    Property 4 above can only exercise the state combinations the four
    registered constraints happen to produce; this drives ``aggregate``
    directly so that the non-folding invariant is pinned for every multiset.
    """
    from tripverify.verdict import Evidence

    verdicts = [
        Verdict(
            constraint_id=f"c{i}",
            state=state,
            evidence=Evidence(rationale="synthetic"),
        )
        for i, state in enumerate(states)
    ]
    agg = aggregate(_report(verdicts))
    undecidable = sum(1 for s in states if s is VerdictState.UNDECIDABLE)
    assert _same(agg.strict, agg.lenient) == (undecidable == 0)


# ---------------------------------------------------------------------------
# the cached constraint list must be the registry's own answer
# ---------------------------------------------------------------------------


@settings(max_examples=15, deadline=None)
@given(plan=feasible_plan())
def test_registry_default_path_agrees_with_cached_constraints(
    plan: Plan,
) -> None:
    """``constraints=None`` must resolve to exactly the cached instances.

    The properties above pass ``_CONSTRAINTS`` explicitly for speed; this test
    keeps the shortcut honest by exercising the entry-point discovery path on
    a handful of examples and comparing verdicts.
    """
    assert verify_all(plan, {}) == verify_all(plan, {}, _CONSTRAINTS)
