"""Tests for the constraint framework and its ERROR isolation guarantee.

The single most important property proved here: an exception escaping a
checker (or a provider the checker pulls from) becomes ``ERROR`` and **never**
``UNDECIDABLE``. Conflating the two is the core defect this project exists to
fix: ``UNDECIDABLE`` means "the data could not answer the question",
``ERROR`` means "the run broke". Folding the latter into the former hides bugs
inside a legitimate-looking state that is excluded from the scoped pass rate.
"""

from __future__ import annotations

from typing import Any, Mapping

import pytest

from tripverify.constraints import base as base_mod
from tripverify.constraints.base import (
    ENTRY_POINT_GROUP,
    Constraint,
    default_constraints,
    registry,
    run_constraint,
    verify_all,
)
from tripverify.models import Plan
from tripverify.providers import NoData, NoDataType, Provider, ProviderValue
from tripverify.verdict import Evidence, Verdict, VerdictState

EMPTY_PLAN = Plan(days=1, activities=[])


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


class Ok(Constraint):
    """A well-behaved checker."""

    constraint_id = "ok"

    def check(
        self, plan: Plan, providers: Mapping[str, Provider]
    ) -> Verdict:
        return Verdict(
            "ok", VerdictState.SATISFIED, Evidence(rationale="fine")
        )


class Boom(Constraint):
    constraint_id = "boom"

    def check(self, plan: Plan, providers: Mapping[str, Provider]) -> Verdict:
        raise ValueError("boom")


class Angry(Provider):
    version = "v0"

    def lookup(self, entity: str, field: str) -> ProviderValue | NoDataType:
        raise RuntimeError("down")


class UsesProvider(Constraint):
    constraint_id = "u"

    def check(self, plan: Plan, providers: Mapping[str, Provider]) -> Verdict:
        providers["angry"].lookup("x", "y")
        return Verdict("u", VerdictState.SATISFIED, Evidence(rationale="n/a"))


# --------------------------------------------------------------------------
# ERROR isolation
# --------------------------------------------------------------------------


def test_exception_in_checker_becomes_ERROR_not_UNDECIDABLE() -> None:
    v = run_constraint(Boom(), EMPTY_PLAN, {})
    assert v.state is VerdictState.ERROR
    assert v.state is not VerdictState.UNDECIDABLE
    assert "ValueError" in v.evidence.rationale


def test_error_rationale_carries_exception_message() -> None:
    v = run_constraint(Boom(), EMPTY_PLAN, {})
    assert "boom" in v.evidence.rationale
    assert v.evidence.source_values["exception_type"] == "ValueError"
    assert v.evidence.source_values["exception_message"] == "boom"


def test_error_verdict_keeps_the_constraint_id() -> None:
    assert run_constraint(Boom(), EMPTY_PLAN, {}).constraint_id == "boom"


def test_provider_exception_also_becomes_ERROR() -> None:
    v = run_constraint(UsesProvider(), EMPTY_PLAN, {"angry": Angry()})
    assert v.state is VerdictState.ERROR
    assert v.state is not VerdictState.UNDECIDABLE
    assert "RuntimeError" in v.evidence.rationale


def test_provider_returning_NoData_is_not_an_error() -> None:
    """NoData is data-level absence; only raising is a run-level fault."""

    class Polite(Provider):
        version = "v0"

        def lookup(self, entity: str, field: str) -> NoDataType:
            return NoData

    class Pull(Constraint):
        constraint_id = "pull"

        def check(
            self, plan: Plan, providers: Mapping[str, Provider]
        ) -> Verdict:
            assert providers["p"].lookup("x", "y") is NoData
            return Verdict(
                "pull", VerdictState.UNDECIDABLE, Evidence(rationale="no data")
            )

    v = run_constraint(Pull(), EMPTY_PLAN, {"p": Polite()})
    assert v.state is VerdictState.UNDECIDABLE


@pytest.mark.parametrize(
    "exc",
    [
        KeyboardInterrupt("interrupted"),
        SystemExit("exit"),
        TimeoutError("deadline exceeded"),
        MemoryError("oom"),
    ],
)
def test_base_exceptions_and_timeouts_are_isolated_too(
    exc: BaseException,
) -> None:
    class Explode(Constraint):
        constraint_id = "explode"

        def check(
            self, plan: Plan, providers: Mapping[str, Provider]
        ) -> Verdict:
            raise exc

    v = run_constraint(Explode(), EMPTY_PLAN, {})
    assert v.state is VerdictState.ERROR
    assert type(exc).__name__ in v.evidence.rationale


def test_checker_returning_a_non_verdict_becomes_ERROR() -> None:
    class Sloppy(Constraint):
        constraint_id = "sloppy"

        def check(self, plan: Plan, providers: Mapping[str, Provider]) -> Any:
            return "SATISFIED"

    v = run_constraint(Sloppy(), EMPTY_PLAN, {})
    assert v.state is VerdictState.ERROR
    assert "Verdict" in v.evidence.rationale


def test_checker_without_constraint_id_still_yields_a_valid_verdict() -> None:
    class Anonymous(Constraint):
        def check(self, plan: Plan, providers: Mapping[str, Provider]) -> Any:
            raise ValueError("nameless")

    v = run_constraint(Anonymous(), EMPTY_PLAN, {})
    assert v.state is VerdictState.ERROR
    assert v.constraint_id  # non-empty, Verdict requires min_length=1
    assert "Anonymous" in v.constraint_id


def test_exception_with_broken_str_is_still_isolated() -> None:
    class Nasty(Exception):
        def __str__(self) -> str:
            raise RuntimeError("even __str__ is broken")

    class Worse(Constraint):
        constraint_id = "worse"

        def check(
            self, plan: Plan, providers: Mapping[str, Provider]
        ) -> Verdict:
            raise Nasty()

    v = run_constraint(Worse(), EMPTY_PLAN, {})
    assert v.state is VerdictState.ERROR
    assert "Nasty" in v.evidence.rationale


# --------------------------------------------------------------------------
# pass-through
# --------------------------------------------------------------------------


def test_successful_check_passes_through_unchanged() -> None:
    expected = Verdict(
        "ok", VerdictState.SATISFIED, Evidence(elements=[0], rationale="fine")
    )

    class Fixed(Constraint):
        constraint_id = "ok"

        def check(
            self, plan: Plan, providers: Mapping[str, Provider]
        ) -> Verdict:
            return expected

    got = run_constraint(Fixed(), EMPTY_PLAN, {})
    assert got is expected


@pytest.mark.parametrize("state", list(VerdictState))
def test_every_state_passes_through_untouched(state: VerdictState) -> None:
    class Any_(Constraint):
        constraint_id = "any"

        def check(
            self, plan: Plan, providers: Mapping[str, Provider]
        ) -> Verdict:
            return Verdict("any", state, Evidence(rationale="x"))

    assert run_constraint(Any_(), EMPTY_PLAN, {}).state is state


def test_providers_default_to_an_empty_mapping() -> None:
    class NeedsMapping(Constraint):
        constraint_id = "nm"

        def check(
            self, plan: Plan, providers: Mapping[str, Provider]
        ) -> Verdict:
            assert providers == {}
            return Verdict("nm", VerdictState.SATISFIED, Evidence(rationale="x"))

    assert run_constraint(NeedsMapping(), EMPTY_PLAN).state is (
        VerdictState.SATISFIED
    )


# --------------------------------------------------------------------------
# verify_all
# --------------------------------------------------------------------------


def test_verify_all_continues_after_one_constraint_raises() -> None:
    constraints: list[Constraint] = [Ok(), Boom(), Ok()]
    verdicts = verify_all(EMPTY_PLAN, {}, constraints)
    assert len(verdicts) == 3
    assert [v.state for v in verdicts] == [
        VerdictState.SATISFIED,
        VerdictState.ERROR,
        VerdictState.SATISFIED,
    ]
    assert [v.constraint_id for v in verdicts] == ["ok", "boom", "ok"]


def test_verify_all_survives_every_constraint_raising() -> None:
    verdicts = verify_all(EMPTY_PLAN, {}, [Boom(), Boom()])
    assert [v.state for v in verdicts] == [
        VerdictState.ERROR,
        VerdictState.ERROR,
    ]


def test_verify_all_with_empty_constraint_list_returns_empty() -> None:
    assert verify_all(EMPTY_PLAN, {}, []) == []


def test_verify_all_defaults_to_the_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(base_mod, "registry", lambda: {"ok": Ok, "boom": Boom})
    verdicts = verify_all(EMPTY_PLAN, {})
    assert {v.constraint_id for v in verdicts} == {"ok", "boom"}


def test_verify_all_is_deterministic() -> None:
    constraints: list[Constraint] = [Ok(), Boom()]
    assert verify_all(EMPTY_PLAN, {}, constraints) == verify_all(
        EMPTY_PLAN, {}, constraints
    )


def test_verify_all_accepts_constraint_classes_as_well_as_instances() -> None:
    verdicts = verify_all(EMPTY_PLAN, {}, [Ok, Boom()])  # type: ignore[list-item]
    assert [v.state for v in verdicts] == [
        VerdictState.SATISFIED,
        VerdictState.ERROR,
    ]


def test_unconstructible_constraint_class_becomes_ERROR_not_a_crash() -> None:
    class NeedsArgs(Constraint):
        constraint_id = "needs_args"

        def __init__(self, required: str) -> None:
            self.required = required

        def check(
            self, plan: Plan, providers: Mapping[str, Provider]
        ) -> Verdict:
            return Verdict(
                "needs_args", VerdictState.SATISFIED, Evidence(rationale="x")
            )

    (verdict,) = verify_all(EMPTY_PLAN, {}, [NeedsArgs])  # type: ignore[list-item]
    assert verdict.state is VerdictState.ERROR
    assert verdict.constraint_id == "needs_args"


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------


class _FakeEP:
    def __init__(self, name: str, loader: Any) -> None:
        self.name = name
        self.group = ENTRY_POINT_GROUP
        self._loader = loader

    def load(self) -> Any:
        return self._loader()


@pytest.fixture(autouse=True)
def _isolate_registry_cache() -> Any:
    """Keep the cached entry point scan from leaking across tests.

    ``registry()`` memoises its scan so that callers verifying in a loop do
    not pay ~180 ms per call. Tests that substitute entry points therefore
    have to invalidate it on both sides: before, so a real scan cached by an
    earlier test is not mistaken for the patched one, and after, so the fake
    entry points do not outlive the test.
    """
    base_mod.clear_registry_cache()
    yield
    base_mod.clear_registry_cache()


def _patch_eps(monkeypatch: pytest.MonkeyPatch, eps: list[_FakeEP]) -> None:
    monkeypatch.setattr(
        base_mod, "entry_points", lambda group=None, **kw: list(eps)
    )
    base_mod.clear_registry_cache()


def test_registry_skips_entry_points_whose_module_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing() -> Any:
        raise ModuleNotFoundError("No module named 'tripverify.constraints.x'")

    _patch_eps(
        monkeypatch, [_FakeEP("ok", lambda: Ok), _FakeEP("gone", missing)]
    )
    assert registry() == {"ok": Ok}


def test_registry_skips_entry_points_that_raise_on_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def kaboom() -> Any:
        raise RuntimeError("import side effect blew up")

    _patch_eps(
        monkeypatch, [_FakeEP("bad", kaboom), _FakeEP("ok", lambda: Ok)]
    )
    assert registry() == {"ok": Ok}


def test_registry_skips_objects_that_are_not_constraints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_eps(
        monkeypatch,
        [_FakeEP("str", lambda: "not a constraint"), _FakeEP("ok", lambda: Ok)],
    )
    assert registry() == {"ok": Ok}


def test_registry_is_lazy_and_does_not_load_until_called(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def loader() -> Any:
        calls.append("loaded")
        return Ok

    _patch_eps(monkeypatch, [_FakeEP("ok", loader)])
    assert calls == []
    registry()
    assert calls == ["loaded"]


def test_registry_over_real_entry_points_never_raises() -> None:
    """The declared entry points point at modules written by parallel tasks.

    Whichever of them exist today, loading must not explode.
    """
    found = registry()
    assert isinstance(found, dict)
    for name, cls in found.items():
        assert isinstance(name, str) and name
        assert isinstance(cls, type) and issubclass(cls, Constraint)


def test_default_constraints_returns_instances(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(base_mod, "registry", lambda: {"ok": Ok})
    assert [type(c) for c in default_constraints()] == [Ok]


# --------------------------------------------------------------------------
# Constraint base class
# --------------------------------------------------------------------------


def test_constraint_cannot_be_instantiated_without_check() -> None:
    with pytest.raises(TypeError):
        Constraint()  # type: ignore[abstract]


def test_constraint_subclass_with_check_is_instantiable() -> None:
    assert isinstance(Ok(), Constraint)
