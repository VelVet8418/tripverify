"""Registry caching: the entry point scan must not be repeated per call.

Discovery costs roughly 80 ms. A caller that verifies in a loop -- which is
exactly what verifier-guided generation does -- would otherwise spend more
time locating the checkers than running them.
"""

from __future__ import annotations

import time

from tripverify.constraints import base
from tripverify.constraints.base import (
    clear_registry_cache,
    default_constraints,
    registry,
)


def setup_function() -> None:
    clear_registry_cache()


def teardown_function() -> None:
    clear_registry_cache()


def test_second_registry_call_does_not_rescan(monkeypatch) -> None:
    calls = []
    real = base._discover

    def counting() -> dict:
        calls.append(1)
        return real()

    monkeypatch.setattr(base, "_discover", counting)

    registry()
    registry()
    registry()

    assert len(calls) == 1


def test_clear_registry_cache_forces_rescan(monkeypatch) -> None:
    calls = []
    real = base._discover

    def counting() -> dict:
        calls.append(1)
        return real()

    monkeypatch.setattr(base, "_discover", counting)

    registry()
    clear_registry_cache()
    registry()

    assert len(calls) == 2


def test_mutating_returned_dict_does_not_poison_cache() -> None:
    first = registry()
    assert first, "expected the packaged constraints to be discoverable"
    first.clear()
    first["bogus"] = int  # type: ignore[assignment]

    second = registry()
    assert "bogus" not in second
    assert second, "cache was poisoned by a caller mutating its result"


def test_cached_registry_is_materially_faster() -> None:
    clear_registry_cache()
    t0 = time.perf_counter()
    registry()
    cold = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(50):
        registry()
    warm_each = (time.perf_counter() - t1) / 50

    # A warm call copies a five-entry dict; it must be far below the cold
    # scan. The ratio is generous so that a fast machine cannot make the
    # assertion flaky, while still failing loudly if caching regresses.
    assert warm_each < cold / 10


def test_default_constraints_still_returns_usable_instances() -> None:
    instances = default_constraints()
    assert instances
    ids = {c.constraint_id for c in instances}
    assert "budget_total" in ids
    assert "temporal_consistency" in ids
