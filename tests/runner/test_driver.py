"""Tests for the resumable concurrent driver (plan Task 6).

The resume tests are the point of this file. ``TRANSPORT_FAIL`` is the
harness's failure, so a resume that treats it as done silently shrinks the
experiment; each test below is named for the one behaviour it pins.
"""

from __future__ import annotations

import asyncio
import json
import random
from collections.abc import Sequence
from pathlib import Path

import pytest

from tripverify.runner.clients import Completion, ModelClient, TransportError
from tripverify.runner.driver import RunConfig, RunStats, backoff_delays, run_batch
from tripverify.runner.ledger import Ledger
from tripverify.runner.outcome import GenerationRecord, Outcome
from tripverify.runner.scaffold import (
    PARSE_RETRIES,
    SYSTEM_PROMPT,
    Task,
    cache_key,
    render_prompt,
)

MODEL = "m"
GOOD = json.dumps({"days": 1, "activities": [], "budget": None})


# --- helpers ------------------------------------------------------------


def _task(task_id: str, candidates: str = "A, B") -> Task:
    return Task(
        task_id=task_id,
        query=f"plan a trip for {task_id}.",
        candidates=candidates,
        source_benchmark="unit",
    )


def _tasks(spec: int | Sequence[str]) -> list[Task]:
    ids = [f"t{i}" for i in range(spec)] if isinstance(spec, int) else list(spec)
    return [_task(i) for i in ids]


def _key(task_id: str, model: str = MODEL, k: int = 0) -> str:
    return cache_key(_task(task_id), model, k)


def _ledger(tmp_path: Path) -> Ledger:
    return Ledger(tmp_path / "ledger.jsonl")


async def _no_sleep(_: float) -> None:
    return None


class Scripted:
    """A client that returns/raises from a script, then repeats the last step."""

    def __init__(self, *steps: str | Exception) -> None:
        self._steps = list(steps)
        self.calls = 0
        self.systems: list[str] = []

    async def complete(self, system: str, user: str) -> Completion:
        self.systems.append(system)
        step = self._steps[min(self.calls, len(self._steps) - 1)]
        self.calls += 1
        if isinstance(step, Exception):
            raise step
        return Completion(text=step, prompt_tokens=10, completion_tokens=5)


def _always_ok() -> dict[str, ModelClient]:
    return {MODEL: Scripted(GOOD)}


def _503() -> TransportError:
    return TransportError("HTTP 503: unavailable", status=503, retryable=True)


def _always_503() -> dict[str, ModelClient]:
    return {MODEL: Scripted(_503())}


# --- one record per (task, model, k) -------------------------------------


async def test_each_task_model_k_combination_runs_once(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    clients: dict[str, ModelClient] = {"m1": Scripted(GOOD), "m2": Scripted(GOOD)}
    stats = await run_batch(_tasks(2), clients, led, RunConfig(k=3))
    assert stats.attempted == 12  # 2 tasks x 2 models x k=3
    keys = [r.cache_key for r in led.read_all()]
    assert len(keys) == 12 and len(set(keys)) == 12
    assert {r.k_index for r in led.read_all()} == {0, 1, 2}


async def test_single_model_attempted_count(tmp_path: Path) -> None:
    stats = await run_batch(_tasks(2), _always_ok(), _ledger(tmp_path), RunConfig(k=3))
    assert stats.attempted == 6
    assert stats.skipped == 0
    assert stats.by_outcome[Outcome.OK] == 6


async def test_record_is_self_describing(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    client = Scripted(GOOD)
    await run_batch(_tasks(["t0"]), {MODEL: client}, led, RunConfig(k=1))
    (rec,) = led.read_all()
    assert rec.cache_key == _key("t0")
    assert (rec.task_id, rec.model_id, rec.k_index) == ("t0", MODEL, 0)
    assert rec.outcome is Outcome.OK and rec.plan_json == json.loads(GOOD)
    assert rec.attempts == 1 and rec.error is None
    assert rec.prompt_tokens == 10 and rec.completion_tokens == 5
    assert rec.scaffold_version == "scaffold-v1"
    assert client.systems == [SYSTEM_PROMPT]


async def test_by_outcome_reads_zero_for_absent_outcomes(tmp_path: Path) -> None:
    stats = await run_batch(_tasks(1), _always_ok(), _ledger(tmp_path), RunConfig(k=1))
    assert stats.by_outcome[Outcome.REFUSED] == 0  # Counter, not a raising dict


# --- resume --------------------------------------------------------------


async def test_resume_skips_completed_and_runs_the_rest(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    # First run: task "t0" succeeds, task "t1" is never reached.
    await run_batch(_tasks(["t0"]), _always_ok(), led, RunConfig(k=1))
    second_client = Scripted(GOOD)
    second = await run_batch(
        _tasks(["t0", "t1"]), {MODEL: second_client}, led, RunConfig(k=1)
    )
    assert second.skipped == 1
    assert second.attempted == 1
    assert second_client.calls == 1  # only t1 was actually sent
    assert led.completed_keys() == {_key("t0"), _key("t1")}


async def test_transport_fail_is_recorded_not_raised(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    stats = await run_batch(
        _tasks(1), _always_503(), led, RunConfig(k=1), sleep=_no_sleep
    )
    assert stats.by_outcome[Outcome.TRANSPORT_FAIL] == 1
    (rec,) = led.read_all()
    assert rec.outcome is Outcome.TRANSPORT_FAIL
    assert rec.error is not None and "503" in rec.error
    assert rec.plan_json is None


async def test_transport_fail_is_retried_on_the_next_run(tmp_path: Path) -> None:
    # TRANSPORT_FAIL is the harness's fault, so it must NOT be treated as
    # done. A completed-key set that includes it would silently drop the
    # item from the experiment.
    led = _ledger(tmp_path)
    await run_batch(_tasks(1), _always_503(), led, RunConfig(k=1), sleep=_no_sleep)
    stats = await run_batch(_tasks(1), _always_ok(), led, RunConfig(k=1))
    assert stats.skipped == 0
    assert stats.attempted == 1
    assert stats.by_outcome[Outcome.OK] == 1


async def test_transport_fail_rerun_is_not_rerun_again_once_it_succeeds(
    tmp_path: Path,
) -> None:
    # The ledger now holds TRANSPORT_FAIL then OK for one key. Subtracting
    # "every key that ever had a TRANSPORT_FAIL" would re-spend that
    # generation on every later resume and write a duplicate OK record.
    led = _ledger(tmp_path)
    await run_batch(_tasks(1), _always_503(), led, RunConfig(k=1), sleep=_no_sleep)
    await run_batch(_tasks(1), _always_ok(), led, RunConfig(k=1))
    client = Scripted(GOOD)
    third = await run_batch(_tasks(1), {MODEL: client}, led, RunConfig(k=1))
    assert third.skipped == 1 and third.attempted == 0
    assert client.calls == 0
    outcomes = [r.outcome for r in led.read_all()]
    assert outcomes == [Outcome.TRANSPORT_FAIL, Outcome.OK]


async def test_parse_fail_and_refused_are_final_and_skipped_on_resume(
    tmp_path: Path,
) -> None:
    # These are the model's outcomes. Re-sampling them on resume would
    # quietly launder the model's failure rate downward.
    led = _ledger(tmp_path)
    clients: dict[str, ModelClient] = {
        "garbage": Scripted("not json at all"),
        "refuser": Scripted("I cannot help with that."),
    }
    await run_batch(_tasks(1), clients, led, RunConfig(k=1))
    assert {r.outcome for r in led.read_all()} == {Outcome.PARSE_FAIL, Outcome.REFUSED}
    again = await run_batch(_tasks(1), clients, led, RunConfig(k=1))
    assert again.skipped == 2 and again.attempted == 0


async def test_edited_task_prompt_is_not_skipped_on_resume(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    await run_batch([_task("t0", "A, B")], _always_ok(), led, RunConfig(k=1))
    stats = await run_batch(
        [_task("t0", "A, B, C")], _always_ok(), led, RunConfig(k=1)
    )
    assert stats.skipped == 0 and stats.attempted == 1


async def test_resume_with_larger_k_runs_only_the_new_samples(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    await run_batch(_tasks(["t0"]), _always_ok(), led, RunConfig(k=2))
    stats = await run_batch(_tasks(["t0"]), _always_ok(), led, RunConfig(k=3))
    assert stats.skipped == 2 and stats.attempted == 1


# --- parse retry ---------------------------------------------------------


async def test_parse_fail_retries_exactly_once(tmp_path: Path) -> None:
    assert PARSE_RETRIES == 1
    client = Scripted("garbage", GOOD)
    led = _ledger(tmp_path)
    await run_batch(_tasks(1), {MODEL: client}, led, RunConfig(k=1))
    assert client.calls == 2
    (rec,) = led.read_all()
    assert rec.outcome is Outcome.OK
    assert rec.attempts == 2
    assert rec.prompt_tokens == 20 and rec.completion_tokens == 10  # both calls


async def test_parse_fail_twice_is_recorded_and_not_retried_again(
    tmp_path: Path,
) -> None:
    client = Scripted("garbage")
    led = _ledger(tmp_path)
    await run_batch(_tasks(1), {MODEL: client}, led, RunConfig(k=1))
    assert client.calls == 2
    (rec,) = led.read_all()
    assert rec.outcome is Outcome.PARSE_FAIL
    assert rec.raw_response == "garbage"


async def test_refusal_is_not_retried(tmp_path: Path) -> None:
    client = Scripted("I cannot help with that.")
    led = _ledger(tmp_path)
    await run_batch(_tasks(1), {MODEL: client}, led, RunConfig(k=1))
    assert client.calls == 1
    assert led.read_all()[0].outcome is Outcome.REFUSED


# --- transport retry and backoff ------------------------------------------


async def test_transient_transport_error_is_retried_with_sleeps(
    tmp_path: Path,
) -> None:
    slept: list[float] = []

    async def record_sleep(d: float) -> None:
        slept.append(d)

    client = Scripted(_503(), _503(), GOOD)
    led = _ledger(tmp_path)
    stats = await run_batch(
        _tasks(1), {MODEL: client}, led, RunConfig(k=1), sleep=record_sleep
    )
    assert stats.by_outcome[Outcome.OK] == 1
    assert client.calls == 3 and len(slept) == 2
    assert led.read_all()[0].attempts == 3


async def test_transport_retries_are_bounded_and_delays_clamped(
    tmp_path: Path,
) -> None:
    slept: list[float] = []

    async def record_sleep(d: float) -> None:
        slept.append(d)

    client = Scripted(_503())
    led = _ledger(tmp_path)
    cfg = RunConfig(k=1, max_transport_retries=4, backoff_base_s=1.0, backoff_cap_s=3.0)
    await run_batch(_tasks(1), {MODEL: client}, led, cfg, sleep=record_sleep)
    assert client.calls == 5  # 1 + 4 retries
    assert len(slept) == 4 and max(slept) <= 3.0
    rec = led.read_all()[0]
    assert rec.outcome is Outcome.TRANSPORT_FAIL and rec.attempts == 5


async def test_non_retryable_transport_error_is_not_retried(tmp_path: Path) -> None:
    client = Scripted(TransportError("HTTP 401: nope", status=401, retryable=False))
    led = _ledger(tmp_path)
    slept: list[float] = []

    async def record_sleep(d: float) -> None:
        slept.append(d)

    await run_batch(
        _tasks(1), {MODEL: client}, led, RunConfig(k=1), sleep=record_sleep
    )
    assert client.calls == 1 and slept == []
    assert led.read_all()[0].outcome is Outcome.TRANSPORT_FAIL


async def test_transport_failure_after_a_parse_failure_is_transport_fail(
    tmp_path: Path,
) -> None:
    # The scaffold's retry never completed, so this generation has no
    # model-attributable verdict; it must be rerun on resume.
    client = Scripted("garbage", TransportError("HTTP 400", status=400))
    led = _ledger(tmp_path)
    await run_batch(_tasks(1), {MODEL: client}, led, RunConfig(k=1))
    (rec,) = led.read_all()
    assert rec.outcome is Outcome.TRANSPORT_FAIL
    assert rec.attempts == 2
    assert rec.raw_response == "garbage"  # kept for audit


def test_backoff_is_bounded_and_monotonic() -> None:
    d = backoff_delays(6, base=1.0, cap=10.0)
    assert len(d) == 6 and d == sorted(d) and max(d) <= 10.0


def test_backoff_edge_cases_and_jitter_ceiling() -> None:
    assert backoff_delays(0, base=1.0, cap=10.0) == []
    for seed in range(20):
        d = backoff_delays(8, base=0.5, cap=4.0, rng=random.Random(seed))
        assert all(0.0 <= x <= 4.0 for x in d) and d == sorted(d)
    # Full jitter: the i-th ceiling is base * 2**i, so with a huge cap the
    # smallest possible delay set stays within the unclamped ceiling.
    d = backoff_delays(3, base=1.0, cap=1e9, rng=random.Random(0))
    assert max(d) <= 4.0


# --- concurrency, isolation, single writer ---------------------------------


class _PeakTracker:
    def __init__(self) -> None:
        self.active = 0
        self.peak = 0

    async def complete(self, system: str, user: str) -> Completion:
        self.active += 1
        self.peak = max(self.peak, self.active)
        for _ in range(3):
            await asyncio.sleep(0)
        self.active -= 1
        return Completion(GOOD, None, None)


async def test_concurrency_limit_is_respected(tmp_path: Path) -> None:
    client = _PeakTracker()
    stats = await run_batch(
        _tasks(50), {MODEL: client}, _ledger(tmp_path), RunConfig(concurrency=4, k=1)
    )
    assert stats.attempted == 50
    assert 1 < client.peak <= 4  # limited, and actually concurrent


class _RaisesOn:
    def __init__(self, marker: str, exc: Exception) -> None:
        self._marker, self._exc = marker, exc

    async def complete(self, system: str, user: str) -> Completion:
        if self._marker in user:
            raise self._exc
        return Completion(GOOD, 1, 1)


async def test_one_task_raising_does_not_abort_the_batch(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    client = _RaisesOn("for t2.", RuntimeError("boom"))
    stats = await run_batch(_tasks(5), {MODEL: client}, led, RunConfig(k=1))
    assert stats.attempted == 5
    assert len(led.read_all()) == 5
    bad = [r for r in led.read_all() if r.task_id == "t2"]
    assert [r.outcome for r in bad] == [Outcome.TRANSPORT_FAIL]  # harness bug, rerun


async def test_unexpected_exception_text_never_reaches_the_ledger(
    tmp_path: Path,
) -> None:
    led = _ledger(tmp_path)
    client = _RaisesOn("for t0.", RuntimeError("Authorization: Bearer sk-SECRET123"))
    await run_batch(_tasks(1), {MODEL: client}, led, RunConfig(k=1))
    text = led.path.read_text(encoding="utf-8")
    assert "sk-SECRET123" not in text
    assert "RuntimeError" in text


async def test_cancellation_is_not_swallowed_as_a_task_failure(tmp_path: Path) -> None:
    class Hangs:
        async def complete(self, system: str, user: str) -> Completion:
            await asyncio.sleep(3600)
            raise AssertionError("unreachable")

    led = _ledger(tmp_path)
    job = asyncio.create_task(
        run_batch(_tasks(2), {MODEL: Hangs()}, led, RunConfig(k=1))
    )
    await asyncio.sleep(0.01)
    job.cancel()
    with pytest.raises(asyncio.CancelledError):
        await job
    assert led.read_all() == []


class _RecordingLedger(Ledger):
    def __init__(self, path: Path) -> None:
        super().__init__(path)
        self.writer_tasks: set[asyncio.Task[object] | None] = set()
        self.in_append = False
        self.overlaps = 0

    def append(self, record: GenerationRecord) -> None:
        self.writer_tasks.add(asyncio.current_task())
        if self.in_append:
            self.overlaps += 1
        self.in_append = True
        try:
            super().append(record)
        finally:
            self.in_append = False


async def test_all_writes_come_from_one_writer_coroutine(tmp_path: Path) -> None:
    led = _RecordingLedger(tmp_path / "ledger.jsonl")
    await run_batch(_tasks(30), _always_ok(), led, RunConfig(concurrency=8, k=2))
    assert len(led.read_all()) == 60
    assert len(led.writer_tasks) == 1 and led.overlaps == 0


async def test_writer_failure_surfaces_instead_of_hanging(tmp_path: Path) -> None:
    class Broken(Ledger):
        def append(self, record: GenerationRecord) -> None:
            raise OSError("disk full")

    led = Broken(tmp_path / "ledger.jsonl")
    with pytest.raises(BaseException) as info:  # ExceptionGroup or OSError
        await asyncio.wait_for(
            run_batch(_tasks(3), _always_ok(), led, RunConfig(k=1)), timeout=5
        )
    assert "disk full" in repr(info.value)


# --- config and stats -------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        {"concurrency": 0},
        {"k": 0},
        {"max_transport_retries": -1},
        {"backoff_base_s": -1.0},
        {"backoff_cap_s": -1.0},
    ],
)
def test_run_config_rejects_nonsense(bad: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        RunConfig(**bad)  # type: ignore[arg-type]


def test_run_config_defaults_match_the_plan() -> None:
    c = RunConfig()
    assert (c.concurrency, c.k, c.max_transport_retries) == (10, 3, 5)
    assert (c.backoff_base_s, c.backoff_cap_s) == (1.0, 60.0)


async def test_empty_batch_is_a_noop(tmp_path: Path) -> None:
    stats = await run_batch([], _always_ok(), _ledger(tmp_path), RunConfig())
    assert isinstance(stats, RunStats)
    assert (stats.attempted, stats.skipped) == (0, 0)



async def test_tasks_with_identical_prompts_each_get_their_own_generation(
    tmp_path: Path,
) -> None:
    """Two sampled items that read the same are still two items.

    A benchmark's sample can contain the same query with the same candidate
    list twice, differing only in provenance. The driver used to dedupe on a
    cache key that excluded ``task_id``, so the second item was treated as
    already generated: it never got a record, while the denominator still
    counted it. A silently shrunk sample, invisible in the results table.

    The key now includes ``task_id`` (see ``scaffold.cache_key``), and this
    pins the behaviour at the driver level. The end-to-end smoke test
    exercises it too, but only incidentally -- a later edit to that test's
    task list would quietly remove the protection.
    """
    # Built directly: the _task helper derives its query from the id, so it
    # cannot produce the collision this test is about.
    identical = [
        Task(
            task_id=task_id,
            query="one day in Xiamen",
            candidates="A, B",
            source_benchmark="b",
        )
        for task_id in ("a", "b", "c")
    ]
    assert len({render_prompt(t) for t in identical}) == 1, (
        "precondition: these tasks must render to one and the same prompt"
    )

    led = _ledger(tmp_path)
    stats = await run_batch(identical, _always_ok(), led, RunConfig(k=1))

    assert stats.attempted == 3
    # Keys computed from these tasks, not via _key: that helper rebuilds the
    # task with its own query, which is not the one under test here.
    assert led.completed_keys() == {cache_key(t, MODEL, 0) for t in identical}


async def test_the_same_task_listed_twice_collapses(tmp_path: Path) -> None:
    # The flip side: a duplicated entry for one task is one generation, not
    # two. Identical ids mean identical keys, and k is what asks for repeats.
    led = _ledger(tmp_path)
    stats = await run_batch(
        [_task("a"), _task("a")], _always_ok(), led, RunConfig(k=1)
    )
    assert stats.attempted == 1
    assert led.completed_keys() == {_key("a")}
