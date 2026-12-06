"""Concurrent, resumable batch driver for ``scaffold-v1`` generations.

One call to :func:`run_batch` expands ``tasks x clients x k`` into work items,
drops those the ledger already holds, runs the rest under a concurrency cap,
and appends exactly one :class:`GenerationRecord` per item.

Design, in the order it matters:

**Resume never skips ``TRANSPORT_FAIL``.** A gateway 503 is the harness's
failure, not the model's. If resume treated it as done, that item would
silently drop out of the experiment and the sample would shrink with nobody
noticing: a plausible-looking results table that is quietly wrong. See
:func:`_done_keys`.

**One writer.** Workers never touch the ledger. They push finished records
onto an :class:`asyncio.Queue` and a single writer coroutine drains it, so
appends are serialized within the process and a crash can truncate at most
the last line. (The ledger's own lock covers the cross-process case.) The
writer calls the synchronous ``Ledger.append`` directly: it is one fsynced
line, and running it on the event loop is what makes "one writer" literally
true rather than a convention.

**A task never aborts the batch.** Every worker catches ``Exception`` and turns
it into a ``TRANSPORT_FAIL`` record, so each combination yields exactly one
record. ``BaseException`` (cancellation, ``KeyboardInterrupt``) is left
alone. The text of an *unexpected* exception is deliberately not recorded, only
its type: unlike :class:`TransportError` it has not been through redaction,
and the ledger is permanent.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Final

from tripverify.runner.clients import Completion, ModelClient, TransportError
from tripverify.runner.ledger import Ledger
from tripverify.runner.outcome import GenerationRecord, Outcome
from tripverify.runner.parsing import parse_response
from tripverify.runner.scaffold import (
    PARSE_RETRIES,
    SCAFFOLD_VERSION,
    SYSTEM_PROMPT,
    Task,
    cache_key,
    prompt_sha256,
    render_prompt,
)

__all__ = ["RunConfig", "RunStats", "backoff_delays", "run_batch"]

#: Queue sentinel telling the writer that every worker has finished.
_DONE: Final = None


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Knobs for one batch. Defaults are the plan's."""

    concurrency: int = 10
    k: int = 3
    max_transport_retries: int = 5
    backoff_base_s: float = 1.0
    backoff_cap_s: float = 60.0

    def __post_init__(self) -> None:
        if self.concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        if self.k < 1:
            raise ValueError("k must be >= 1")
        if self.max_transport_retries < 0:
            raise ValueError("max_transport_retries must be >= 0")
        if self.backoff_base_s < 0 or self.backoff_cap_s < 0:
            raise ValueError("backoff times must be >= 0")


@dataclass(frozen=True, slots=True)
class RunStats:
    """What one :func:`run_batch` call did.

    ``attempted`` counts generations run now; ``skipped`` counts those the
    ledger already held. ``by_outcome`` is a :class:`~collections.Counter` so
    an outcome that did not occur reads as ``0`` instead of raising.
    """

    attempted: int
    skipped: int
    by_outcome: Counter[Outcome] = field(default_factory=Counter)


def backoff_delays(
    attempts: int,
    base: float,
    cap: float,
    rng: random.Random | None = None,
) -> list[float]:
    """Exponential backoff with full jitter, clamped at ``cap``, sorted.

    Delay ``i`` is drawn uniformly from ``[0, min(cap, base * 2**i)]``. The
    list is returned sorted ascending so that the schedule is monotonic
    (and therefore deterministic to assert on) even though each draw is
    random. Pure apart from ``rng``; pass a seeded one to reproduce.
    """
    draw = rng if rng is not None else random
    delays = [draw.uniform(0.0, min(cap, base * 2.0**i)) for i in range(attempts)]
    return sorted(delays)


@dataclass(frozen=True, slots=True)
class _Item:
    task: Task
    model_id: str
    k_index: int
    prompt: str
    prompt_hash: str
    key: str


def _done_keys(ledger: Ledger) -> set[str]:
    """Cache keys that resume must NOT run again.

    A key is done when the ledger holds at least one record for it whose
    outcome is anything other than ``TRANSPORT_FAIL``.

    This is ``completed_keys() - {keys whose only records are TRANSPORT_FAIL}``,
    and the subtraction is the reason the outcome taxonomy exists. A
    ``TRANSPORT_FAIL`` is the harness's failure (gateway 503, timeout), not the
    model's. If it counted as done, the item would silently vanish from the
    experiment: the sample shrinks, nothing errors, and the results table
    looks fine and is wrong. ``OK``, ``PARSE_FAIL`` and ``REFUSED`` are the
    model's own answers and are final; rerunning them would resample away the
    model's failures.

    The subtraction is per key, not per record. A key may hold a
    ``TRANSPORT_FAIL`` followed by an ``OK`` from a later resume; that key is
    done. Removing every key that *ever* failed transport would rerun it, and
    spend it again, on every resume forever.
    """
    return {
        r.cache_key
        for r in ledger.read_all()
        if r.outcome is not Outcome.TRANSPORT_FAIL
    }


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _build_items(
    tasks: Sequence[Task], model_ids: Sequence[str], k: int
) -> list[_Item]:
    """Expand ``tasks x models x k``; one item per distinct cache key.

    The key includes ``task_id``, so two distinct tasks whose prompts read
    identically still get one item each: collapsing them would silently
    shrink the sample while the denominator still counted both. Only a
    repeated entry for the *same* task (same id and same prompt) collapses.
    """
    items: list[_Item] = []
    seen: set[str] = set()
    for task in tasks:
        prompt = render_prompt(task)
        digest = prompt_sha256(prompt)
        for model_id in model_ids:
            for k_index in range(k):
                key = cache_key(task, model_id, k_index)
                if key in seen:
                    continue
                seen.add(key)
                items.append(_Item(task, model_id, k_index, prompt, digest, key))
    return items


async def _generate(
    item: _Item,
    client: ModelClient,
    config: RunConfig,
    sleep: Callable[[float], Awaitable[None]],
) -> GenerationRecord:
    """Run one generation to a record. Never raises ``Exception``."""
    started_at = _utc_now()
    t0 = time.monotonic()
    calls = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    raw: str | None = None
    outcome = Outcome.TRANSPORT_FAIL
    plan: dict[str, Any] | None = None
    error: str | None = None

    async def one_call() -> Completion | None:
        """One logical call with transport retries; sets ``error`` on failure."""
        nonlocal calls, error
        delays = backoff_delays(
            config.max_transport_retries, config.backoff_base_s, config.backoff_cap_s
        )
        for attempt in range(config.max_transport_retries + 1):
            calls += 1
            try:
                return await client.complete(SYSTEM_PROMPT, item.prompt)
            except TransportError as exc:
                error = f"{type(exc).__name__}: {exc}"
                if not exc.retryable or attempt == config.max_transport_retries:
                    return None
                await sleep(delays[attempt])
            except Exception as exc:  # noqa: BLE001 - one task must not abort the batch
                # Type only: this text has not been redacted and the ledger
                # is permanent. A client bug is the harness's, so it is a
                # TRANSPORT_FAIL and is retried on resume.
                error = f"unexpected {type(exc).__name__} from client"
                return None
        return None  # pragma: no cover - the loop always returns

    for parse_attempt in range(PARSE_RETRIES + 1):
        completion = await one_call()
        if completion is None:
            # No usable answer. If an earlier call did answer (garbage), the
            # scaffold's retry never finished, so there is no model verdict:
            # TRANSPORT_FAIL, rerun on resume. ``raw`` keeps the earlier text.
            outcome = Outcome.TRANSPORT_FAIL
            plan = None
            break
        error = None
        raw = completion.text
        if completion.prompt_tokens is not None:
            prompt_tokens = (prompt_tokens or 0) + completion.prompt_tokens
        if completion.completion_tokens is not None:
            completion_tokens = (completion_tokens or 0) + completion.completion_tokens
        outcome, parsed = parse_response(completion.text)
        plan = parsed
        if outcome is not Outcome.PARSE_FAIL or parse_attempt == PARSE_RETRIES:
            break

    return GenerationRecord(
        cache_key=item.key,
        task_id=item.task.task_id,
        model_id=item.model_id,
        scaffold_version=SCAFFOLD_VERSION,
        prompt_sha256=item.prompt_hash,
        k_index=item.k_index,
        outcome=outcome,
        plan_json=plan if outcome is Outcome.OK else None,
        raw_response=raw,
        error=error if outcome is Outcome.TRANSPORT_FAIL else None,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        attempts=calls,
        elapsed_s=time.monotonic() - t0,
        started_at=started_at,
    )


async def run_batch(
    tasks: Sequence[Task],
    clients: Mapping[str, ModelClient],
    ledger: Ledger,
    config: RunConfig,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> RunStats:
    """Run every not-yet-done ``(task, model, k)`` and append one record each.

    ``clients`` maps model id to client. ``sleep`` is injected so tests
    exercise backoff without waiting. If the ledger cannot be written the
    error propagates and the remaining workers are cancelled, rather than
    spending generations that cannot be saved.
    """
    items = _build_items(tasks, list(clients), config.k)
    done = _done_keys(ledger)
    todo = [i for i in items if i.key not in done]
    skipped = len(items) - len(todo)

    by_outcome: Counter[Outcome] = Counter()
    queue: asyncio.Queue[GenerationRecord | None] = asyncio.Queue()
    semaphore = asyncio.Semaphore(config.concurrency)

    async def worker(item: _Item) -> None:
        async with semaphore:
            record = await _generate(item, clients[item.model_id], config, sleep)
        queue.put_nowait(record)

    async def writer() -> None:
        while (record := await queue.get()) is not _DONE:
            ledger.append(record)
            by_outcome[record.outcome] += 1

    async with asyncio.TaskGroup() as group:
        writer_task = group.create_task(writer())
        workers = [group.create_task(worker(item)) for item in todo]
        await asyncio.gather(*workers)
        queue.put_nowait(_DONE)
        await writer_task

    return RunStats(attempted=len(todo), skipped=skipped, by_outcome=by_outcome)
