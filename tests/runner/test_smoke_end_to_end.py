"""End-to-end smoke test: the whole runner against a fake gateway.

Every module has unit tests. None of them proves the pieces fit. This file
runs the real `run_batch` against a real `Ledger` on a real file, through a
real `OpenAICompatibleClient` over `httpx.MockTransport`, and checks the
things that only break at the seams:

* a gateway that 503s before succeeding still produces one usable record;
* a response wrapped in a markdown fence (what models actually return) ends
  up as a `Plan` the verifier accepts -- the runner's output being the
  verifier's input is the entire point of the pair;
* killing the batch and resuming reruns exactly the harness's failures and
  nothing else.

The last one is the expensive bug: a resume that silently drops items yields
a results table that looks fine and is wrong, and three days of API spend
produce a number nobody can trust.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from tripverify.constraints.base import verify_all
from tripverify.models import Plan
from tripverify.runner.clients import ModelSpec, OpenAICompatibleClient
from tripverify.runner.driver import RunConfig, run_batch
from tripverify.runner.ledger import Ledger
from tripverify.runner.outcome import Outcome
from tripverify.runner.scaffold import (
    MAX_OUTPUT_TOKENS,
    TEMPERATURE,
    Task,
    cache_key,
)

KEY_ENV = "TV_SMOKE_KEY"
FAKE_KEY = "sk-not-a-real-key-0000"

# A plan the verifier can actually judge: two activities that overlap, so
# temporal_consistency must come back VIOLATED rather than SATISFIED. A
# smoke test whose plan passes everything would not notice if the adapter
# dropped every field on the floor.
PLAN_BODY: dict[str, Any] = {
    "days": 1,
    "activities": [
        {
            "poi_name": "Gulangyu Islet",
            "day": 1,
            "start": "09:00",
            "end": "12:00",
            "cost": {"amount": "35", "currency": "CNY"},
        },
        {
            "poi_name": "Nanputuo Temple",
            "day": 1,
            "start": "11:00",
            "end": "13:00",
        },
    ],
}

# What a model really sends back: prose, a fenced block, more prose.
FENCED_RESPONSE = (
    "Here is a one-day itinerary for Xiamen:\n\n```json\n"
    + json.dumps(PLAN_BODY, ensure_ascii=False)
    + "\n```\n\nEnjoy your trip!"
)


def _spec() -> ModelSpec:
    return ModelSpec(
        model_id="fake-model",
        endpoint="https://gateway.invalid/v1/chat/completions",
        api_key_env=KEY_ENV,
        wire_model="fake-1",
    )


def _chat_payload(content: str) -> dict[str, Any]:
    return {
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": 128, "completion_tokens": 64},
    }


def _task(task_id: str = "smoke-1") -> Task:
    return Task(
        task_id=task_id,
        query="One day in Xiamen, under 300 CNY, must include Gulangyu.",
        candidates="Gulangyu Islet (35 CNY); Nanputuo Temple (free)",
        source_benchmark="smoke",
    )


def _client(
    handler: Callable[[httpx.Request], httpx.Response],
) -> OpenAICompatibleClient:
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OpenAICompatibleClient(_spec(), http)


@pytest.fixture(autouse=True)
def _key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(KEY_ENV, FAKE_KEY)


async def _no_sleep(_seconds: float) -> None:
    return None


async def test_fenced_response_becomes_a_plan_the_verifier_judges(
    tmp_path: Path,
) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=_chat_payload(FENCED_RESPONSE))

    led = Ledger(tmp_path / "smoke.jsonl")
    stats = await run_batch(
        [_task()], {"fake-model": _client(handler)}, led, RunConfig(k=1)
    )

    assert stats.by_outcome[Outcome.OK] == 1
    record = led.read_all()[0]
    assert record.plan_json is not None

    # The seam that matters: the runner's output is the verifier's input.
    plan = Plan.model_validate(record.plan_json)
    states = {v.constraint_id: v.state for v in verify_all(plan)}
    assert states["temporal_consistency"].value == "VIOLATED"

    # And the wire form really was scaffold-v1, not just unit-tested to be.
    body = json.loads(calls[0].content)
    assert body["temperature"] == TEMPERATURE
    assert body["max_tokens"] == MAX_OUTPUT_TOKENS
    assert len(body["messages"]) == 2
    assert "tools" not in body


async def test_gateway_503_then_success_yields_one_ok_record(
    tmp_path: Path,
) -> None:
    attempts = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] <= 2:
            return httpx.Response(503, text="upstream unavailable")
        return httpx.Response(200, json=_chat_payload(FENCED_RESPONSE))

    led = Ledger(tmp_path / "smoke.jsonl")
    stats = await run_batch(
        [_task()],
        {"fake-model": _client(handler)},
        led,
        RunConfig(k=1, max_transport_retries=5),
        sleep=_no_sleep,
    )

    assert attempts["n"] == 3
    assert stats.by_outcome[Outcome.OK] == 1
    assert len(led.read_all()) == 1, "retries must not each leave a record"


async def test_resume_reruns_only_the_transport_failures(tmp_path: Path) -> None:
    path = tmp_path / "smoke.jsonl"
    tasks = [_task("a"), _task("b"), _task("c")]

    # The rendered prompt carries no task id, so the fake gateway cannot
    # single out one task; it fails every other call instead. Which items
    # fail does not matter -- that resume reruns exactly those does.
    seen = {"n": 0}

    def every_other(_request: httpx.Request) -> httpx.Response:
        seen["n"] += 1
        if seen["n"] % 2 == 1:
            return httpx.Response(503, text="upstream unavailable")
        return httpx.Response(200, json=_chat_payload(FENCED_RESPONSE))

    led = Ledger(path)
    first = await run_batch(
        tasks,
        {"fake-model": _client(every_other)},
        led,
        # Zero *retries*, i.e. one attempt per item, so a 503 is recorded
        # rather than retried away. (`max_transport_retries=1` would mean
        # two attempts, and the fake gateway's alternating pattern would
        # then succeed on every item.)
        RunConfig(k=1, concurrency=1, max_transport_retries=0),
        sleep=_no_sleep,
    )
    failed = first.by_outcome[Outcome.TRANSPORT_FAIL]
    assert failed > 0, "the fake gateway was supposed to fail some calls"
    assert first.attempted == 3

    # Second run: a healthy gateway. Exactly the failures must rerun.
    def healthy(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_payload(FENCED_RESPONSE))

    second = await run_batch(
        tasks,
        {"fake-model": _client(healthy)},
        Ledger(path),
        RunConfig(k=1, concurrency=1),
        sleep=_no_sleep,
    )
    assert second.attempted == failed, (
        "resume must rerun the harness's failures and nothing else"
    )
    assert second.skipped == 3 - failed

    # Every task now has a usable record, and none was lost.
    done = Ledger(path).read_all()
    ok_keys = {r.cache_key for r in done if r.outcome is Outcome.OK}
    expected = {cache_key(t, "fake-model", 0) for t in tasks}
    assert ok_keys == expected, "an item dropped out of the experiment"
