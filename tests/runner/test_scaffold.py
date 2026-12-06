"""Tests for the frozen ``scaffold-v1`` protocol and the generation cache key."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from tripverify.models import Activity, Money, Plan
from tripverify.runner.scaffold import (
    MAX_OUTPUT_TOKENS,
    PARSE_RETRIES,
    PLAN_SCHEMA_TEXT,
    SCAFFOLD_VERSION,
    SYSTEM_PROMPT,
    TEMPERATURE,
    Task,
    cache_key,
    prompt_sha256,
    render_prompt,
)


def _task(**overrides: str) -> Task:
    fields = {
        "task_id": "t0",
        "query": "two days in Xiamen, budget 1500 CNY",
        "candidates": "Gulangyu Island (CNY 35); Nanputuo Temple (free)",
        "source_benchmark": "chinatravel",
    }
    fields.update(overrides)
    return Task(**fields)


def test_render_is_deterministic() -> None:
    t = _task()
    assert render_prompt(t) == render_prompt(t)


def test_rendered_prompt_contains_schema_and_query() -> None:
    out = render_prompt(_task(query="three days in Xiamen"))
    assert "three days in Xiamen" in out
    assert PLAN_SCHEMA_TEXT in out


def test_rendered_prompt_contains_candidates() -> None:
    # Single turn, no tools: everything the model needs must be in the prompt.
    out = render_prompt(_task(candidates="Zengcuoan Village (CNY 0)"))
    assert "Zengcuoan Village (CNY 0)" in out


def test_rendered_prompt_does_not_leak_benchmark_provenance() -> None:
    assert "chinatravel" not in render_prompt(_task())


def test_prompt_declares_no_tools() -> None:
    combined = (SYSTEM_PROMPT + render_prompt(_task())).lower()
    for marker in ("tool_calls", "function_call", "<tool", '"tools"'):
        assert marker not in combined


def test_frozen_constants() -> None:
    assert (SCAFFOLD_VERSION, TEMPERATURE, MAX_OUTPUT_TOKENS, PARSE_RETRIES) == (
        "scaffold-v1",
        0.7,
        8192,
        1,
    )


def test_task_is_frozen() -> None:
    t = _task()
    with pytest.raises(ValidationError):
        t.query = "changed"  # type: ignore[misc]


def test_schema_text_names_every_plan_field() -> None:
    # A well-formed response must need no adapter to become a Plan, so the
    # schema the model sees must use exactly the model's field names.
    for model in (Plan, Activity, Money):
        for name in model.model_fields:
            assert f'"{name}"' in PLAN_SCHEMA_TEXT, f"{model.__name__}.{name}"


def test_schema_text_example_validates_as_plan() -> None:
    example = PLAN_SCHEMA_TEXT.split("Example:\n", 1)[1]
    plan = Plan.model_validate(json.loads(example))
    assert plan.days >= 1 and plan.activities


def test_prompt_sha256_is_hex_digest_and_content_sensitive() -> None:
    h = prompt_sha256("x")
    assert len(h) == 64 and int(h, 16) >= 0
    assert prompt_sha256("x") == h
    assert prompt_sha256("y") != h


def test_cache_key_is_deterministic_hex() -> None:
    t = _task()
    k = cache_key(t, "m", 0)
    assert k == cache_key(t, "m", 0)
    assert len(k) == 64 and int(k, 16) >= 0


def test_cache_key_changes_with_k_index() -> None:
    t = _task()
    assert cache_key(t, "m", 0) != cache_key(t, "m", 1)


def test_cache_key_changes_with_model() -> None:
    t = _task()
    assert cache_key(t, "a", 0) != cache_key(t, "b", 0)


# Review Focus 5
def test_cache_key_changes_when_prompt_changes() -> None:
    a = cache_key(_task(candidates="A"), "m", 0)
    b = cache_key(_task(candidates="A, B"), "m", 0)
    assert a != b, "editing a task must invalidate its cached generation"


def test_cache_key_is_not_substring_concatenable() -> None:
    # Component boundaries must be unambiguous: moving characters from one
    # component to its neighbour must not collide. Joined with a separator
    # that cannot appear in a sha256 hex digest, a task id or a model id.
    t_ab = _task(task_id="ab")
    t_a = _task(task_id="a")
    assert cache_key(t_ab, "c", 0) != cache_key(t_a, "bc", 0)
    assert cache_key(_task(task_id="a"), "bc", 0) != cache_key(
        _task(task_id="ab"), "c", 0
    )


def test_cache_key_k_index_cannot_bleed_into_model_id() -> None:
    # k_index is the final component; digits must not be able to migrate
    # between it and the model id that precedes it.
    t = _task()
    assert cache_key(t, "m", 12) != cache_key(t, "m1", 2)


def test_cache_key_rejects_separator_in_components() -> None:
    # Were the separator allowed inside a component, injectivity would break.
    # (The prompt hash is a hex digest computed internally, so only the task
    # id and the model id can carry caller-supplied text.)
    with pytest.raises(ValueError):
        cache_key(_task(), "a\nb", 0)
    with pytest.raises(ValueError):
        cache_key(_task(task_id="c\nd"), "m", 0)


def test_cache_key_distinguishes_tasks_with_identical_prompts() -> None:
    """Two tasks whose rendered text is identical must not share a key.

    A benchmark's sampled items can collide verbatim -- the same query with
    the same candidate list, differing only in provenance. Keyed on prompt
    content alone, the second item would be read as already generated and
    would never get a record of its own, while the denominator still counted
    it. That is a silently shrunk sample, the same failure mode the outcome
    taxonomy exists to prevent.
    """
    a = Task(task_id="a", query="Q", candidates="C", source_benchmark="b")
    b = Task(task_id="b", query="Q", candidates="C", source_benchmark="b")
    assert render_prompt(a) == render_prompt(b), "precondition of this test"
    assert cache_key(a, "m", 0) != cache_key(b, "m", 0)


def test_cache_key_still_changes_when_the_prompt_changes() -> None:
    # D33 must survive the fix: editing a task's candidates has to invalidate
    # its cached generation even though the task id is unchanged.
    before = Task(task_id="a", query="Q", candidates="C", source_benchmark="b")
    after = Task(task_id="a", query="Q", candidates="C, D", source_benchmark="b")
    assert cache_key(before, "m", 0) != cache_key(after, "m", 0)


def test_cache_key_is_stable_for_the_same_task() -> None:
    t = Task(task_id="a", query="Q", candidates="C", source_benchmark="b")
    assert cache_key(t, "m", 0) == cache_key(t, "m", 0)
