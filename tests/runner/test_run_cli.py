"""Tests for ``tripverify run``: the batch runner's command line.

The command exists to spend real money over days, so what these tests pin is
mostly the ways it could waste or mislead:

* ``--dry-run`` reports what is *left*, not what the grid totals, and writes
  nothing at all (no ledger, no lock, no parent directory);
* a missing credential is found before the first request, and no environment
  variable's value ever reaches the output;
* exit ``2`` means "items are still missing", judged on the current state of
  the grid rather than on failures that a later resume has already repaired;
* ``tripverify verify`` keeps working when the ``runner`` extra is absent.

The gateway is faked by swapping ``httpx.AsyncClient`` for a subclass bound to
``httpx.MockTransport``, so everything past the argument parser is the real
code path: real ``Ledger``, real driver, real ``OpenAICompatibleClient``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from tripverify.cli import main
from tripverify.runner.clients import ModelSpec
from tripverify.runner.ledger import Ledger
from tripverify.runner.outcome import GenerationRecord, Outcome
from tripverify.runner.scaffold import (
    SCAFFOLD_VERSION,
    Task,
    cache_key,
    prompt_sha256,
    render_prompt,
)

SECRET = "sk-cli-test-SECRET-4f9a1c"
REPO_ROOT = Path(__file__).resolve().parents[2]
CT_SAMPLE = REPO_ROOT / "tests" / "fixtures" / "ct_sample.json"

PLAN_REPLY = json.dumps({"days": 1, "activities": []})

Handler = Callable[[httpx.Request], httpx.Response]

#: Captured at import so that installing a gateway twice in one test never
#: stacks one patched subclass on another.
_REAL_ASYNC_CLIENT = httpx.AsyncClient


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _task(i: int) -> Task:
    # One task is CJK on purpose: tasks files are UTF-8 and must stay so.
    query = "三天厦门行程，预算 1500 元" if i == 0 else f"Two days in city {i}"
    return Task(
        task_id=f"t{i}",
        query=query,
        candidates=f"POI-{i}-a (10 CNY); POI-{i}-b (free)"
        + (" tail" if i == 0 else ""),
        source_benchmark="unit",
    )


def _tasks_file(tmp_path: Path, n: int) -> Path:
    path = tmp_path / "tasks.jsonl"
    lines = [_task(i).model_dump_json() for i in range(n)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _specs(n: int) -> list[ModelSpec]:
    return [
        ModelSpec(
            model_id=f"m{i}",
            endpoint=f"https://gateway.invalid/m{i}/v1/chat/completions",
            api_key_env=f"TV_CLI_KEY_{i}",
            wire_model=f"wire-{i}",
        )
        for i in range(n)
    ]


def _models_file(tmp_path: Path, n: int, *, wrap: bool = False) -> Path:
    path = tmp_path / "models.json"
    specs = [s.model_dump(mode="json") for s in _specs(n)]
    path.write_text(json.dumps({"models": specs} if wrap else specs), encoding="utf-8")
    return path


def _argv(
    tmp_path: Path,
    *,
    n_tasks: int = 2,
    n_models: int = 1,
    k: int = 1,
    ledger: Path | None = None,
    extra: tuple[str, ...] = (),
) -> list[str]:
    return [
        "run",
        str(_tasks_file(tmp_path, n_tasks)),
        "--models",
        str(_models_file(tmp_path, n_models)),
        "--ledger",
        str(ledger if ledger is not None else tmp_path / "l.jsonl"),
        "-k",
        str(k),
        *extra,
    ]


def _install_gateway(monkeypatch: pytest.MonkeyPatch, handler: Handler) -> list[httpx.Request]:
    """Route every ``httpx.AsyncClient`` through ``handler``; log the requests."""
    seen: list[httpx.Request] = []

    def logged(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    class Patched(_REAL_ASYNC_CLIENT):  # type: ignore[valid-type, misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["transport"] = httpx.MockTransport(logged)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", Patched)
    return seen


def _healthy(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": PLAN_REPLY}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        },
    )


def _unauthorised(_request: httpx.Request) -> httpx.Response:
    # 401 is not retryable, so the driver records TRANSPORT_FAIL at once
    # instead of sleeping through backoff.
    return httpx.Response(401, text="unauthorised")


def _no_requests(request: httpx.Request) -> httpx.Response:
    raise AssertionError(f"no request may be made, got {request.url}")


def _record(
    task: Task, model_id: str, k_index: int, outcome: Outcome
) -> GenerationRecord:
    ok = outcome is Outcome.OK
    return GenerationRecord(
        cache_key=cache_key(task, model_id, k_index),
        task_id=task.task_id,
        model_id=model_id,
        scaffold_version=SCAFFOLD_VERSION,
        prompt_sha256=prompt_sha256(render_prompt(task)),
        k_index=k_index,
        outcome=outcome,
        plan_json={"days": 1, "activities": []} if ok else None,
        raw_response=PLAN_REPLY if ok else None,
        error=None if ok else "HTTP 503: upstream unavailable",
        prompt_tokens=None,
        completion_tokens=None,
        attempts=1,
        elapsed_s=0.0,
        started_at="2026-12-06T00:00:00+00:00",
    )


def _json_out(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    def reject(token: str) -> Any:
        raise AssertionError(f"non-standard JSON constant {token!r} in output")

    out = capsys.readouterr().out
    doc = json.loads(out, parse_constant=reject)
    assert isinstance(doc, dict)
    return doc


@pytest.fixture(autouse=True)
def _keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for i in range(3):
        monkeypatch.setenv(f"TV_CLI_KEY_{i}", f"{SECRET}-{i}")


# ---------------------------------------------------------------------------
# --dry-run
# ---------------------------------------------------------------------------


def test_dry_run_reports_planned_count_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _install_gateway(monkeypatch, _no_requests)
    ledger = tmp_path / "out" / "l.jsonl"
    rc = main(_argv(tmp_path, n_tasks=4, n_models=2, k=3, ledger=ledger, extra=("--dry-run",)))
    assert rc == 0
    assert "24" in capsys.readouterr().out
    assert seen == []
    # Nothing: no ledger, no lock, not even the parent directory.
    assert not ledger.exists()
    assert not Path(str(ledger) + ".lock").exists()
    assert not ledger.parent.exists()


def test_dry_run_subtracts_completed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ledger = tmp_path / "l.jsonl"
    led = Ledger(ledger)
    # 3 tasks x 1 model x k=2 = 6 generations; 2 done as OK, 1 as REFUSED.
    led.append(_record(_task(0), "m0", 0, Outcome.OK))
    led.append(_record(_task(1), "m0", 1, Outcome.OK))
    led.append(_record(_task(2), "m0", 0, Outcome.REFUSED))
    rc = main(_argv(tmp_path, n_tasks=3, k=2, ledger=ledger, extra=("--dry-run", "--format", "json")))
    assert rc == 0
    doc = _json_out(capsys)
    assert doc["total_generations"] == 6
    assert doc["already_done"] == 3
    assert doc["planned_generations"] == 3
    assert doc["dry_run"] is True


def test_dry_run_does_not_subtract_transport_failures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ledger = tmp_path / "l.jsonl"
    led = Ledger(ledger)
    led.append(_record(_task(0), "m0", 0, Outcome.OK))
    led.append(_record(_task(1), "m0", 0, Outcome.TRANSPORT_FAIL))
    rc = main(_argv(tmp_path, n_tasks=2, k=1, ledger=ledger, extra=("--dry-run", "--format", "json")))
    assert rc == 0
    doc = _json_out(capsys)
    # The failed one reruns on resume, so it is still planned work.
    assert doc["already_done"] == 1
    assert doc["planned_generations"] == 1


def test_dry_run_is_not_fooled_by_a_failure_since_repaired(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ledger = tmp_path / "l.jsonl"
    led = Ledger(ledger)
    led.append(_record(_task(0), "m0", 0, Outcome.TRANSPORT_FAIL))
    led.append(_record(_task(0), "m0", 0, Outcome.OK))  # a later resume fixed it
    rc = main(_argv(tmp_path, n_tasks=1, k=1, ledger=ledger, extra=("--dry-run", "--format", "json")))
    assert rc == 0
    assert _json_out(capsys)["planned_generations"] == 0


def test_dry_run_reports_per_model_remaining(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ledger = tmp_path / "l.jsonl"
    Ledger(ledger).append(_record(_task(0), "m1", 0, Outcome.OK))
    rc = main(
        _argv(tmp_path, n_tasks=2, n_models=2, k=1, ledger=ledger, extra=("--dry-run", "--format", "json"))
    )
    assert rc == 0
    assert _json_out(capsys)["planned_by_model"] == {"m0": 2, "m1": 1}


def test_dry_run_planned_count_equals_what_a_real_run_attempts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = tmp_path / "l.jsonl"
    led = Ledger(ledger)
    led.append(_record(_task(0), "m0", 0, Outcome.OK))
    led.append(_record(_task(1), "m1", 0, Outcome.TRANSPORT_FAIL))
    base = {"n_tasks": 3, "n_models": 2, "k": 2, "ledger": ledger}

    assert main(_argv(tmp_path, **base, extra=("--dry-run", "--format", "json"))) == 0
    planned = _json_out(capsys)["planned_generations"]

    _install_gateway(monkeypatch, _healthy)
    assert main(_argv(tmp_path, **base, extra=("--format", "json"))) == 0
    doc = _json_out(capsys)
    assert doc["this_run"]["attempted"] == planned
    assert doc["remaining"] == 0


def test_dry_run_still_validates_credentials(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # A rehearsal that passes where the real run would fail is a bad rehearsal.
    monkeypatch.delenv("TV_CLI_KEY_0")
    rc = main(_argv(tmp_path, extra=("--dry-run",)))
    assert rc == 64
    assert "TV_CLI_KEY_0" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# real runs
# ---------------------------------------------------------------------------


def test_run_writes_one_record_per_generation_and_exits_0(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_gateway(monkeypatch, _healthy)
    ledger = tmp_path / "l.jsonl"
    rc = main(_argv(tmp_path, n_tasks=3, n_models=2, k=2, ledger=ledger))
    assert rc == 0
    records = Ledger(ledger).read_all()
    assert len(records) == 12
    assert {r.outcome for r in records} == {Outcome.OK}
    out = capsys.readouterr().out
    assert "exit code: 0" in out
    # The lock is the run's, and the run is over.
    assert not Path(str(ledger) + ".lock").exists()


def test_run_resumes_instead_of_repeating(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _install_gateway(monkeypatch, _healthy)
    argv = _argv(tmp_path, n_tasks=2, k=2, extra=("--format", "json"))
    assert main(argv) == 0
    first = len(seen)
    capsys.readouterr()
    assert main(argv) == 0
    assert len(seen) == first, "a finished ledger must cost nothing"
    assert _json_out(capsys)["this_run"] == {"attempted": 0, "skipped": 4, "by_outcome": {
        "OK": 0, "PARSE_FAIL": 0, "REFUSED": 0, "TRANSPORT_FAIL": 0}}


def test_exit_2_when_transport_failures_remain(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_gateway(monkeypatch, _unauthorised)
    ledger = tmp_path / "l.jsonl"
    rc = main(_argv(tmp_path, n_tasks=2, ledger=ledger))
    assert rc == 2
    assert {r.outcome for r in Ledger(ledger).read_all()} == {Outcome.TRANSPORT_FAIL}
    assert "resume" in capsys.readouterr().out.lower()


def test_exit_0_after_resume_repairs_earlier_transport_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The ledger still *contains* TRANSPORT_FAIL lines after the repair.
    # Exit status must follow what remains undone, not what ever failed.
    ledger = tmp_path / "l.jsonl"
    argv = _argv(tmp_path, n_tasks=2, ledger=ledger)
    _install_gateway(monkeypatch, _unauthorised)
    assert main(argv) == 2
    _install_gateway(monkeypatch, _healthy)
    assert main(argv) == 0
    outcomes = [r.outcome for r in Ledger(ledger).read_all()]
    assert Outcome.TRANSPORT_FAIL in outcomes
    assert outcomes.count(Outcome.OK) == 2


def test_parse_fail_alone_does_not_fail_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def prose(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "no plan here"}}]})

    _install_gateway(monkeypatch, prose)
    # PARSE_FAIL is the model's answer and is final; the batch is complete.
    assert main(_argv(tmp_path, n_tasks=1)) == 0


def test_json_format_output_is_parseable_and_strict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Only transport failures: every model-attributable rate has an empty
    # denominator, i.e. NaN, which must come out as null and never as NaN.
    _install_gateway(monkeypatch, _unauthorised)
    rc = main(_argv(tmp_path, n_tasks=2, extra=("--format", "json")))
    assert rc == 2
    doc = _json_out(capsys)
    assert doc["exit_code"] == 2
    assert doc["remaining"] == 2
    assert doc["ledger"]["parse_fail_rate"] is None
    assert doc["ledger"]["transport_fail_rate"] == 1.0
    assert doc["ledger"]["by_outcome"]["TRANSPORT_FAIL"] == 2


def test_summary_describes_the_grid_not_superseded_failures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = tmp_path / "l.jsonl"
    Ledger(ledger).append(_record(_task(0), "m0", 0, Outcome.TRANSPORT_FAIL))
    _install_gateway(monkeypatch, _healthy)
    rc = main(_argv(tmp_path, n_tasks=1, ledger=ledger, extra=("--format", "json")))
    assert rc == 0
    doc = _json_out(capsys)
    # The repaired failure must not show up as a 50% transport failure rate.
    assert doc["ledger"]["total"] == 1
    assert doc["ledger"]["transport_fail_rate"] == 0.0


# ---------------------------------------------------------------------------
# usage errors
# ---------------------------------------------------------------------------


def test_exit_64_on_missing_tasks_file(tmp_path: Path) -> None:
    assert (
        main(
            [
                "run",
                str(tmp_path / "nope.jsonl"),
                "--models",
                str(_models_file(tmp_path, 1)),
                "--ledger",
                str(tmp_path / "l.jsonl"),
            ]
        )
        == 64
    )


def test_exit_64_on_bad_task_line_names_the_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = _argv(tmp_path, n_tasks=1)
    tasks = Path(argv[1])
    tasks.write_text(tasks.read_text(encoding="utf-8") + "{not json\n", encoding="utf-8")
    assert main(argv) == 64
    assert ":2:" in capsys.readouterr().err


def test_exit_64_on_task_missing_a_field(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = _argv(tmp_path, n_tasks=1)
    Path(argv[1]).write_text('{"task_id": "x"}\n', encoding="utf-8")
    assert main(argv) == 64
    err = capsys.readouterr().err
    assert ":1:" in err and "query" in err


def test_exit_64_on_empty_tasks_file(tmp_path: Path) -> None:
    argv = _argv(tmp_path, n_tasks=1)
    Path(argv[1]).write_text("\n\n", encoding="utf-8")
    assert main(argv) == 64


def test_exit_64_on_missing_models_file(tmp_path: Path) -> None:
    argv = _argv(tmp_path)
    argv[argv.index("--models") + 1] = str(tmp_path / "nope.json")
    assert main(argv) == 64


def test_exit_64_on_duplicate_model_ids(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A mapping keyed by model id would silently keep one and shrink the grid.
    argv = _argv(tmp_path)
    spec = _specs(1)[0].model_dump(mode="json")
    Path(argv[argv.index("--models") + 1]).write_text(
        json.dumps([spec, spec]), encoding="utf-8"
    )
    assert main(argv) == 64
    assert "m0" in capsys.readouterr().err


def test_exit_64_on_empty_models_list(tmp_path: Path) -> None:
    argv = _argv(tmp_path)
    Path(argv[argv.index("--models") + 1]).write_text("[]", encoding="utf-8")
    assert main(argv) == 64


def test_models_file_may_wrap_the_list_in_a_models_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_gateway(monkeypatch, _healthy)
    argv = _argv(tmp_path)
    _models_file(tmp_path, 1, wrap=True)
    assert main(argv) == 0


@pytest.mark.parametrize(
    ("k", "extra"),
    [(0, ()), (-1, ()), (1, ("--concurrency", "0"))],
)
def test_exit_64_on_non_positive_counts(
    tmp_path: Path, k: int, extra: tuple[str, ...]
) -> None:
    assert main(_argv(tmp_path, k=k, extra=extra)) == 64


def test_exit_64_when_a_required_option_is_missing(tmp_path: Path) -> None:
    # argparse exits by itself; the parser maps its status to 64, as for verify.
    with pytest.raises(SystemExit) as raised:
        main(["run", str(_tasks_file(tmp_path, 1))])
    assert raised.value.code == 64


# ---------------------------------------------------------------------------
# lock
# ---------------------------------------------------------------------------


def test_locked_ledger_exits_64_naming_the_lock(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _install_gateway(monkeypatch, _no_requests)
    ledger = tmp_path / "l.jsonl"
    holder = Ledger(ledger)
    holder.acquire_lock()
    try:
        rc = main(_argv(tmp_path, ledger=ledger))
    finally:
        holder.release_lock()
    assert rc == 64
    assert str(holder.lock_path) in capsys.readouterr().err
    assert seen == []


def test_force_unlock_overrides_a_stale_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_gateway(monkeypatch, _healthy)
    ledger = tmp_path / "l.jsonl"
    lock = Path(str(ledger) + ".lock")
    lock.write_text("stale", encoding="utf-8")
    assert main(_argv(tmp_path, ledger=ledger)) == 64
    assert main(_argv(tmp_path, ledger=ledger, extra=("--force-unlock",))) == 0
    assert not lock.exists()


def test_lock_is_released_when_the_run_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(_request: httpx.Request) -> httpx.Response:
        raise KeyboardInterrupt  # BaseException: not caught by the driver

    _install_gateway(monkeypatch, boom)
    ledger = tmp_path / "l.jsonl"
    with pytest.raises(KeyboardInterrupt):
        main(_argv(tmp_path, ledger=ledger))
    assert not Path(str(ledger) + ".lock").exists()


# ---------------------------------------------------------------------------
# credentials
# ---------------------------------------------------------------------------


def test_models_file_with_unset_key_env_fails_before_any_request(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _install_gateway(monkeypatch, _no_requests)
    monkeypatch.delenv("TV_CLI_KEY_1")
    ledger = tmp_path / "l.jsonl"
    rc = main(_argv(tmp_path, n_tasks=3, n_models=2, ledger=ledger))
    assert rc == 64
    cap = capsys.readouterr()
    assert "TV_CLI_KEY_1" in cap.err
    assert "TV_CLI_KEY_0" not in cap.err, "only the unset variable is named"
    assert seen == []
    # Failing here must leave nothing behind: no records, no lock.
    assert not ledger.exists()
    assert not Path(str(ledger) + ".lock").exists()


def test_every_missing_key_is_named_in_one_pass(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TV_CLI_KEY_0")
    monkeypatch.setenv("TV_CLI_KEY_1", "")  # empty is as good as unset
    assert main(_argv(tmp_path, n_models=2)) == 64
    err = capsys.readouterr().err
    assert "TV_CLI_KEY_0" in err and "TV_CLI_KEY_1" in err


def test_no_environment_value_is_ever_printed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TV_CLI_KEY_1")
    assert main(_argv(tmp_path, n_models=2)) == 64
    cap = capsys.readouterr()
    assert SECRET not in cap.out + cap.err


def test_key_pasted_as_the_variable_name_is_never_echoed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The other way to make that slip: the key goes where the variable's
    # *name* belongs. It is "unset", and naming it would print the key.
    argv = _argv(tmp_path)
    spec = {**_specs(1)[0].model_dump(mode="json"), "api_key_env": SECRET}
    Path(argv[argv.index("--models") + 1]).write_text(json.dumps([spec]), encoding="utf-8")
    assert main(argv) == 64
    cap = capsys.readouterr()
    assert SECRET not in cap.out + cap.err
    assert "m0" in cap.err


def test_key_pasted_into_models_file_is_never_echoed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A plausible slip: putting the key itself in the spec. The spec model
    # forbids extras, and pydantic's own message would quote the offending
    # value. That must not reach the terminal.
    argv = _argv(tmp_path)
    spec = {**_specs(1)[0].model_dump(mode="json"), "api_key": SECRET}
    Path(argv[argv.index("--models") + 1]).write_text(json.dumps([spec]), encoding="utf-8")
    assert main(argv) == 64
    cap = capsys.readouterr()
    assert SECRET not in cap.out + cap.err
    assert "api_key" in cap.err


def test_key_echoed_by_the_gateway_reaches_neither_ledger_nor_terminal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def echo(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text=f"bad credentials: {request.headers['authorization']}")

    _install_gateway(monkeypatch, echo)
    ledger = tmp_path / "l.jsonl"
    assert main(_argv(tmp_path, ledger=ledger, extra=("--format", "json"))) == 2
    cap = capsys.readouterr()
    assert SECRET not in cap.out + cap.err
    assert SECRET not in ledger.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# the runner extra is optional
# ---------------------------------------------------------------------------


def test_importing_the_cli_does_not_import_the_runner() -> None:
    code = (
        "import sys, tripverify.cli; "
        "bad = [m for m in ('httpx', 'tripverify.runner') if m in sys.modules]; "
        "sys.exit(1 if bad else 0)"
    )
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_run_without_the_extra_names_it_and_verify_still_works(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Simulate an install without httpx: a None entry makes `import httpx`
    # raise, and the already-imported runner modules are forgotten so the
    # handler has to import them again.
    monkeypatch.setitem(sys.modules, "httpx", None)
    for name in list(sys.modules):
        if name == "tripverify.runner" or name.startswith("tripverify.runner."):
            monkeypatch.delitem(sys.modules, name)

    assert main(_argv(tmp_path)) == 64
    err = capsys.readouterr().err
    assert 'pip install "tripverify[runner]"' in err
    assert not (tmp_path / "l.jsonl").exists()

    # verify never touches the runner, so it is unaffected.
    assert main(["verify", str(CT_SAMPLE)]) in (0, 1)
    assert "plan:" in capsys.readouterr().out
