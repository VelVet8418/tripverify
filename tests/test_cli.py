"""Tests for the ``tripverify verify`` command line interface.

The CLI is the reproducibility surface of the library: whatever it prints is
what ends up in a paper's results table. Three things are therefore pinned by
tests rather than left to convention:

* all **three pass-rate conventions** appear in every output format -- a
  single headline number is exactly the summarisation this library rejects;
* ``--format json`` emits **strict RFC 8259 JSON** (``NaN`` rendered as
  ``null``), so a downstream parser cannot choke or, worse, silently read a
  bare ``NaN`` token as a number;
* **exit codes** are stable: ``0`` clean, ``1`` violation, ``2`` invalid run,
  ``64`` usage error.
"""

from __future__ import annotations

import io
import json
import re
from collections.abc import Mapping
from datetime import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from tripverify import cli
from tripverify.constraints.base import Constraint
from tripverify.models import Activity, Money, Plan
from tripverify.providers import Provider
from tripverify.verdict import SEMANTICS_VERSION, Evidence, Verdict, VerdictState

FIXTURES = Path(__file__).parent / "fixtures"
CT_SAMPLE = str(FIXTURES / "ct_sample.json")
TP_SAMPLE = str(FIXTURES / "tp_sample.json")


def write_plan(tmp_path: Path, plan: Plan, name: str = "plan.json") -> str:
    path = tmp_path / name
    path.write_text(plan.to_json(), encoding="utf-8")
    return str(path)


def satisfying_plan() -> Plan:
    return Plan(
        days=1,
        budget=Money(amount=Decimal("500")),
        activities=[
            Activity(
                poi_name="鼓浪屿",
                day=1,
                start=time(9, 0),
                end=time(12, 0),
                cost=Money(amount=Decimal("35")),
            )
        ],
    )


def overspent_plan() -> Plan:
    return Plan(
        days=1,
        budget=Money(amount=Decimal("10")),
        activities=[
            Activity(
                poi_name="鼓浪屿",
                day=1,
                start=time(9, 0),
                end=time(12, 0),
                cost=Money(amount=Decimal("350")),
            )
        ],
    )


class Boom(Constraint):
    """A checker that always explodes, to drive the error rate above 1%."""

    constraint_id = "boom"

    def check(self, plan: Plan, providers: Mapping[str, Provider]) -> Verdict:
        raise ValueError("boom")


class AlwaysSatisfied(Constraint):
    constraint_id = "always_satisfied"

    def check(self, plan: Plan, providers: Mapping[str, Provider]) -> Verdict:
        return Verdict(
            constraint_id=self.constraint_id,
            state=VerdictState.SATISFIED,
            evidence=Evidence(rationale="ok"),
        )


# --------------------------------------------------------------------------
# three conventions
# --------------------------------------------------------------------------


def test_cli_verify_outputs_three_conventions(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli.main(["verify", CT_SAMPLE, "--format", "json"])
    out: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert {"strict", "lenient", "scoped"} <= out["aggregation"].keys()


def test_text_output_names_all_three_conventions(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli.main(["verify", CT_SAMPLE])
    out = capsys.readouterr().out
    for name in ("strict", "lenient", "scoped"):
        assert name in out
    assert "decidability" in out
    assert "error_rate" in out


def test_text_output_lists_every_verdict_state(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli.main(["verify", CT_SAMPLE])
    out = capsys.readouterr().out
    # ct_sample has no budget -> NOT_APPLICABLE, and no routing provider ->
    # UNDECIDABLE. Neither may be hidden from the human-readable report.
    assert "NOT_APPLICABLE" in out
    assert "UNDECIDABLE" in out


# --------------------------------------------------------------------------
# JSON shape
# --------------------------------------------------------------------------


def test_json_output_is_parseable_and_complete(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli.main(["verify", CT_SAMPLE, "--format", "json"])
    out = json.loads(capsys.readouterr().out)
    assert out["semantics_version"] == SEMANTICS_VERSION
    assert re.fullmatch(r"[0-9a-f]{64}", out["ruleset_sha256"])
    assert out["adapter"] == "chinatravel"
    assert isinstance(out["verdicts"], list) and out["verdicts"]
    first = out["verdicts"][0]
    assert {"constraint_id", "state", "evidence"} <= first.keys()
    assert {"elements", "source_values", "rationale", "provider_version"} <= first[
        "evidence"
    ].keys()
    assert out["exit_code"] == 0


def test_json_output_rejects_bare_nan_token(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Only transit_feasibility, with no routing provider -> all UNDECIDABLE,
    # so the scoped denominator is empty and the rate is NaN. A bare `NaN`
    # literal is not valid JSON; it must be serialised as null.
    cli.main(
        ["verify", CT_SAMPLE, "--format", "json", "--constraints", "transit_feasibility"]
    )
    raw = capsys.readouterr().out
    assert "NaN" not in raw
    parsed = json.loads(raw)
    assert parsed["aggregation"]["scoped"] is None
    assert parsed["aggregation"]["strict"] == 0.0
    assert parsed["aggregation"]["lenient"] == 1.0


def test_json_output_records_lost_fields(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli.main(["verify", TP_SAMPLE, "--format", "json"])
    out = json.loads(capsys.readouterr().out)
    assert out["adapter"] == "travelplanner"
    assert out["lost_fields"]  # conversion is lossy and says so


def test_output_is_deterministic(capsys: pytest.CaptureFixture[str]) -> None:
    cli.main(["verify", CT_SAMPLE, "--format", "json"])
    first = capsys.readouterr().out
    cli.main(["verify", CT_SAMPLE, "--format", "json"])
    assert capsys.readouterr().out == first


# --------------------------------------------------------------------------
# adapters
# --------------------------------------------------------------------------


def test_adapter_is_auto_detected_for_both_formats(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli.main(["verify", CT_SAMPLE, "--format", "json"])
    assert json.loads(capsys.readouterr().out)["adapter"] == "chinatravel"
    cli.main(["verify", TP_SAMPLE, "--format", "json"])
    assert json.loads(capsys.readouterr().out)["adapter"] == "travelplanner"


def test_explicit_adapter_flag_is_honoured(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli.main(["verify", TP_SAMPLE, "--format", "json", "--adapter", "travelplanner"])
    assert json.loads(capsys.readouterr().out)["adapter"] == "travelplanner"


def test_canonical_plan_file_needs_no_adapter(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_plan(tmp_path, satisfying_plan())
    cli.main(["verify", path, "--format", "json"])
    out = json.loads(capsys.readouterr().out)
    assert out["adapter"] == "canonical"
    assert out["lost_fields"] == []


def test_wrong_adapter_is_reported_not_crashed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_plan(tmp_path, satisfying_plan())
    code = cli.main(["verify", path, "--adapter", "travelplanner"])
    assert code == cli.EXIT_USAGE
    assert "travelplanner" in capsys.readouterr().err


# --------------------------------------------------------------------------
# exit codes
# --------------------------------------------------------------------------


def test_exit_zero_when_nothing_violated(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_plan(tmp_path, satisfying_plan())
    assert cli.main(["verify", path, "--constraints", "budget_total"]) == cli.EXIT_OK


def test_exit_one_when_a_constraint_is_violated(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_plan(tmp_path, overspent_plan())
    code = cli.main(["verify", path, "--constraints", "budget_total"])
    assert code == cli.EXIT_VIOLATION == 1
    assert "VIOLATED" in capsys.readouterr().out


def test_exit_two_when_run_is_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "default_constraints", lambda: [Boom()])
    path = write_plan(tmp_path, satisfying_plan())
    code = cli.main(["verify", path])
    assert code == cli.EXIT_RUN_INVALID == 2
    assert "ERROR" in capsys.readouterr().out


def test_invalid_run_outranks_violation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A run whose checkers crashed cannot be trusted to have found *all* the
    # violations, so "untrustworthy" is the more important signal.
    monkeypatch.setattr(cli, "default_constraints", lambda: [Boom()])
    path = write_plan(tmp_path, overspent_plan())
    assert cli.main(["verify", path]) == cli.EXIT_RUN_INVALID


def test_exit_zero_on_clean_run_with_injected_constraint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "default_constraints", lambda: [AlwaysSatisfied()])
    path = write_plan(tmp_path, satisfying_plan())
    assert cli.main(["verify", path]) == cli.EXIT_OK


# --------------------------------------------------------------------------
# usage errors
# --------------------------------------------------------------------------


def test_missing_plan_file_is_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["verify", str(tmp_path / "nope.json")])
    assert code == cli.EXIT_USAGE == 64
    assert "nope.json" in capsys.readouterr().err


def test_malformed_json_is_usage_error_not_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    assert cli.main(["verify", str(path)]) == cli.EXIT_USAGE
    assert "Traceback" not in capsys.readouterr().err


def test_unknown_constraint_name_lists_the_known_ones(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = cli.main(["verify", CT_SAMPLE, "--constraints", "no_such_constraint"])
    assert code == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert "no_such_constraint" in err
    assert "budget_total" in err  # the available names are shown


def test_argparse_usage_error_uses_the_dedicated_code() -> None:
    # argparse's own default is 2, which would be indistinguishable from
    # "the run was invalid". It must be remapped.
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["verify"])  # missing required positional
    assert excinfo.value.code == cli.EXIT_USAGE


def test_no_subcommand_is_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([]) == cli.EXIT_USAGE


def test_empty_constraint_selection_is_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["verify", CT_SAMPLE, "--constraints", " , "]) == cli.EXIT_USAGE


# --------------------------------------------------------------------------
# help text
# --------------------------------------------------------------------------


def test_help_documents_every_exit_code(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["verify", "--help"])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert "exit code" in out.lower()
    for fragment in ("0", "1", "2", "64"):
        assert fragment in out
    assert "VIOLATED" in out


def test_module_docstring_documents_exit_codes() -> None:
    doc = cli.__doc__ or ""
    assert "VIOLATED" in doc
    assert "run_valid" in doc


# --------------------------------------------------------------------------
# hash stamping
# --------------------------------------------------------------------------


def test_osm_and_osrm_options_change_the_reported_hash(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli.main(["verify", CT_SAMPLE, "--format", "json", "--osm-extract", "a"])
    h1 = json.loads(capsys.readouterr().out)["ruleset_sha256"]
    cli.main(["verify", CT_SAMPLE, "--format", "json", "--osm-extract", "b"])
    h2 = json.loads(capsys.readouterr().out)["ruleset_sha256"]
    cli.main(
        ["verify", CT_SAMPLE, "--format", "json", "--osm-extract", "a", "--osrm-params", "p"]
    )
    h3 = json.loads(capsys.readouterr().out)["ruleset_sha256"]
    assert len({h1, h2, h3}) == 3


def test_constraint_selection_changes_the_reported_hash(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli.main(["verify", CT_SAMPLE, "--format", "json"])
    full = json.loads(capsys.readouterr().out)["ruleset_sha256"]
    cli.main(["verify", CT_SAMPLE, "--format", "json", "--constraints", "budget_total"])
    partial = json.loads(capsys.readouterr().out)["ruleset_sha256"]
    assert full != partial


# --------------------------------------------------------------------------
# console robustness
# --------------------------------------------------------------------------


def test_unencodable_output_is_escaped_not_fatal(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A legacy Windows code page cannot encode every POI name. Losing the
    # exit code to a traceback would be worse than losing a few glyphs.
    calls: list[str] = []
    real_print = print

    def picky_print(text: str = "", **kwargs: Any) -> None:
        calls.append(text)
        if len(calls) == 1:
            raise UnicodeEncodeError("gbk", "鼓浪屿", 0, 1, "illegal multibyte")
        real_print(text, **kwargs)

    monkeypatch.setattr("builtins.print", picky_print)
    cli._emit("鼓浪屿")
    assert len(calls) == 2


# --------------------------------------------------------------------------
# console encoding
#
# Verdict text is English, but POI names are copied verbatim from the plan and
# are routinely CJK. A Windows console starts on a legacy code page, so the
# CLI must put the stream into UTF-8 before writing anything -- and must do so
# without breaking when the "console" is a pipe, a StringIO or a test capture.
# --------------------------------------------------------------------------


def legacy_console() -> io.TextIOWrapper:
    """A stdout standing in for a Windows console on code page 936."""
    return io.TextIOWrapper(io.BytesIO(), encoding="gbk", newline="")


def test_use_utf8_switches_a_legacy_code_page_stream() -> None:
    stream = legacy_console()
    assert stream.encoding.lower() == "gbk"
    assert cli._use_utf8(stream) is True
    assert stream.encoding.lower().replace("-", "") == "utf8"


def test_use_utf8_leaves_an_already_utf8_stream_untouched() -> None:
    # Reconfiguring a stream that is already UTF-8 is a no-op that can still
    # reset buffering options its owner chose, so it must be skipped.
    called: list[object] = []

    class AlreadyUtf8:
        encoding = "UTF-8"

        def reconfigure(self, **kwargs: Any) -> None:
            called.append(kwargs)

    assert cli._use_utf8(AlreadyUtf8()) is True
    assert called == []


def test_use_utf8_tolerates_a_stream_without_reconfigure() -> None:
    # io.StringIO has no reconfigure(); a redirect must not be a crash.
    assert cli._use_utf8(io.StringIO()) is False


def test_use_utf8_tolerates_reconfigure_raising() -> None:
    class Detached:
        encoding = "cp936"

        def reconfigure(self, **kwargs: Any) -> None:
            raise ValueError("underlying buffer has been detached")

    assert cli._use_utf8(Detached()) is False


def test_use_utf8_reports_false_when_reconfigure_does_not_take() -> None:
    class Pretender:
        encoding = "cp936"

        def reconfigure(self, **kwargs: Any) -> None:
            return None  # accepts the call, changes nothing

    assert cli._use_utf8(Pretender()) is False


def test_main_writes_utf8_to_a_legacy_console(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # End to end: a cp936 stdout must still carry the plan's CJK POI names,
    # decodable as UTF-8 rather than mangled or fatal.
    stream = legacy_console()
    monkeypatch.setattr("sys.stdout", stream)
    code = cli.main(["verify", CT_SAMPLE, "--format", "json"])
    stream.flush()
    raw: bytes = stream.buffer.getvalue()  # type: ignore[attr-defined]
    assert code == cli.EXIT_OK
    text = raw.decode("utf-8")  # would raise if the stream stayed on cp936
    assert "夫子庙" in text


def test_main_stderr_is_also_switched(monkeypatch: pytest.MonkeyPatch) -> None:
    # Usage errors quote the plan path, which may itself be non-ASCII.
    err = legacy_console()
    monkeypatch.setattr("sys.stderr", err)
    assert cli.main(["verify", "缺失的计划.json"]) == cli.EXIT_USAGE
    err.flush()
    raw: bytes = err.buffer.getvalue()  # type: ignore[attr-defined]
    assert "缺失的计划.json" in raw.decode("utf-8")


def test_main_survives_a_stdout_that_cannot_be_reconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A StringIO has no reconfigure(); the run must still complete normally.
    sink = io.StringIO()
    monkeypatch.setattr("sys.stdout", sink)
    assert cli.main(["verify", CT_SAMPLE, "--format", "json"]) == cli.EXIT_OK
    assert "夫子庙" in sink.getvalue()


def test_version_flag_prints_the_installed_version(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # `--version` is the first command anyone runs after installing, and it
    # is the number they will quote when reporting a disagreement about a
    # verdict. An unrecognised-argument error here is a broken front door.
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == cli.EXIT_OK
    out = capsys.readouterr().out
    assert cli._package_version() in out
    assert "tripverify" in out


def test_version_reports_the_semantics_version_too(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The package version alone does not identify a verdict. Two releases can
    # share verdict semantics, and a semantics change invalidates comparisons
    # that a package version bump does not. Both numbers belong here.
    with pytest.raises(SystemExit):
        cli.main(["--version"])
    assert SEMANTICS_VERSION in capsys.readouterr().out

