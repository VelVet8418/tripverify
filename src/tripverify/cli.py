"""``tripverify`` command line interface.

Usage
-----

::

    tripverify verify PLAN.json [--constraints a,b] [--format json|text]
                                [--adapter canonical|chinatravel|travelplanner]
                                [--osm-extract ID] [--osrm-params PARAMS]
    tripverify run TASKS.jsonl --models MODELS.json --ledger OUT.jsonl
                               [-k 3] [--concurrency 10] [--force-unlock]
                               [--dry-run] [--format text|json]

``verify`` reads one itinerary, runs the registered constraint checkers against it with
**no providers and no network** (pure-kernel mode: every fact a checker would
have pulled is therefore ``NoData``, which surfaces honestly as
``UNDECIDABLE``), and prints the verdicts together with the aggregation.

Output always carries **all three pass-rate conventions** -- ``strict``,
``lenient`` and ``scoped`` -- because no single number can summarise a
five-state judgement without hiding how much was actually decidable. With
``--format json`` the document is strict RFC 8259 JSON: a ``NaN`` rate (empty
denominator) is emitted as ``null``, never as the bare ``NaN`` token that most
parsers outside Python reject.

Console encoding
----------------

Every verdict is written in English, but a plan's POI names are not: they are
reproduced verbatim from the itinerary and are routinely CJK. Before anything
is printed, :func:`main` switches ``stdout`` and ``stderr`` to UTF-8 so a
Windows console running a legacy code page shows those names instead of
mojibake. Streams that cannot be reconfigured -- a redirect to a pipe object,
a test capture -- are left alone, and the write itself stays guarded.

Exit codes
----------

=====  ======================================================================
Code   Meaning
=====  ======================================================================
``0``  Ran cleanly and no constraint was ``VIOLATED``. ``UNDECIDABLE`` and
       ``NOT_APPLICABLE`` verdicts do **not** fail the command; they are
       reported, not punished.
``1``  At least one constraint returned ``VIOLATED``.
``2``  The run itself is not trustworthy: ``run_valid`` is ``False`` because
       the ``ERROR`` rate exceeded 1%. This outranks ``1`` -- a run whose
       checkers crashed cannot be assumed to have found every violation, so
       "do not trust this result" is the more important signal than "a
       violation was found".
``64`` Usage error: bad arguments, missing or unreadable plan file, a plan
       the chosen adapter cannot parse, or an unknown constraint name.
       (``64`` is ``EX_USAGE``; argparse's own default of ``2`` is remapped
       so that a typo can never be mistaken for an invalid run.)
=====  ======================================================================

``run`` reuses the same numbers with its own meaning (see :func:`_run_run`):
``0`` every generation in the grid is accounted for, ``2`` at least one
``TRANSPORT_FAIL`` remains so the batch is incomplete and must be resumed,
``64`` bad usage (unreadable input, unset API-key variable, locked ledger,
or the ``runner`` extra not installed).

``run`` imports :mod:`tripverify.runner` lazily, inside its handler, so
``verify`` keeps working when the ``runner`` extra is not installed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import sys
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, NoReturn

from pydantic import ValidationError

from tripverify.adapters import ADAPTERS
from tripverify.aggregate import Aggregation, aggregate
from tripverify.constraints.base import Constraint, default_constraints, verify_all
from tripverify.hashing import ruleset_sha256
from tripverify.models import Plan
from tripverify.verdict import SEMANTICS_VERSION, Report, VerdictState

if TYPE_CHECKING:
    # Typing only. Importing these at runtime would pull ``httpx`` into every
    # ``tripverify verify`` invocation; see :func:`_require_runner`.
    from tripverify.runner.clients import ModelSpec
    from tripverify.runner.driver import RunConfig, RunStats, _Item
    from tripverify.runner.ledger import Ledger
    from tripverify.runner.outcome import GenerationRecord
    from tripverify.runner.scaffold import Task
    from tripverify.runner.summary import RunSummary

__all__ = [
    "EXIT_OK",
    "EXIT_RUN_INVALID",
    "EXIT_USAGE",
    "EXIT_VIOLATION",
    "build_parser",
    "main",
]

#: Ran cleanly, nothing violated.
EXIT_OK: Final[int] = 0
#: At least one VIOLATED verdict.
EXIT_VIOLATION: Final[int] = 1
#: ``run_valid`` is False (ERROR rate above 1%); outranks :data:`EXIT_VIOLATION`.
EXIT_RUN_INVALID: Final[int] = 2
#: Usage error (``EX_USAGE``), kept distinct from :data:`EXIT_RUN_INVALID`.
EXIT_USAGE: Final[int] = 64

#: ``--adapter`` choices. ``auto`` sniffs the document shape.
_ADAPTER_CHOICES: Final[tuple[str, ...]] = (
    "auto",
    "canonical",
    *sorted(ADAPTERS),
)


class _UsageError(Exception):
    """A problem with what the user asked for, not with the plan's contents."""


class _Parser(argparse.ArgumentParser):
    """``ArgumentParser`` that exits with :data:`EXIT_USAGE` instead of ``2``.

    argparse hard-codes ``2`` for malformed arguments, which would be
    indistinguishable from "the verification run was invalid". Callers must be
    able to tell a typo from an untrustworthy result.
    """

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(EXIT_USAGE, f"{self.prog}: error: {message}\n")


def _package_version() -> str:
    try:
        return version("tripverify")
    except PackageNotFoundError:  # pragma: no cover - source checkout only
        return "unknown"


# ---------------------------------------------------------------------------
# argument parsing
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level parser (exposed for tests and documentation)."""
    parser = _Parser(
        prog="tripverify",
        description=(
            "Verify a travel itinerary against the registered constraint "
            "checkers using five-state verdict semantics."
        ),
    )
    subcommands = parser.add_subparsers(dest="command")

    # Both numbers, because neither identifies a verdict on its own: two
    # releases can share verdict semantics, and a semantics change
    # invalidates comparisons that a version bump does not.
    parser.add_argument(
        "--version",
        action="version",
        version=f"tripverify {_package_version()} ({SEMANTICS_VERSION})",
    )

    verify = subcommands.add_parser(
        "verify",
        parents=[],
        help="verify one plan file and report verdicts plus aggregation",
        description=(
            "Verify one plan file. The judgement kernel makes no network "
            "calls and consults no LLM: the same input always yields the "
            "same output. All three pass-rate conventions (strict, lenient, "
            "scoped) are always reported together."
        ),
        epilog=(
            "exit codes:\n"
            "  0   clean run, nothing VIOLATED (UNDECIDABLE and "
            "NOT_APPLICABLE do not fail)\n"
            "  1   at least one constraint returned VIOLATED\n"
            "  2   run_valid is False (ERROR rate above 1%); outranks 1, "
            "because a run\n"
            "      whose checkers crashed may have missed violations\n"
            "  64  usage error: bad arguments, unreadable plan, or unknown "
            "constraint name\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    verify.add_argument("plan", metavar="PLAN.json", help="path to the plan file")
    verify.add_argument(
        "--constraints",
        metavar="a,b",
        default=None,
        help="comma-separated constraint ids to run (default: all registered)",
    )
    verify.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        dest="output_format",
        help="output format (default: text)",
    )
    verify.add_argument(
        "--adapter",
        choices=_ADAPTER_CHOICES,
        default="auto",
        help="input plan format (default: auto-detect)",
    )
    verify.add_argument(
        "--fixture-id",
        default=None,
        help="fixture identifier recorded in the ruleset hash "
        "(default: the plan file stem)",
    )
    verify.add_argument(
        "--osm-extract",
        default=None,
        dest="osm_extract_id",
        help="OpenStreetMap extract id recorded in the ruleset hash; "
        "omitting it is recorded as null, not as the empty string",
    )
    verify.add_argument(
        "--osrm-params",
        default=None,
        help="OSRM profile / graph parameters recorded in the ruleset hash",
    )

    run = subcommands.add_parser(
        "run",
        help="drive model generations through scaffold-v1 into a resumable ledger",
        description=(
            "Run every (task, model, k) generation of a batch under the frozen "
            "scaffold-v1 protocol, appending one record per generation to the "
            "ledger. Re-running the same command resumes: finished "
            "generations are skipped, harness failures (TRANSPORT_FAIL) are "
            "retried. Requires the runner extra: pip install "
            '"tripverify[runner]".'
        ),
        epilog=(
            "exit codes:\n"
            "  0   every generation in the grid is accounted for\n"
            "  2   at least one TRANSPORT_FAIL remains: the run is incomplete, "
            "re-run to resume\n"
            "  64  usage error: unreadable input, API-key environment "
            "variable unset,\n"
            "      ledger locked, or the runner extra is not installed\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    run.add_argument("tasks", metavar="TASKS.jsonl", help="one Task JSON object per line")
    run.add_argument(
        "--models",
        metavar="MODELS.json",
        required=True,
        help="JSON list of model specs (or an object with a 'models' list); "
        "each names the environment variable that holds its API key",
    )
    run.add_argument(
        "--ledger",
        metavar="OUT.jsonl",
        required=True,
        help="append-only results file; also the resume state",
    )
    run.add_argument(
        "-k", type=int, default=3, help="samples per (task, model) (default: 3)"
    )
    run.add_argument(
        "--concurrency",
        type=int,
        default=10,
        help="maximum simultaneous requests (default: 10)",
    )
    run.add_argument(
        "--force-unlock",
        action="store_true",
        help="remove an existing ledger lock first; only if the run that "
        "made it is known to be dead",
    )
    run.add_argument(
        "--dry-run",
        action="store_true",
        help="validate inputs and credentials, print how many generations "
        "remain after subtracting the ledger, and write nothing",
    )
    run.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        dest="output_format",
        help="output format (default: text)",
    )
    return parser


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


def _read_raw(path_text: str) -> Any:
    path = Path(path_text)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise _UsageError(f"cannot read plan file {path_text!r}: {exc}") from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise _UsageError(f"{path_text!r} is not valid JSON: {exc}") from exc


def _detect_adapter(raw: Any) -> str:
    """Sniff the document shape.

    Canonical is probed first and deliberately: the ChinaTravel adapter is
    tolerant enough to accept a canonical document and quietly return an empty
    itinerary, which would turn a perfectly good plan into a silent zero.
    """
    if not isinstance(raw, dict):
        raise _UsageError(
            "plan file must contain a JSON object, "
            f"got {type(raw).__name__}"
        )
    if "activities" in raw and "days" in raw:
        return "canonical"
    if "itinerary" in raw:
        return "chinatravel"
    if "plan" in raw:
        return "travelplanner"
    raise _UsageError(
        "cannot detect the plan format; pass --adapter explicitly "
        f"(choices: {', '.join(_ADAPTER_CHOICES)})"
    )


def _load_plan(raw: Any, adapter: str) -> tuple[Plan, str, list[str]]:
    """Return ``(plan, adapter_used, lost_fields)``.

    Conversion failures become usage errors rather than tracebacks: a plan the
    adapter cannot read is a problem with the invocation, not a verdict about
    the itinerary, and must never be reported as a score.
    """
    resolved = _detect_adapter(raw) if adapter == "auto" else adapter
    if resolved == "canonical":
        try:
            return Plan.model_validate(raw), resolved, []
        except Exception as exc:
            raise _UsageError(
                f"plan is not a valid canonical plan: {exc}"
            ) from exc
    module = ADAPTERS[resolved]
    try:
        plan, lost = module.to_canonical(raw)
    except Exception as exc:
        raise _UsageError(
            f"the {resolved!r} adapter could not convert this plan: {exc}"
        ) from exc
    return plan, resolved, list(lost)


def _select_constraints(selection: str | None) -> list[Constraint]:
    """Resolve ``--constraints`` against the registry.

    An unknown name is a usage error, never a silently empty selection: a run
    that quietly checked nothing would report a flawless score.
    """
    available = default_constraints()
    if selection is None:
        return available
    wanted = [name.strip() for name in selection.split(",") if name.strip()]
    known = {c.constraint_id: c for c in available}
    listing = ", ".join(sorted(known)) or "(none registered)"
    if not wanted:
        raise _UsageError(
            f"--constraints selected nothing; available: {listing}"
        )
    missing = [name for name in wanted if name not in known]
    if missing:
        raise _UsageError(
            f"unknown constraint(s): {', '.join(missing)}; available: {listing}"
        )
    return [known[name] for name in wanted]


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------


def _jsonable_rate(value: float) -> float | None:
    """``NaN`` -> ``None``.

    An empty denominator is "we could not measure this", which JSON spells
    ``null``. Emitting the bare ``NaN`` token would produce a document that is
    invalid JSON outside Python, and rounding it to ``0.0`` would report
    "nothing was decidable" as "everything failed".
    """
    return None if math.isnan(value) else value


def _aggregation_payload(agg: Aggregation) -> dict[str, Any]:
    return {
        "strict": _jsonable_rate(agg.strict),
        "lenient": _jsonable_rate(agg.lenient),
        "scoped": _jsonable_rate(agg.scoped),
        "decidability_rate": _jsonable_rate(agg.decidability_rate),
        "error_rate": _jsonable_rate(agg.error_rate),
        "run_valid": agg.run_valid,
    }


def _format_rate(value: float) -> str:
    return "n/a" if math.isnan(value) else f"{value:.4f}"


def _render_json(
    report: Report, agg: Aggregation, adapter: str, lost: list[str], exit_code: int
) -> str:
    payload = {
        "plan_id": report.plan_id,
        "semantics_version": report.semantics_version,
        "ruleset_sha256": report.ruleset_sha256,
        "adapter": adapter,
        "lost_fields": lost,
        "verdicts": [verdict.model_dump(mode="json") for verdict in report.verdicts],
        "aggregation": _aggregation_payload(agg),
        "exit_code": exit_code,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)


def _render_text(
    report: Report, agg: Aggregation, adapter: str, lost: list[str], exit_code: int
) -> str:
    lines = [
        f"plan: {report.plan_id}",
        f"adapter: {adapter}",
        f"semantics_version: {report.semantics_version}",
        f"ruleset_sha256: {report.ruleset_sha256}",
    ]
    if lost:
        lines.append(f"lost_fields ({len(lost)}): {', '.join(lost)}")
    lines.append("")
    lines.append("verdicts:")
    if not report.verdicts:
        lines.append("  (none -- no constraints ran)")
    for verdict in report.verdicts:
        lines.append(f"  [{verdict.state}] {verdict.constraint_id}")
        lines.append(f"      {verdict.evidence.rationale}")
    lines.extend(
        [
            "",
            "aggregation (all three conventions are reported; "
            "'n/a' means an empty denominator, not zero):",
            f"  strict            {_format_rate(agg.strict)}   "
            "(UNDECIDABLE counts as failure)",
            f"  lenient           {_format_rate(agg.lenient)}   "
            "(UNDECIDABLE counts as pass)",
            f"  scoped            {_format_rate(agg.scoped)}   "
            "(UNDECIDABLE excluded from denominator)",
            f"  decidability      {_format_rate(agg.decidability_rate)}",
            f"  error_rate        {_format_rate(agg.error_rate)}",
            f"  run_valid         {agg.run_valid}",
            "",
            f"exit code: {exit_code}",
        ]
    )
    return "\n".join(lines)


def _emit(text: str) -> None:
    """Print ``text``, surviving a console that cannot encode it.

    Plan files carry POI names in any script, while a Windows console may be
    running a legacy code page. Letting ``UnicodeEncodeError`` escape would
    turn a perfectly good verification into a traceback and lose the exit
    code, so unencodable characters are escaped rather than fatal.

    This is the second line of defence. :func:`_use_utf8` has normally already
    switched the stream to UTF-8, after which nothing is unencodable; the
    escape path remains for streams that refused to be reconfigured.
    """
    try:
        print(text)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        safe = text.encode(encoding, errors="backslashreplace").decode(
            encoding, errors="replace"
        )
        print(safe)


def _exit_code(report: Report, agg: Aggregation) -> int:
    if not agg.run_valid:
        # Checked first on purpose: an untrustworthy run must not be reported
        # as a mere violation, because it may equally have missed some.
        return EXIT_RUN_INVALID
    if any(v.state is VerdictState.VIOLATED for v in report.verdicts):
        return EXIT_VIOLATION
    return EXIT_OK


# ---------------------------------------------------------------------------
# console encoding
# ---------------------------------------------------------------------------

#: Encoding labels that already mean UTF-8, normalised to lower case with
#: ``-`` and ``_`` stripped. ``cp65001`` is the Windows console's own name for
#: it.
_UTF8_LABELS: Final[frozenset[str]] = frozenset({"utf8", "cp65001"})


def _use_utf8(stream: object) -> bool:
    """Make one text stream encode UTF-8, if it is a stream that can.

    A Windows console runs a legacy code page by default (``cp936``,
    ``cp1252``, ...), and a POI name outside that page is then either mangled
    or fatal. ``TextIOWrapper.reconfigure`` switches the encoding *in place*,
    which matters: rebinding ``sys.stdout`` to a fresh wrapper would orphan
    any reference a caller or test harness already holds.

    Returns ``True`` when the stream is known to be UTF-8 afterwards. Four
    situations are tolerated rather than raised, because an encoding
    adjustment must never be the thing that fails a verification run:

    * the stream has no ``reconfigure`` -- it was redirected to a ``StringIO``,
      a capture object, or some other file-like substitute, whose encoding is
      its owner's business and not ours;
    * it already encodes UTF-8 -- reconfiguring would be a no-op that can
      still reset buffering options its owner chose, so it is skipped and
      reported as success;
    * ``reconfigure`` rejects the call -- a detached, closed or read-only
      stream raises ``ValueError`` or ``OSError``;
    * the call succeeds but the object is a stand-in that does not actually
      report UTF-8, in which case the caller learns the truth from the
      return value.

    Either way :func:`_emit` still guards the write itself, so a ``False``
    result degrades to escaped characters rather than a traceback.
    """
    if _is_utf8(stream):
        return True
    reconfigure = getattr(stream, "reconfigure", None)
    if not callable(reconfigure):
        return False
    try:
        reconfigure(encoding="utf-8", errors="backslashreplace")
    except (AttributeError, OSError, TypeError, ValueError):
        return False
    return _is_utf8(stream)


def _is_utf8(stream: object) -> bool:
    encoding = getattr(stream, "encoding", None)
    if not isinstance(encoding, str):
        return False
    return encoding.lower().replace("-", "").replace("_", "") in _UTF8_LABELS


def _use_utf8_for_console() -> None:
    """Apply :func:`_use_utf8` to both standard streams.

    ``stderr`` is included because usage errors name the plan file, whose path
    may itself be non-ASCII.
    """
    for stream in (sys.stdout, sys.stderr):
        _use_utf8(stream)


# ---------------------------------------------------------------------------
# command
# ---------------------------------------------------------------------------


def _run_verify(args: argparse.Namespace) -> int:
    raw = _read_raw(args.plan)
    plan, adapter, lost = _load_plan(raw, args.adapter)
    constraints = _select_constraints(args.constraints)

    verdicts = verify_all(plan, providers={}, constraints=constraints)
    plan_id = Path(args.plan).stem
    digest = ruleset_sha256(
        ruleset=[c.constraint_id for c in constraints],
        fixture_id=args.fixture_id if args.fixture_id is not None else plan_id,
        code_version=f"tripverify {_package_version()}",
        osm_extract_id=args.osm_extract_id,
        osrm_params=args.osrm_params,
    )
    report = Report(plan_id=plan_id, verdicts=verdicts, ruleset_sha256=digest)
    agg = aggregate(report)
    code = _exit_code(report, agg)

    render = _render_json if args.output_format == "json" else _render_text
    _emit(render(report, agg, adapter, lost, code))
    return code


# ---------------------------------------------------------------------------
# run command
# ---------------------------------------------------------------------------

#: Read timeout per request. A completion of up to 8192 tokens from a slow
#: gateway routinely outlasts httpx's 5 s default, and a timeout is recorded
#: as a (retried) harness failure, so a too-short value only wastes spend.
_HTTP_TIMEOUT_S: Final[float] = 300.0
_HTTP_CONNECT_TIMEOUT_S: Final[float] = 15.0

_RUNNER_EXTRA_HINT: Final[str] = 'pip install "tripverify[runner]"'

#: What an environment variable *name* looks like. Anything else in
#: ``api_key_env`` is withheld from messages: a user who pastes the key itself
#: into the field would otherwise see it echoed back as an "unset variable".
_ENV_NAME_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")


def _require_runner() -> None:
    """Import the runner, or fail naming the extra that provides it.

    Done here, inside the handler, and never at module top level: the runner
    needs ``httpx``, and ``tripverify verify`` must keep working on an install
    that does not have it.
    """
    try:
        from tripverify.runner import (  # noqa: F401
            clients,
            driver,
            ledger,
            scaffold,
            summary,
        )
    except ImportError as exc:
        what = f" ({exc.name!r} cannot be imported)" if exc.name else ""
        raise _UsageError(
            f"the 'run' command needs the optional runner dependencies{what}; "
            f"install them with: {_RUNNER_EXTRA_HINT}"
        ) from None


def _read_text(path_text: str, what: str) -> str:
    try:
        return Path(path_text).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise _UsageError(f"cannot read {what} {path_text!r}: {exc}") from exc


def _describe_validation(exc: ValidationError) -> str:
    """Field paths and messages only, never the offending input.

    pydantic's default text quotes ``input_value``. For a models file that is
    exactly where a pasted API key would be echoed to the terminal.
    """
    parts = [
        f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}"
        for err in exc.errors(include_input=False, include_url=False)[:5]
    ]
    return "; ".join(parts)


def _load_tasks(path_text: str) -> list[Task]:
    from tripverify.runner.scaffold import Task

    text = _read_text(path_text, "tasks file")
    tasks: list[Task] = []
    # Split on "\n" only. ``str.splitlines`` also breaks on U+2028, U+0085 and
    # friends, which JSON leaves raw inside strings and which would cut a
    # task in two.
    for lineno, line in enumerate(text.split("\n"), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            tasks.append(Task.model_validate_json(line))
        except ValidationError as exc:
            raise _UsageError(
                f"{path_text}:{lineno}: {_describe_validation(exc)}"
            ) from None
    if not tasks:
        raise _UsageError(f"tasks file {path_text!r} contains no tasks")
    return tasks


def _load_models(path_text: str) -> list[ModelSpec]:
    from tripverify.runner.clients import ModelSpec

    try:
        raw = json.loads(_read_text(path_text, "models file"))
    except json.JSONDecodeError as exc:
        raise _UsageError(f"{path_text!r} is not valid JSON: {exc}") from exc
    entries = raw.get("models") if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        raise _UsageError(
            f"{path_text!r} must hold a JSON list of model specs, "
            "or an object with a 'models' list"
        )
    specs: list[ModelSpec] = []
    for index, entry in enumerate(entries, start=1):
        try:
            specs.append(ModelSpec.model_validate(entry))
        except ValidationError as exc:
            raise _UsageError(
                f"{path_text}: model #{index}: {_describe_validation(exc)}"
            ) from None
    if not specs:
        raise _UsageError(f"models file {path_text!r} lists no models")
    ids = [spec.model_id for spec in specs]
    duplicated = sorted({i for i in ids if ids.count(i) > 1})
    if duplicated:
        # Clients are keyed by model id; a repeat would silently drop one
        # and shrink the grid.
        raise _UsageError(
            f"duplicate model_id in {path_text!r}: {', '.join(duplicated)}"
        )
    return specs


def _require_keys(specs: Sequence[ModelSpec]) -> None:
    """Fail, naming every unset key variable, before any request is made.

    Only variable *names* are ever reported; no value is read into a message.
    """
    unset: list[str] = []
    malformed: list[str] = []
    for spec in specs:
        name = spec.api_key_env
        if not _ENV_NAME_RE.fullmatch(name):
            malformed.append(spec.model_id)
        elif not os.environ.get(name) and name not in unset:
            unset.append(name)
    problems: list[str] = []
    if unset:
        problems.append(
            "API key environment variable(s) not set or empty: " + ", ".join(unset)
        )
    if malformed:
        problems.append(
            "api_key_env is not a valid environment variable name for model(s) "
            + ", ".join(malformed)
            + " (value withheld; it must be the NAME of the variable, "
            "never the key itself)"
        )
    if problems:
        raise _UsageError("; ".join(problems))


def _effective_records(
    records: Sequence[GenerationRecord], keys: set[str]
) -> list[GenerationRecord]:
    """One record per grid key: the current state of each generation.

    The ledger is append-only, so a key repaired by a resume still holds its
    old ``TRANSPORT_FAIL`` line. Summarising every line would report that
    superseded failure as live. A later non-failure replaces an earlier
    record; a failure never displaces a real answer.
    """
    from tripverify.runner.outcome import Outcome

    best: dict[str, GenerationRecord] = {}
    for record in records:
        if record.cache_key not in keys:
            continue
        current = best.get(record.cache_key)
        if (
            current is None
            or record.outcome is not Outcome.TRANSPORT_FAIL
            or current.outcome is Outcome.TRANSPORT_FAIL
        ):
            best[record.cache_key] = record
    return list(best.values())


async def _drive(
    tasks: Sequence[Task],
    specs: Sequence[ModelSpec],
    ledger: Ledger,
    config: RunConfig,
) -> RunStats:
    import httpx

    from tripverify.runner.clients import ModelClient, OpenAICompatibleClient
    from tripverify.runner.driver import run_batch

    timeout = httpx.Timeout(_HTTP_TIMEOUT_S, connect=_HTTP_CONNECT_TIMEOUT_S)
    limits = httpx.Limits(max_connections=config.concurrency)
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as http:
        clients: dict[str, ModelClient] = {
            spec.model_id: OpenAICompatibleClient(spec, http) for spec in specs
        }
        return await run_batch(tasks, clients, ledger, config)


def _dry_run_payload(
    tasks: Sequence[Task],
    specs: Sequence[ModelSpec],
    k: int,
    items: Sequence[_Item],
    todo: Sequence[_Item],
) -> dict[str, Any]:
    from tripverify.runner.scaffold import PARSE_RETRIES

    by_model = {spec.model_id: 0 for spec in specs}
    for item in todo:
        by_model[item.model_id] += 1
    return {
        "dry_run": True,
        "tasks": len(tasks),
        "models": [spec.model_id for spec in specs],
        "k": k,
        "total_generations": len(items),
        "already_done": len(items) - len(todo),
        "planned_generations": len(todo),
        "planned_by_model": by_model,
        # One request per generation, one more when the reply does not parse.
        # Transport retries come on top and cannot be predicted.
        "min_requests": len(todo),
        "max_requests_before_transport_retries": len(todo) * (PARSE_RETRIES + 1),
        "exit_code": EXIT_OK,
    }


def _render_dry_run_text(p: dict[str, Any]) -> str:
    lines = [
        "dry run: no request will be made and nothing is written",
        f"tasks: {p['tasks']}  models: {len(p['models'])}  k: {p['k']}",
        f"generations in grid:      {p['total_generations']}",
        f"already done in ledger:   {p['already_done']}",
        f"to run now:               {p['planned_generations']}",
    ]
    for model_id, count in p["planned_by_model"].items():
        lines.append(f"  {model_id}: {count}")
    lines.extend(
        [
            f"requests: at least {p['min_requests']}, at most "
            f"{p['max_requests_before_transport_retries']} before transport "
            "retries",
            "(a reply that does not parse is asked once more; each retried "
            "transport failure adds one request)",
            "",
            f"exit code: {p['exit_code']}",
        ]
    )
    return "\n".join(lines)


def _run_payload(
    tasks: Sequence[Task],
    specs: Sequence[ModelSpec],
    k: int,
    total: int,
    stats: RunStats,
    summary: RunSummary,
    remaining: int,
    code: int,
) -> dict[str, Any]:
    from tripverify.runner.outcome import Outcome

    return {
        "dry_run": False,
        "tasks": len(tasks),
        "models": [spec.model_id for spec in specs],
        "k": k,
        "total_generations": total,
        "this_run": {
            "attempted": stats.attempted,
            "skipped": stats.skipped,
            "by_outcome": {o.value: stats.by_outcome[o] for o in Outcome},
        },
        "ledger": {
            "total": summary.total,
            "by_outcome": {o.value: n for o, n in summary.by_outcome.items()},
            "by_model": {
                model: {o.value: n for o, n in counts.items()}
                for model, counts in summary.by_model.items()
            },
            "parse_fail_rate": _jsonable_rate(summary.parse_fail_rate),
            "refusal_rate": _jsonable_rate(summary.refusal_rate),
            "transport_fail_rate": _jsonable_rate(summary.transport_fail_rate),
            "prompt_tokens": summary.prompt_tokens,
            "completion_tokens": summary.completion_tokens,
        },
        "remaining": remaining,
        "exit_code": code,
    }


def _rate_text(value: float | None) -> str:
    return "n/a" if value is None else _format_rate(value)


def _render_run_text(p: dict[str, Any]) -> str:
    this_run = p["this_run"]
    ledger = p["ledger"]
    lines = [
        f"tasks: {p['tasks']}  models: {len(p['models'])}  k: {p['k']}",
        f"generations in grid: {p['total_generations']}",
        "",
        f"this run: attempted {this_run['attempted']}, "
        f"skipped {this_run['skipped']} (already in the ledger)",
    ]
    lines.extend(f"  {name:<15} {n}" for name, n in this_run["by_outcome"].items())
    lines.extend(
        [
            "",
            "current state of the grid (one record per generation; a failure "
            "since repaired is not counted):",
        ]
    )
    lines.extend(f"  {name:<15} {n}" for name, n in ledger["by_outcome"].items())
    lines.extend(
        [
            f"  parse_fail_rate     {_rate_text(ledger['parse_fail_rate'])}"
            "   (of model-attributable records)",
            f"  refusal_rate        {_rate_text(ledger['refusal_rate'])}"
            "   (of model-attributable records)",
            f"  transport_fail_rate {_rate_text(ledger['transport_fail_rate'])}"
            "   (of all records; run health, not the model)",
            f"  tokens              {ledger['prompt_tokens']} prompt, "
            f"{ledger['completion_tokens']} completion",
            "",
        ]
    )
    if p["remaining"]:
        lines.append(
            f"INCOMPLETE: {p['remaining']} generation(s) still lack a model "
            "answer (TRANSPORT_FAIL). Re-run the same command to resume."
        )
    else:
        lines.append("complete: every generation in the grid is accounted for.")
    lines.extend(["", f"exit code: {p['exit_code']}"])
    return "\n".join(lines)


def _run_run(args: argparse.Namespace) -> int:
    """Handle ``tripverify run``.

    Order matters: every cheap check that can fail runs before the first
    request and before anything is written, so a typo or a missing credential
    costs seconds, not a thousand generations. The lock is taken last, so a
    failed validation leaves no lock file behind.

    Exit ``2`` is decided from the grid's *current* state: a key is
    outstanding only if it has no non-``TRANSPORT_FAIL`` record. Counting
    ``TRANSPORT_FAIL`` lines in the ledger would keep failing a batch whose
    failures a resume has already repaired.
    """
    _require_runner()
    from tripverify.runner.driver import RunConfig, _build_items, _done_keys
    from tripverify.runner.ledger import Ledger, LedgerLocked
    from tripverify.runner.summary import summarise

    try:
        config = RunConfig(concurrency=args.concurrency, k=args.k)
    except ValueError as exc:
        raise _UsageError(str(exc)) from None
    tasks = _load_tasks(args.tasks)
    specs = _load_models(args.models)
    # Also under --dry-run: a rehearsal must fail where the real run would.
    _require_keys(specs)

    ledger = Ledger(Path(args.ledger))
    # ``_build_items`` and ``_done_keys`` are the driver's own. Reusing them,
    # rather than restating them, keeps this count identical to what
    # ``run_batch`` will actually do.
    items = _build_items(tasks, [spec.model_id for spec in specs], config.k)

    if args.dry_run:
        done = _done_keys(ledger)
        todo = [item for item in items if item.key not in done]
        dry = _dry_run_payload(tasks, specs, config.k, items, todo)
        _emit(
            json.dumps(dry, ensure_ascii=False, indent=2, allow_nan=False)
            if args.output_format == "json"
            else _render_dry_run_text(dry)
        )
        return EXIT_OK

    try:
        ledger.acquire_lock(force=args.force_unlock)
    except LedgerLocked as exc:  # the message names the lock file
        raise _UsageError(str(exc)) from None
    try:
        stats = asyncio.run(_drive(tasks, specs, ledger, config))
        done = _done_keys(ledger)
        remaining = sum(1 for item in items if item.key not in done)
        effective = _effective_records(
            ledger.read_all(), {item.key for item in items}
        )
    finally:
        ledger.release_lock()

    # Exit 2 here means "incomplete, resume me". It is the number ``verify``
    # uses for an untrustworthy run, and shares the constant.
    code = EXIT_RUN_INVALID if remaining else EXIT_OK
    payload = _run_payload(
        tasks, specs, config.k, len(items), stats, summarise(effective), remaining, code
    )
    _emit(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
        if args.output_format == "json"
        else _render_run_text(payload)
    )
    return code


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Returns the process exit code; see the module docstring."""
    _use_utf8_for_console()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_usage(sys.stderr)
        print("tripverify: error: a subcommand is required", file=sys.stderr)
        return EXIT_USAGE
    try:
        if args.command == "run":
            return _run_run(args)
        return _run_verify(args)
    except _UsageError as exc:
        print(f"tripverify: error: {exc}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
