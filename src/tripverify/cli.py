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
    tripverify repair PLAN.json [--format text|json] [--max-seconds 10]
                                [--seed 0] [--weights W.json] [--explain-only]
                                [--adapter canonical|chinatravel|travelplanner]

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
``3``  ``repair`` only: what it was about to tell you does not hold up when
       checked. See below.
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

``repair`` reuses the numbers once more (see :func:`_run_repair`): ``0`` a repair
that is proven minimal, or a plan that needed none; ``1`` no edit set can fix
the plan, and a conflict core is printed instead of a repair; ``2`` the run
itself proves nothing -- the solver stopped at its time limit, so the repair is
not proven minimal, or nothing was decided at all; ``3`` the kernel does not
back up what the command was about to say, in either direction -- a repaired
plan on which a *modelled* constraint is still ``VIOLATED``, or a conflict core
for a plan on which no modelled constraint is ``VIOLATED`` at all; ``64`` bad
usage, including the ``repair`` extra not being installed; and ``70``
(``EX_SOFTWARE``) an internal error in the repair model, which is never the
user's input and so never one of the numbers above.

``3`` is always a disagreement between the CP-SAT statement of a rule in
:mod:`tripverify.repair.model` and the kernel's statement of the same rule, and
so always our defect rather than the user's. It and ``70`` are still two
numbers: ``70`` prints nothing and has no result to show, while a divergence
prints the complete report -- the edits or the core, the exclusions and every
re-verification verdict -- because that is what a bug report needs. Like
``run``, ``repair`` imports its solver lazily, inside its handler.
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
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, NoReturn

from pydantic import ValidationError

from tripverify.adapters import ADAPTERS
from tripverify.aggregate import (
    Aggregation,
    ElementAggregation,
    aggregate,
    aggregate_elements,
)
from tripverify.constraints.base import Constraint, default_constraints, verify_all
from tripverify.hashing import ruleset_sha256
from tripverify.models import Plan
from tripverify.verdict import SEMANTICS_VERSION, Report, Verdict, VerdictState

if TYPE_CHECKING:
    # Typing only. Importing these at runtime would pull ``httpx`` (runner) or
    # ``ortools`` (repair) into every ``tripverify verify`` invocation; see
    # :func:`_require_runner` and :func:`_require_repair`.
    from tripverify.repair.core import Conflict
    from tripverify.repair.edits import Exclusion, RepairResult
    from tripverify.repair.model import RepairModel
    from tripverify.repair.weights import EditWeights
    from tripverify.runner.clients import ModelSpec
    from tripverify.runner.driver import RunConfig, RunStats, _Item
    from tripverify.runner.ledger import Ledger
    from tripverify.runner.outcome import GenerationRecord
    from tripverify.runner.scaffold import Task
    from tripverify.runner.summary import RunSummary

__all__ = [
    "EXIT_DIVERGENCE",
    "EXIT_INTERNAL",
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
#: ``repair`` only: what the command was about to say does not hold up. Either
#: a modelled constraint is still ``VIOLATED`` on the plan it repaired, or no
#: modelled constraint is ``VIOLATED`` on a plan it proved unrepairable. Both
#: are one disagreement between the CP-SAT statement of a rule and the
#: kernel's, read from the two opposite ends.
#:
#: Its own number rather than one of the others, because every other one would
#: lie about whose defect it is: ``1`` is a finding about the user's plan,
#: ``2`` says the run established nothing (this run established something very
#: definite), ``64`` is bad usage, and ``70`` is this CLI's "we crashed and
#: printed nothing" -- whereas a divergence prints the whole report, which the
#: user needs in order to report it. It outranks ``0``, ``1`` and ``2``: a
#: repair that is not proven minimal *and* does not verify is first of all a
#: repair that does not verify, and an unconfirmed conflict core must not go
#: on the record as ``1``, a finding against an itinerary.
EXIT_DIVERGENCE: Final[int] = 3
#: Usage error (``EX_USAGE``), kept distinct from :data:`EXIT_RUN_INVALID`.
EXIT_USAGE: Final[int] = 64
#: A defect in tripverify itself (``EX_SOFTWARE``). Kept apart from every other
#: code on purpose: an uncaught Python exception exits ``1``, which ``repair``
#: uses for "this plan cannot be fixed", and "infeasible" must never be
#: confusable with "we are broken".
EXIT_INTERNAL: Final[int] = 70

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

    repair = subcommands.add_parser(
        "repair",
        help="find the cheapest edits that make a plan verify, or say why none can",
        description=(
            "Find the smallest set of edits (shift a time, change a day, drop "
            "a stop) that makes a plan satisfy the time and budget "
            "requirements. If no edit set can, print the conflict core -- the "
            "requirements that cannot hold together -- instead. Activities "
            "whose start, end or price is unknown cannot be considered; they "
            "are listed, never guessed at. The prices of the edits are a "
            "modelling choice and are always printed. Requires the repair "
            'extra: pip install "tripverify[repair]".'
        ),
        epilog=(
            "exit codes:\n"
            "  0   repaired (proven minimal), or the plan needed no edits\n"
            "  1   no set of edits can fix the plan; a conflict core is "
            "printed instead\n"
            "  2   the solver stopped at its time limit: the repair is not "
            "proven minimal,\n"
            "      or nothing was decided\n"
            "  64  usage error: unreadable plan or weights file, bad "
            "arguments, or the\n"
            "      repair extra is not installed\n"
            "  70  internal error in the repair model (not your input)\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    repair.add_argument("plan", metavar="PLAN.json", help="path to the plan file")
    repair.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        dest="output_format",
        help="output format (default: text)",
    )
    repair.add_argument(
        "--adapter",
        choices=_ADAPTER_CHOICES,
        default="auto",
        help="input plan format (default: auto-detect)",
    )
    repair.add_argument(
        "--max-seconds",
        type=float,
        default=10.0,
        metavar="S",
        help="time limit for each solve (the repair, and separately the "
        "conflict explanation); default: 10",
    )
    repair.add_argument(
        "--seed",
        type=int,
        default=0,
        help="solver random seed, recorded in the output (default: 0)",
    )
    repair.add_argument(
        "--weights",
        metavar="W.json",
        default=None,
        help="JSON object overriding what each edit costs: shift_per_minute, "
        "change_day, drop_activity, grid_minutes. The defaults are a "
        "modelling choice, not a measurement",
    )
    repair.add_argument(
        "--explain-only",
        action="store_true",
        help="skip the repair; print only the conflict core, i.e. why the "
        "stops cannot all stay, for when you want to know what is wrong "
        "rather than what to change",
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


def _element_payload(elem: ElementAggregation) -> dict[str, Any]:
    return {
        "unit": "one (constraint, activity) judgement",
        "satisfied": elem.satisfied,
        "violated": elem.violated,
        "undecidable": elem.undecidable,
        "strict": _jsonable_rate(elem.strict),
        "lenient": _jsonable_rate(elem.lenient),
        "scoped": _jsonable_rate(elem.scoped),
        "counted": elem.counted,
        "not_counted": elem.not_counted,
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
        "element_aggregation": _element_payload(aggregate_elements(report)),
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
        ]
    )
    elem = aggregate_elements(report)
    lines.extend(
        [
            "element level (one judgement per activity, activity-scope "
            "constraints only; compare plans by the counts, not the rates --"
            " a rate divides by the activity count this plan chose):",
            f"  counts            {elem.satisfied} satisfied, "
            f"{elem.violated} violated, {elem.undecidable} undecidable",
            f"  strict            {_format_rate(elem.strict)}",
            f"  lenient           {_format_rate(elem.lenient)}",
            f"  scoped            {_format_rate(elem.scoped)}",
            "  not counted       "
            + (", ".join(elem.not_counted) if elem.not_counted else "(none)"),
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
    """The current state of each generation, restricted to this run's grid.

    Two separate filters, and they answer different questions. Membership in
    ``keys`` drops records belonging to a grid this invocation did not ask
    for — a ledger shared between a 566-item run and a 30-item pilot holds
    both. Collapsing supersedes a ``TRANSPORT_FAIL`` that a later resume
    repaired, and is :func:`~tripverify.runner.summary.current_records`, so
    the CLI and any library caller agree on what "one generation" means.
    """
    from tripverify.runner.summary import current_records

    return current_records([r for r in records if r.cache_key in keys])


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


# ---------------------------------------------------------------------------
# repair command
# ---------------------------------------------------------------------------

_REPAIR_EXTRA_HINT: Final[str] = 'pip install "tripverify[repair]"'

#: The constraints :mod:`tripverify.repair.model` restates as CP-SAT
#: expressions, and therefore the only ones a repair makes any claim about.
#:
#: Copied from that module's docstring ("What the kernel checks, as encoded
#: here") rather than derived from :func:`default_constraints`, which is the
#: whole point: the registry grows, the model does not grow with it, and a
#: newly registered constraint must not silently become something the solver
#: is held to. ``logical_consistency``, ``required_poi``,
#: ``transit_feasibility``, ``opening_hours`` and ``budget_conformance`` are
#: all outside it -- the last two because the model reads ``plan.budget`` and
#: has no provider, so neither could be encoded even in principle here.
#:
#: Pinned equal to ``MODELLED_CONSTRAINTS`` in ``tests/repair/test_roundtrip.py``
#: by a test there and back: the round trip that file asserts over generated
#: plans and the one this command runs over the user's must be the same round
#: trip, or the command would be weaker than the suite it replaces.
_MODELLED_CONSTRAINTS: Final[frozenset[str]] = frozenset(
    {"temporal_consistency", "budget_total"}
)

#: A repair the checker rejects: a modelled constraint is still ``VIOLATED``
#: on the plan the command was about to hand back as repaired.
_NOT_VERIFIED: Final[str] = "repair_not_verified"
#: An infeasibility the checker will not confirm: the solver proved no edit set
#: fixes the plan, but no modelled constraint is ``VIOLATED`` on it. The two
#: kinds are named in the JSON rather than merged, because the first means "do
#: not apply these edits" and the second "do not believe this conflict core".
_NOT_CONFIRMED: Final[str] = "infeasibility_not_confirmed"


@dataclass(frozen=True)
class _CoreView:
    """A conflict core, arranged so that the shape of the conflict is visible.

    A core is a flat list of sentences and, read as one, is complete but not
    an explanation: three ten-hour stops on one day yield six lines, three
    "must stay" and three "must not overlap", which hide that the problem is
    simply "these three do not fit in a day". So the literals are split by
    kind. ``stops`` are the activities the core says would have to stay, each
    with the day and window that make the clash visible; ``requirements`` are
    the rules they cannot all meet. Both keep the model's own order, which is
    plan order, with the budget rule last.
    """

    proven_minimal: bool
    stops: list[dict[str, Any]]
    requirements: list[str]
    labels: list[str]


@dataclass(frozen=True)
class _RoundTrip:
    """The kernel's answer to whatever the repair layer has just claimed.

    ``repair`` makes exactly one of two claims about a plan, and each has its
    own check. Both are the same check really -- *the command verifies its own
    output instead of asserting it* -- and both run against the same list,
    :data:`_MODELLED_CONSTRAINTS`:

    * *"here is a repaired plan"*: nothing the solver models may still be
      ``VIOLATED`` on the plan that came back. :attr:`divergent` names the ones
      that are.
    * *"no set of edits fixes this plan"*: at least one constraint the solver
      models must be ``VIOLATED`` on the plan **as given**.
      :attr:`confirmed_by` names the ones that are, and an empty list means the
      command was about to print a conflict core -- a finding against the
      user's itinerary, exit ``1`` -- that the checker will not stand behind.

    Only ``VIOLATED`` confirms the second claim. ``ERROR`` is "no answer could
    be computed" and ``UNDECIDABLE`` is "nobody could be asked"; neither is
    "this is wrong", and a conflict core says something is wrong. That
    distinction is not pedantry: the one divergence this project has actually
    had was a negative cost, where the kernel answered ``ERROR`` on the budget
    and the solver called the plan unrepairable, so a user would have been told
    their budget requirement could not be met when the checker's answer was
    that it could not judge the budget at all.

    The solver also sometimes claims nothing -- out of time, with neither a
    repair nor a proof -- and then there is no round trip to report.
    ``--explain-only`` is left out too: its model assumes the *keeps* as well,
    so "these stops cannot all stay" is a weaker statement than "this plan
    cannot be repaired" and does not carry the same implication.
    """

    #: ``"repaired"`` or ``"original"`` -- which plan these verdicts describe.
    plan: str
    #: Every registered constraint's verdict, in registry order.
    verdicts: list[Verdict]
    #: Modelled ids still ``VIOLATED`` after a repair. Feasible direction only.
    divergent: list[str]
    #: Modelled ids ``VIOLATED`` on the original, which is what makes an
    #: infeasibility a finding rather than a contradiction. Infeasible only.
    confirmed_by: list[str]
    #: :data:`_NOT_VERIFIED`, :data:`_NOT_CONFIRMED`, or ``None`` when the two
    #: statements of every modelled rule agree.
    divergence: str | None


@dataclass(frozen=True)
class _RepairReport:
    """Everything ``repair`` prints, text or JSON, in one place."""

    plan_id: str
    adapter: str
    lost: list[str]
    weights: EditWeights
    weights_source: str | None
    seed: int
    max_seconds: float
    explain_only: bool
    solver_version: str
    #: CLEAN, REPAIRED, INFEASIBLE, CONFLICT, NO_CONFLICT or UNDECIDED.
    state: str
    exclusions: list[Exclusion]
    result: RepairResult | None
    conflict: _CoreView | None
    #: The round trip, or ``None`` when the command claimed nothing to check.
    round_trip: _RoundTrip | None
    #: Why a conflict core is absent when one was expected, in a sentence.
    note: str | None
    code: int


class _InternalError(Exception):
    """A defect in tripverify's repair model; never caused by the user's input."""


def _require_repair() -> None:
    """Import the solver, or fail naming the extra that provides it.

    Inside the handler and never at module top level: ``ortools`` is a quarter
    of a gigabyte that ``tripverify verify`` must not need. Only a missing
    *solver* is reported as a missing extra; any other ``ImportError`` is a
    defect here and is allowed to surface as one.
    """
    try:
        from tripverify.repair import core, model, solve  # noqa: F401
    except ImportError as exc:
        if exc.name is None or exc.name.split(".")[0] != "ortools":
            raise
        raise _UsageError(
            "the 'repair' command needs the optional solver dependency "
            f"({exc.name!r} cannot be imported); install it with: "
            f"{_REPAIR_EXTRA_HINT}"
        ) from None


def _load_weights(path_text: str | None) -> tuple[EditWeights, str | None]:
    """``(weights, source_path)``; ``source_path`` is ``None`` for the defaults."""
    from tripverify.repair.weights import EditWeights

    if path_text is None:
        return EditWeights(), None
    try:
        raw = json.loads(_read_text(path_text, "weights file"))
    except json.JSONDecodeError as exc:
        raise _UsageError(
            f"weights file {path_text!r} is not valid JSON: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise _UsageError(
            f"weights file {path_text!r} must hold a JSON object such as "
            '{"drop_activity": 300}, got ' + type(raw).__name__
        )
    try:
        return EditWeights.model_validate(raw), path_text
    except ValidationError as exc:
        # An unknown key is an error, not a quiet fall-back to the default:
        # a misspelt weight would otherwise change nothing and say nothing.
        raise _UsageError(
            f"weights file {path_text!r}: {_describe_validation(exc)}"
        ) from None


def _hhmm(value: Any) -> str | None:
    return None if value is None else f"{value.hour:02d}:{value.minute:02d}"


def _hours(minutes: int) -> str:
    return f"{minutes // 60}h{minutes % 60:02d}"


def _core_view(conflict: Conflict, rm: RepairModel, plan: Plan) -> _CoreView:
    keep_position = {lit.index: k for k, lit in enumerate(rm.keeps)}
    stops: list[dict[str, Any]] = []
    requirements: list[str] = []
    for index, label in zip(conflict.indices, conflict.labels, strict=True):
        k = keep_position.get(index)
        if k is None:
            requirements.append(label)
            continue
        activity_index = rm.activity_indices[k]
        activity = plan.activities[activity_index]
        stops.append(
            {
                "activity_index": activity_index,
                "poi_name": activity.poi_name,
                "day": activity.day,
                "start": _hhmm(activity.start),
                "end": _hhmm(activity.end),
                "duration_minutes": rm.durations[k],
            }
        )
    return _CoreView(
        proven_minimal=conflict.proven_minimal,
        stops=stops,
        requirements=requirements,
        labels=list(conflict.labels),
    )


def _explain(
    plan: Plan, weights: EditWeights, seed: int, seconds: float
) -> tuple[_CoreView | None, list[Exclusion], str | None]:
    """The conflict core, the model's exclusions, and a note if undecided.

    ``(None, exclusions, None)`` means the model is satisfiable with every stop
    kept: there is nothing to explain. ``(None, exclusions, note)`` means the
    search ran out of time, which is a different statement and is never
    flattened into the first. ``EmptyCoreError`` is deliberately *not* caught
    here; see :func:`_run_repair`.
    """
    from tripverify.repair import core
    from tripverify.repair.model import build

    rm = build(plan, weights)
    try:
        # Looked up on the module, at call time. Each of the two phases of the
        # explanation (decide, then shrink) gets the whole budget.
        conflict = core.extract_conflict(rm, seed, seconds, shrink_seconds=seconds)
    except core.CoreSearchTimeout as exc:
        return None, rm.exclusions, str(exc)
    if not conflict.labels:
        return None, rm.exclusions, None
    return _core_view(conflict, rm, plan), rm.exclusions, None


def _view_of(plan: Plan, weights: EditWeights, result: RepairResult) -> _CoreView:
    """Arrange the core a result already carries, without solving anything.

    The result holds sentences. The model, rebuilt here (it is cheap; only
    solving is not), says which literal each sentence belongs to, and so which
    sentences are "this stop must stay" and which are rules.
    """
    from tripverify.repair.core import Conflict
    from tripverify.repair.model import build

    rm = build(plan, weights)
    index_of = {label: index for index, label in rm.labels.items()}
    missing = [label for label in result.conflict_core if label not in index_of]
    if missing:
        raise _InternalError(
            "the conflict core names a requirement the model does not have: "
            f"{missing[0]!r}"
        )
    conflict = Conflict(
        indices=tuple(index_of[label] for label in result.conflict_core),
        labels=tuple(result.conflict_core),
        proven_minimal=bool(result.conflict_proven_minimal),
    )
    return _core_view(conflict, rm, plan)


def _modelled_violations(plan: Plan) -> tuple[list[Verdict], list[str]]:
    """``(every verdict, the modelled ids that are VIOLATED)``.

    Every registered constraint is run, because a user holding a repair report
    deserves to see what the kernel makes of the whole plan. Only
    :data:`_MODELLED_CONSTRAINTS` is read for a *verdict on the solver*,
    though: the repair layer never claimed to encode `logical_consistency`,
    `required_poi`, `transit_feasibility`, `opening_hours` or
    `budget_conformance`, so neither their agreement nor their disagreement
    says anything about it.

    Only ``VIOLATED`` is collected. ``UNDECIDABLE`` is what `opening_hours` and
    `transit_feasibility` return here, having no provider to ask and no network
    to reach, and ``ERROR`` is a judgement that could not be computed at all.
    Counting either as evidence in either direction is the mistake this whole
    task exists to prevent.
    """
    verdicts = verify_all(plan, providers={}, constraints=default_constraints())
    violated = [
        v.constraint_id
        for v in verdicts
        if v.state is VerdictState.VIOLATED
        and v.constraint_id in _MODELLED_CONSTRAINTS
    ]
    return verdicts, violated


def _verify_the_repair(repaired: Plan) -> _RoundTrip:
    """Check "here is a repaired plan" against the checker that defines it.

    ``repair.model`` is a second statement of ``temporal_consistency`` and
    ``budget_total``, written in CP-SAT and deliberately never reading a
    verdict. Two independent statements of one rule can disagree, and until
    this call existed a disagreement surfaced only when a property test
    happened to draw the plan that exposed it -- never on the plan a user
    actually brought.
    """
    verdicts, violated = _modelled_violations(repaired)
    return _RoundTrip(
        plan="repaired",
        verdicts=verdicts,
        divergent=violated,
        confirmed_by=[],
        divergence=_NOT_VERIFIED if violated else None,
    )


def _confirm_the_infeasibility(original: Plan) -> _RoundTrip:
    """Check "no set of edits fixes this plan" the same way.

    The claim is about the plan *as given*, so that is what is verified; there
    is no repaired plan to read. Unconfirmed, the command is about to print a
    conflict core and exit :data:`EXIT_VIOLATION` -- on the record, a finding
    against the user's itinerary -- for something the checker does not assert.
    """
    verdicts, violated = _modelled_violations(original)
    return _RoundTrip(
        plan="original",
        verdicts=verdicts,
        divergent=[],
        confirmed_by=violated,
        divergence=None if violated else _NOT_CONFIRMED,
    )


def _assemble_repair(args: argparse.Namespace) -> _RepairReport:
    from tripverify.repair import solve

    raw = _read_raw(args.plan)
    plan, adapter, lost = _load_plan(raw, args.adapter)
    weights, source = _load_weights(args.weights)
    seconds: float = args.max_seconds
    seed: int = args.seed
    common: dict[str, Any] = {
        "plan_id": Path(args.plan).stem,
        "adapter": adapter,
        "lost": lost,
        "weights": weights,
        "weights_source": source,
        "seed": seed,
        "max_seconds": seconds,
        "explain_only": args.explain_only,
        "solver_version": version("ortools"),
    }

    if args.explain_only:
        found, exclusions, undecided = _explain(plan, weights, seed, seconds)
        if undecided is not None:
            state, code = "UNDECIDED", EXIT_RUN_INVALID
            reason: str | None = f"feasibility was not decided: {undecided}"
        elif found is None:
            state, code, reason = "NO_CONFLICT", EXIT_OK, None
        else:
            # A core that is not proven minimal is still a proven conflict, so
            # this stays a finding (1). Only the explanation is loose.
            state, code, reason = "CONFLICT", EXIT_VIOLATION, None
        return _RepairReport(
            **common,
            state=state,
            exclusions=exclusions,
            result=None,
            conflict=found,
            # ``--explain-only`` assumes the keeps as well, so its answer is
            # "not with every stop kept", which does not imply the plan is
            # broken. See :class:`_RoundTrip`.
            round_trip=None,
            note=reason,
            code=code,
        )

    result = solve.repair(plan, weights, max_seconds=seconds, seed=seed)
    if result.feasible:
        if result.repaired_plan is None:  # pragma: no cover - model-validated
            raise _InternalError(
                "a feasible repair came back without a repaired_plan"
            )
        trip = _verify_the_repair(result.repaired_plan)
        # Exit 2 when the cost was not proven optimal: the repair works, but
        # "the smallest" was not shown and must not read as a clean success.
        # A divergence outranks both: a repair that does not verify is not a
        # repair, whether or not it was the cheapest one.
        if trip.divergence is not None:
            code = EXIT_DIVERGENCE
        else:
            code = EXIT_OK if result.proven_minimal else EXIT_RUN_INVALID
        return _RepairReport(
            **common,
            state="REPAIRED" if result.edits else "CLEAN",
            exclusions=result.exclusions,
            result=result,
            conflict=None,
            round_trip=trip,
            note=None,
            code=code,
        )
    if result.status != "INFEASIBLE":
        # Out of time with nothing found: neither a repair nor a proof.
        return _RepairReport(
            **common,
            state="UNDECIDED",
            exclusions=result.exclusions,
            result=result,
            conflict=None,
            # Neither a repair nor a proof: the command claims nothing here, so
            # there is no claim to check. ``None`` rather than an empty round
            # trip, which would read as one that came back clean.
            round_trip=None,
            note=None,
            code=EXIT_RUN_INVALID,
        )

    # The library explains an infeasible result itself; nothing is solved again
    # here. Either there is a core, or ``conflict_unavailable`` says the
    # explanation ran out of time (infeasibility is proven either way), and
    # that is printed in place of the core rather than left out.
    view: _CoreView | None = None
    note: str | None = None
    if result.conflict_core:
        view = _view_of(plan, weights, result)
    else:
        note = f"explanation unavailable: {result.conflict_unavailable}"
    # Infeasibility is proven whether or not it could be explained, so the
    # claim stands either way and is checked either way.
    trip = _confirm_the_infeasibility(plan)
    return _RepairReport(
        **common,
        state="INFEASIBLE",
        exclusions=result.exclusions,
        result=result,
        conflict=view,
        round_trip=trip,
        note=note,
        code=EXIT_VIOLATION if trip.divergence is None else EXIT_DIVERGENCE,
    )


def _conflict_payload(view: _CoreView | None) -> dict[str, Any] | None:
    if view is None:
        return None
    return {
        "proven_minimal": view.proven_minimal,
        "stops": view.stops,
        "requirements": view.requirements,
        "labels": view.labels,
    }


def _reverification_payload(r: _RepairReport) -> dict[str, Any] | None:
    """The round trip as JSON, or ``None`` when the command claimed nothing.

    ``verdicts`` is a mapping and not a list of full :class:`Verdict`
    documents: ``repair`` answers "does what I am telling you hold up", and a
    caller who wants the evidence runs ``tripverify verify`` on the plan, which
    is the command that reports it. ``modelled`` is included so ``divergent``
    and ``confirmed_by`` can be read without consulting the source, and
    ``divergence`` names *which* invariant broke rather than leaving a consumer
    to infer it from two list lengths and a direction.
    """
    trip = r.round_trip
    if trip is None:
        return None
    return {
        "plan": trip.plan,
        "verdicts": {v.constraint_id: v.state.value for v in trip.verdicts},
        "modelled": sorted(_MODELLED_CONSTRAINTS),
        "divergent": trip.divergent,
        "confirmed_by": trip.confirmed_by,
        "divergence": trip.divergence,
    }


def _repair_payload(r: _RepairReport) -> dict[str, Any]:
    return {
        "plan_id": r.plan_id,
        "adapter": r.adapter,
        "lost_fields": r.lost,
        "explain_only": r.explain_only,
        "state": r.state,
        "note": r.note,
        "seed": r.seed,
        "max_seconds": r.max_seconds,
        "solver": "ortools",
        "solver_version": r.solver_version,
        "weights": r.weights.model_dump(mode="json"),
        "weights_source": r.weights_source,
        "exclusions": [e.model_dump(mode="json") for e in r.exclusions],
        "result": r.result.model_dump(mode="json") if r.result is not None else None,
        "conflict": _conflict_payload(r.conflict),
        "reverification": _reverification_payload(r),
        "exit_code": r.code,
    }


def _exclusion_lines(exclusions: Sequence[Exclusion]) -> list[str]:
    """The block that must not be scrolled past.

    An activity the solver could not consider is the repair layer's
    ``UNDECIDABLE``. It is stated before any edit, because a tidy repair that
    does not mention what it never examined is the failure this project
    exists to object to.
    """
    if not exclusions:
        return ["could not be considered: none"]
    activities = len({e.activity_index for e in exclusions})
    lines = [
        "!" * 72,
        f"WARNING -- could not be considered: {len(exclusions)} unknown "
        f"input(s) on {activities} activit{'y' if activities == 1 else 'ies'}",
        "  The solver left these out. This result makes no claim about them; "
        "they are never",
        "  modified, and nothing was assumed in their place.",
    ]
    for e in exclusions:
        lines.append(f"  [#{e.activity_index}] {e.poi_name}  ({e.field} unknown)")
        lines.append(f"      {e.reason}")
    lines.append("!" * 72)
    return lines


def _core_lines(view: _CoreView) -> list[str]:
    total = len(view.labels)
    lines = [
        f"conflict core ({total} item{'' if total == 1 else 's'}): "
        + (
            "this cannot be met by any set of edits."
            if total == 1
            else "these cannot all hold together."
        )
    ]
    if view.proven_minimal:
        lines.append(
            "  Proven minimal: every item below is necessary. Changing any "
            "one of them removes the conflict."
        )
    else:
        lines.append(
            "  NOT PROVEN MINIMAL: the search for a smaller core ran out of "
            "time. This is a real"
        )
        lines.append(
            "  conflict, but some items below may be unnecessary. Raise "
            "--max-seconds to tighten it."
        )
        lines.append("  Every way out still changes at least one of them.")
    if view.stops:
        lines.append(f"  Stops that would all have to stay ({len(view.stops)}):")
        for s in view.stops:
            window = (
                f"{s['start']}-{s['end']} ({_hours(s['duration_minutes'])})"
                if s["start"] and s["end"]
                else "(times unknown)"
            )
            lines.append(
                f"    [#{s['activity_index']}] {s['poi_name']}  "
                f"day {s['day']}  {window}"
            )
    if view.requirements:
        lines.append(
            f"  Requirements they cannot all meet ({len(view.requirements)}):"
        )
        lines.extend(f"    - {text}" for text in view.requirements)
    return lines


def _headline(r: _RepairReport) -> list[str]:
    result = r.result
    if r.state == "CLEAN":
        return [
            "result: no edits needed -- every requirement the solver modelled "
            "already holds."
        ]
    if r.state == "REPAIRED":
        assert result is not None
        count = len(result.edits)
        proof = (
            " (proven minimal: no cheaper repair exists under these weights)"
            if result.proven_minimal
            else ""
        )
        return [
            f"result: {count} edit{'' if count == 1 else 's'}, total cost "
            f"{result.total_cost}{proof}"
        ]
    if r.state == "INFEASIBLE":
        return [
            "result: INFEASIBLE -- no set of edits satisfies every "
            "requirement. A conflict core is printed instead of a repair."
        ]
    if r.state == "CONFLICT":
        return ["result: CONFLICT -- these stops cannot all stay in the plan."]
    if r.state == "NO_CONFLICT":
        return [
            "result: no conflict -- every stop can stay in the plan without "
            "dropping anything.",
            "  That is not a clean bill of health: the plan may still violate "
            "a requirement and need",
            "  edits. Run without --explain-only to find them.",
        ]
    if r.explain_only:
        return [f"result: UNDECIDED -- {r.note}"]
    status = result.status if result is not None else "UNKNOWN"
    return [
        f"result: UNDECIDED -- no repair found within {r.max_seconds:g} s, and "
        f"the plan was not proven infeasible either (status {status}). "
        "Neither a repair nor a conflict core is available; raise "
        "--max-seconds."
    ]


def _divergence_lines(r: _RepairReport) -> list[str]:
    """The block that stops the reader, printed above everything else.

    Louder than the exclusion block on purpose. An exclusion says "this was
    not examined"; a divergence says "what you are about to read is wrong, and
    we are the ones who are wrong". The result is still printed below it,
    because a bug report needs what the solver claimed.
    """
    trip = r.round_trip
    if trip is None or trip.divergence is None:
        return []
    if trip.divergence == _NOT_VERIFIED:
        body = [
            "DIVERGENCE -- the repaired plan does not verify.",
            f"  Still VIOLATED after the edits: {', '.join(trip.divergent)}",
            "  The solver restates that rule in CP-SAT and never reads a "
            "verdict, so there are",
            "  two independent statements of it -- and they disagree. Do not "
            "apply the edits",
            "  below.",
        ]
    else:
        states = ", ".join(
            f"{v.constraint_id} is {v.state}"
            for v in trip.verdicts
            if v.constraint_id in _MODELLED_CONSTRAINTS
        )
        body = [
            "DIVERGENCE -- the conflict core below is not confirmed by the "
            "checker.",
            "  The solver proved that no set of edits can fix this plan, but "
            "the kernel finds",
            "  nothing wrong with it that the solver models: " + states + ".",
            "  ERROR and UNDECIDABLE do not count here. ERROR is a judgement "
            "that could not",
            "  be computed and UNDECIDABLE is a question nobody could be "
            "asked; a conflict",
            "  core says something is wrong, which is a stronger claim than "
            "either. The core",
            "  below is printed for the bug report and is not a finding "
            "against your plan.",
        ]
    return [
        "#" * 72,
        *body,
        "  This is a defect in tripverify, not in your plan. Please report it "
        "with the plan",
        "  and everything printed here.",
        "#" * 72,
    ]


def _reverification_lines(r: _RepairReport) -> list[str]:
    """What the kernel says about the claim the command has just made."""
    trip = r.round_trip
    if trip is None:
        return []
    repaired = trip.plan == "repaired"
    subject = (
        "run again on the repaired plan" if repaired else "run again on the plan as given"
    )
    lines = [f"re-verification (the kernel, {subject}):"]
    if not trip.verdicts:
        lines.append("  (none -- no constraints are registered)")
    for v in trip.verdicts:
        if v.constraint_id not in _MODELLED_CONSTRAINTS:
            scope = "not modelled -- the repair made no claim about it"
        elif v.constraint_id in trip.confirmed_by:
            scope = "modelled by the solver -- confirms the core"
        else:
            scope = "modelled by the solver"
        lines.append(f"  [{v.state}]".ljust(20) + f"{v.constraint_id:<24} {scope}")
    if repaired:
        lines.append(
            "  UNDECIDABLE here means a checker had no provider to ask -- this "
            "command reaches no"
        )
        lines.append(
            "  network either -- and NOT_APPLICABLE that the rule does not "
            "bear on this plan."
        )
        lines.append(
            "  Neither is a failure; both are reported rather than dropped."
        )
        if any(v.state is VerdictState.ERROR for v in trip.verdicts):
            # The two benign states were explained and the one that is not
            # was left to speak for itself, which put an unexplained [ERROR]
            # next to "exit code: 0". ERROR is the state that says a checker
            # was asked to judge and could not, so it is the one a reader most
            # needs a sentence about.
            lines.append(
                "  ERROR is different: a checker was asked to judge and could "
                "not, because the"
            )
            lines.append(
                "  plan states something it cannot reason about -- a cost that "
                "is not a cost, say."
            )
            lines.append(
                "  The repair is still valid for what it claims, but that "
                "constraint was never"
            )
            lines.append(
                "  judged. See the warning above for which input caused it."
            )
    else:
        names = ", ".join(trip.confirmed_by)
        lines.append(
            "  No set of edits fixes this plan, so what was checked is that "
            "claim: at least one"
        )
        lines.append(
            "  constraint the solver models must be VIOLATED on the plan as "
            f"given, and {names}"
        )
        lines.append(
            f"  {'is' if len(trip.confirmed_by) == 1 else 'are'}. The core "
            "above says which requirements cannot hold together; this says "
            "the checker"
        )
        lines.append("  agrees there is something to find.")
    return lines


def _render_repair_text(r: _RepairReport) -> str:
    lines = [f"plan: {r.plan_id}", f"adapter: {r.adapter}"]
    if r.lost:
        lines.append(f"lost_fields ({len(r.lost)}): {', '.join(r.lost)}")
    lines.append("")
    lines.extend(_headline(r))

    result = r.result
    if result is not None and result.feasible and not result.proven_minimal:
        lines.append(
            f"  NOT PROVEN MINIMAL: the solver stopped at its time limit "
            f"(status {result.status}). This repair works, but a cheaper one "
            "may exist. Raise --max-seconds to search further."
        )
    lines.append("")
    # Above the exclusions, which are themselves above the edits: a claim the
    # checker refuses is the one thing more urgent than what was left out.
    divergence = _divergence_lines(r)
    if divergence:
        lines.extend(divergence)
        lines.append("")
    # Before the edits and the core, so it cannot be scrolled past.
    lines.extend(_exclusion_lines(r.exclusions))
    lines.append("")

    if result is not None and result.feasible and result.edits:
        lines.append("edits:")
        for e in result.edits:
            before = e.before if e.before is not None else "?"
            after = e.after if e.after is not None else "(removed)"
            lines.append(
                f"  {e.kind.value:<14} {e.poi_name} [#{e.activity_index}]  "
                f"{before} -> {after}   cost {e.cost}"
            )
        lines.append(f"total cost: {result.total_cost}")
        lines.append("")
    if r.conflict is not None:
        lines.extend(_core_lines(r.conflict))
        lines.append("")
    elif r.state == "INFEASIBLE" and r.note is not None:
        lines.append(f"conflict core: {r.note}")
        lines.append("")
    # After the result, in both directions: it is the check on what was just
    # printed, so it reads as a check and not as part of the finding.
    if r.round_trip is not None:
        lines.extend(_reverification_lines(r))
        lines.append("")

    w = r.weights
    origin = (
        "defaults -- a modelling choice, not a measurement"
        if r.weights_source is None
        else f"from {r.weights_source}"
    )
    lines.append(f"weights ({origin}):")
    lines.append(
        f"  shift {w.shift_per_minute} per minute, change day {w.change_day}, "
        f"drop {w.drop_activity}; start times on a {w.grid_minutes} minute grid"
    )
    took = f", took {result.solve_seconds:.2f} s" if result is not None else ""
    lines.append(
        f"solver: ortools {r.solver_version}, seed {r.seed}, time limit "
        f"{r.max_seconds:g} s per solve{took}"
    )
    lines.extend(["", f"exit code: {r.code}"])
    return "\n".join(lines)


def _run_repair(args: argparse.Namespace) -> int:
    """Handle ``tripverify repair``.

    Exit ``0`` repaired and proven minimal, or already clean. ``1`` infeasible:
    the conflict core replaces the repair. ``2`` the run proves nothing -- the
    repair is not proven minimal, or neither a repair nor infeasibility was
    established in time. ``3`` the kernel does not back up the answer. ``64``
    usage. ``70`` internal error.

    A core that is not proven minimal still exits ``1``: the conflict is
    proven, only its explanation is loose, and ``2`` would hide the finding.
    The looseness is printed beside the core and carried in the JSON.

    Whichever of its two answers the command gives, that answer is checked
    before it is printed (see :class:`_RoundTrip`) rather than asserted --
    which is this library's own argument, applied to its own output. ``3``
    means the check failed: a repaired plan the kernel still calls
    ``VIOLATED``, or a conflict core the kernel will not confirm. It outranks
    ``0``, ``1`` and ``2``.

    ``EmptyCoreError`` means the repair model enforces a requirement outside
    its assumption literals. That is our defect, so it is reported as one
    (``70``, nothing on stdout) rather than as "no explanation available".
    """
    _require_repair()
    from tripverify.repair.core import EmptyCoreError
    from tripverify.repair.solve import InconsistentModelError

    if not (math.isfinite(args.max_seconds) and args.max_seconds > 0):
        raise _UsageError(
            f"--max-seconds must be a positive, finite number, got {args.max_seconds!r}"
        )
    try:
        report = _assemble_repair(args)
    except EmptyCoreError as exc:
        print(
            "tripverify: internal error: empty-core trap. The solver found "
            "the model infeasible but blamed no requirement; this is a "
            "defect in tripverify's repair model, not in your plan. "
            f"Please report it. Detail: {exc}",
            file=sys.stderr,
        )
        return EXIT_INTERNAL
    except (_InternalError, InconsistentModelError) as exc:
        print(f"tripverify: internal error: {exc}", file=sys.stderr)
        return EXIT_INTERNAL

    _emit(
        json.dumps(
            _repair_payload(report), ensure_ascii=False, indent=2, allow_nan=False
        )
        if args.output_format == "json"
        else _render_repair_text(report)
    )
    return report.code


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
        if args.command == "repair":
            return _run_repair(args)
        return _run_verify(args)
    except _UsageError as exc:
        print(f"tripverify: error: {exc}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
