"""``tripverify`` command line interface.

Usage
-----

::

    tripverify verify PLAN.json [--constraints a,b] [--format json|text]
                                [--adapter canonical|chinatravel|travelplanner]
                                [--osm-extract ID] [--osrm-params PARAMS]

Reads one itinerary, runs the registered constraint checkers against it with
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
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Final, NoReturn

from tripverify.adapters import ADAPTERS
from tripverify.aggregate import Aggregation, aggregate
from tripverify.constraints.base import Constraint, default_constraints, verify_all
from tripverify.hashing import ruleset_sha256
from tripverify.models import Plan
from tripverify.verdict import SEMANTICS_VERSION, Report, VerdictState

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
        return _run_verify(args)
    except _UsageError as exc:
        print(f"tripverify: error: {exc}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
