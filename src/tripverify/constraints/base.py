"""Constraint base class, plugin registry, and the ERROR isolation executor.

Three things live here, and the middle one is the reason the module exists.

``Constraint``
    The interface every checker implements: an id plus a pure
    ``check(plan, providers) -> Verdict``.

``run_constraint``
    The isolation boundary. A checker is third-party code: it can raise, it can
    pull from a provider that raises, it can return nonsense. Every one of
    those outcomes is converted into a ``VerdictState.ERROR`` verdict carrying
    the exception type and message in its evidence.

    **It is never converted into ``UNDECIDABLE``.** That conflation is the
    defect this library exists to fix. ``UNDECIDABLE`` is a statement about the
    *data* ("the facts needed to answer are unavailable", whose only legitimate
    source is the ``NoData`` sentinel); ``ERROR`` is a statement about the
    *run* ("something broke"). Folding crashes into ``UNDECIDABLE`` parks bugs
    in a respectable-looking state that the scoped convention drops from the
    denominator entirely — the run looks healthy precisely where it is not.
    ``ERROR`` instead counts towards ``error_rate``, which gates run validity.

``registry`` / ``verify_all``
    Discovery of constraint classes from the ``tripverify.constraints`` entry
    point group, and the batch runner that applies them all to one plan without
    ever letting one bad checker take down the others.
"""

from __future__ import annotations

import abc
import logging
from collections.abc import Mapping, Sequence
from importlib.metadata import entry_points
from typing import ClassVar, Final, Literal, get_args

from tripverify.models import Plan
from tripverify.providers import Provider
from tripverify.verdict import Evidence, Verdict, VerdictState, fold_states

__all__ = [
    "ENTRY_POINT_GROUP",
    "Constraint",
    "Scope",
    "default_constraints",
    "registry",
    "run_constraint",
    "verify_all",
]

_log = logging.getLogger(__name__)

#: Entry point group through which constraint plugins are discovered.
ENTRY_POINT_GROUP: Final[str] = "tripverify.constraints"

_NO_PROVIDERS: Final[Mapping[str, Provider]] = {}

#: The granularity at which a constraint judges a plan. See
#: :attr:`Constraint.scope`.
Scope = Literal["plan", "activity"]

_SCOPES: Final[frozenset[str]] = frozenset(get_args(Scope))

#: Verdict states that carry an element-level breakdown under ``"activity"``.
_ELEMENT_STATES: Final[frozenset[VerdictState]] = frozenset(
    {VerdictState.SATISFIED, VerdictState.VIOLATED, VerdictState.UNDECIDABLE}
)


class Constraint(abc.ABC):
    """A single checkable property of a plan.

    Implementations must be deterministic and side-effect free: the same plan
    and the same provider snapshots must always yield the same verdict. All
    external facts arrive through ``providers`` (pull, never push), and a
    provider answering :data:`~tripverify.providers.NoData` is the only
    legitimate reason to return ``UNDECIDABLE``.

    Subclasses override :attr:`constraint_id` with a stable, human-meaningful
    identifier — conventionally the same string as the entry point name.
    """

    #: Stable identifier, echoed into every verdict this constraint produces.
    constraint_id: str = ""

    #: Whether the verdict is one judgement about the plan as a whole
    #: (``"plan"``) or one judgement per activity folded into a verdict
    #: (``"activity"``).
    #:
    #: An ``"activity"`` checker must put every activity it judged, with that
    #: activity's own state, into :attr:`Evidence.element_states`, and its
    #: verdict state must be :func:`~tripverify.verdict.fold_states` of those
    #: values. A ``"plan"`` checker must leave ``element_states`` unset: a
    #: budget or a set of required names has no per-activity pass or fail,
    #: and the only honest count for it is one. :func:`run_constraint`
    #: enforces both, turning a breach into ``ERROR``.
    #:
    #: The default is ``"plan"``, the coarser side, so that a new checker
    #: that never thought about granularity cannot be counted element by
    #: element on evidence that was never built for it.
    scope: ClassVar[Scope] = "plan"

    @abc.abstractmethod
    def check(
        self, plan: Plan, providers: Mapping[str, Provider]
    ) -> Verdict:
        """Judge ``plan`` and return a verdict.

        Implementations may raise: :func:`run_constraint` isolates failures as
        ``ERROR``. They should not raise *deliberately* to express absence of
        data — that is what ``UNDECIDABLE`` is for.
        """


# ---------------------------------------------------------------------------
# ERROR isolation
# ---------------------------------------------------------------------------


def _safe_identifier(obj: object) -> str:
    """Best-effort constraint id, guaranteed non-empty and never raising.

    ``Verdict.constraint_id`` has ``min_length=1``, so a checker that forgot to
    declare an id (or whose id property itself raises) must still produce a
    constructible verdict rather than a second, nested failure.
    """
    raw: object = ""
    try:
        raw = getattr(obj, "constraint_id", "")
    except BaseException:  # noqa: BLE001 - a property may itself explode
        raw = ""
    if isinstance(raw, str) and raw.strip():
        return raw
    cls = obj if isinstance(obj, type) else type(obj)
    return f"<unidentified:{cls.__name__}>"


def _safe_message(exc: BaseException) -> str:
    """``str(exc)`` that cannot itself raise."""
    try:
        return str(exc)
    except BaseException:  # noqa: BLE001 - __str__ can be user code too
        return "<unprintable exception message>"


def _error_verdict(constraint_id: str, exc: BaseException) -> Verdict:
    exc_type = type(exc).__name__
    message = _safe_message(exc)
    return Verdict(
        constraint_id=constraint_id,
        state=VerdictState.ERROR,
        evidence=Evidence(
            elements=[],
            source_values={
                "exception_type": exc_type,
                "exception_message": message,
            },
            rationale=(
                f"Constraint {constraint_id!r} failed with "
                f"{exc_type}: {message}. Isolated as ERROR "
                f"(a crash is never UNDECIDABLE)."
            ),
            provider_version=None,
        ),
    )


def _malformed_verdict(constraint_id: str, returned: object) -> Verdict:
    got = type(returned).__name__
    return Verdict(
        constraint_id=constraint_id,
        state=VerdictState.ERROR,
        evidence=Evidence(
            elements=[],
            source_values={"returned_type": got},
            rationale=(
                f"Constraint {constraint_id!r} returned a {got} instead of a "
                f"Verdict. Isolated as ERROR (a contract breach is never "
                f"UNDECIDABLE)."
            ),
            provider_version=None,
        ),
    )


def _scope_breach(
    constraint_id: str, instance: object, verdict: Verdict, plan: Plan
) -> Verdict | None:
    """An ``ERROR`` verdict if ``verdict`` breaks its scope contract, else None.

    The element-level breakdown is a claim about the plan's activities, and a
    count built on it is only as good as the claim. Checking it here, at the
    boundary every verdict crosses, means the contract is a property of the
    run rather than a hope about the plugins.
    """
    try:
        scope: object = getattr(type(instance), "scope", "plan")
    except BaseException:  # noqa: BLE001 - a metaclass attribute is user code
        scope = "<unreadable>"
    states = verdict.evidence.element_states
    problem: str | None = None
    if scope not in _SCOPES:
        problem = f"declares scope {scope!r}, which is neither 'plan' nor 'activity'"
    elif scope == "plan" or verdict.state not in _ELEMENT_STATES:
        if states is not None:
            where = (
                "a plan-scope constraint"
                if scope == "plan"
                else f"a {verdict.state.value} verdict"
            )
            problem = f"set element_states on {where}, where it must be unset"
    elif not states:
        problem = (
            f"is activity-scope but gave no element_states on a "
            f"{verdict.state.value} verdict"
        )
    else:
        out_of_range = sorted(i for i in states if not 0 <= i < len(plan.activities))
        if out_of_range:
            problem = (
                f"named activity indices {out_of_range} in element_states, "
                f"outside a plan of {len(plan.activities)} activities"
            )
        else:
            try:
                folded = fold_states(states.values())
            except ValueError as exc:
                problem = f"gave element_states that cannot be folded ({exc})"
            else:
                if folded is not verdict.state:
                    problem = (
                        f"returned {verdict.state.value} while its element_states "
                        f"fold to {folded.value}"
                    )
    if problem is None:
        return None
    return Verdict(
        constraint_id=constraint_id,
        state=VerdictState.ERROR,
        evidence=Evidence(
            elements=[],
            source_values={
                "contract": "scope",
                "returned_state": verdict.state.value,
            },
            rationale=(
                f"Constraint {constraint_id!r} {problem}. Isolated as ERROR "
                f"(a contract breach is never UNDECIDABLE): an element-level "
                f"count built on this verdict would be wrong."
            ),
            provider_version=None,
        ),
    )


def run_constraint(
    constraint: Constraint | type[Constraint],
    plan: Plan,
    providers: Mapping[str, Provider] | None = None,
) -> Verdict:
    """Run one constraint under full fault isolation.

    Returns the checker's verdict untouched (same object) on success. On *any*
    failure — an exception from the checker, an exception from a provider the
    checker pulled from, a constructor that refused to run, or a return value
    that is not a :class:`Verdict` — returns a synthesised ``ERROR`` verdict
    whose evidence records the exception type and message. A verdict that
    breaks its constraint's :attr:`~Constraint.scope` contract is likewise
    replaced by ``ERROR``.

    ``BaseException`` is caught deliberately, not just ``Exception``: timeout
    and cancellation mechanisms signal through ``BaseException`` subclasses,
    and a half-finished checker must not be able to abort a verification run.
    """
    identifier = _safe_identifier(constraint)
    try:
        instance = constraint() if isinstance(constraint, type) else constraint
        result = instance.check(
            plan, providers if providers is not None else _NO_PROVIDERS
        )
    except BaseException as exc:  # noqa: BLE001 - this *is* the isolation
        return _error_verdict(identifier, exc)
    if not isinstance(result, Verdict):
        return _malformed_verdict(identifier, result)
    breach = _scope_breach(identifier, instance, result, plan)
    return result if breach is None else breach


# ---------------------------------------------------------------------------
# plugin registry
# ---------------------------------------------------------------------------


def _discover() -> dict[str, type[Constraint]]:
    """Uncached entry point scan. See :func:`registry` for the contract."""
    found: dict[str, type[Constraint]] = {}
    try:
        discovered = list(entry_points(group=ENTRY_POINT_GROUP))
    except BaseException:  # noqa: BLE001 - broken metadata must not crash us
        _log.warning("entry point discovery failed", exc_info=True)
        return found
    for ep in discovered:
        try:
            loaded = ep.load()
        except BaseException:  # noqa: BLE001 - unwritten or broken plugin
            _log.debug("skipping unloadable constraint %r", ep.name, exc_info=True)
            continue
        if isinstance(loaded, type) and issubclass(loaded, Constraint):
            found[ep.name] = loaded
        else:
            _log.debug(
                "skipping entry point %r: %r is not a Constraint subclass",
                ep.name,
                loaded,
            )
    return found


_registry_cache: dict[str, type[Constraint]] | None = None


def registry() -> dict[str, type[Constraint]]:
    """Discover constraint classes from the entry point group.

    Loading is lazy — the target modules are imported only when this function
    is called, never at package import time — and tolerant: an entry point
    whose module is missing or whose import raises is **skipped**, not
    propagated. The group is declared once in ``pyproject.toml`` for all
    constraints, including ones not yet written, so a strict loader would make
    the package unusable mid-development; and in production a single broken
    plugin must not deny service to the other four.

    Entry points resolving to something that is not a ``Constraint`` subclass
    are skipped for the same reason.

    **The scan is cached after the first call.** Entry point discovery costs
    roughly 80 ms, which is of the same order as a whole verification run and
    would dominate any caller that verifies in a loop — verifier-guided
    generation does exactly that, thousands of times. Installing a plugin into
    a live process is the rare case, so it pays the invalidation instead: call
    :func:`clear_registry_cache` after installing one.

    The returned dict is a fresh copy, so mutating it cannot poison the cache.
    """
    global _registry_cache
    if _registry_cache is None:
        _registry_cache = _discover()
    return dict(_registry_cache)


def clear_registry_cache() -> None:
    """Drop the cached entry point scan, forcing a fresh one next time.

    Needed only when constraint plugins are installed or removed while the
    process is running, and by tests that manipulate entry points.
    """
    global _registry_cache
    _registry_cache = None


def default_constraints() -> list[Constraint]:
    """Instantiate every registered constraint that needs no configuration.

    Constraints whose constructor takes required arguments (``RequiredPOI`` and
    its list of mandated POIs, say) cannot be materialised from a bare entry
    point; they are skipped here and must be passed to :func:`verify_all`
    explicitly by the caller that knows their configuration.
    """
    instances: list[Constraint] = []
    for name, cls in registry().items():
        try:
            instances.append(cls())
        except TypeError:
            _log.debug(
                "constraint %r requires configuration; "
                "pass it to verify_all explicitly",
                name,
            )
    return instances


# ---------------------------------------------------------------------------
# batch runner
# ---------------------------------------------------------------------------


def _unavailable_verdict(constraint_id: str) -> Verdict:
    """A verdict for a constraint the caller expected but that did not run."""
    return Verdict(
        constraint_id=constraint_id,
        state=VerdictState.UNDECIDABLE,
        evidence=Evidence(
            elements=[],
            source_values={"expected_constraint": constraint_id},
            rationale=(
                f"Constraint {constraint_id!r} was expected but is not "
                f"registered, so this aspect of the plan was never examined. "
                f"Absence of a checker is missing information, not a clean "
                f"result: reporting nothing here would assert that nothing "
                f"is wrong when the truth is that nobody looked."
            ),
            provider_version=None,
        ),
    )


def verify_all(
    plan: Plan,
    providers: Mapping[str, Provider] | None = None,
    constraints: Sequence[Constraint | type[Constraint]] | None = None,
    expected: Sequence[str] | None = None,
) -> list[Verdict]:
    """Run every constraint against ``plan`` and collect all verdicts.

    One verdict per constraint, in the order given. A failing constraint
    yields an ``ERROR`` verdict and the run continues: partial results are
    never silently truncated, because a missing verdict would quietly shrink
    the aggregation denominators and flatter the score.

    ``constraints=None`` means "everything discoverable", i.e.
    :func:`default_constraints`.

    ``expected`` names constraints the caller requires to have been checked.
    Any of them that produced no verdict — because no such checker is
    registered, or because the installed set does not include it — gets an
    ``UNDECIDABLE`` verdict saying so.

    That argument exists because of a real failure. Twelve model-generated
    itineraries were verified and reported as fully ``SATISFIED``; three of
    them scheduled an island visit after the last ferry of the day. No
    opening-hours checker was registered, so the report never mentioned
    opening hours at all, and "I did not look" was indistinguishable from
    "I looked and it was fine". That is fail-open, the same defect this
    library exists to criticise, reached by a different route: not an
    unmatched branch falling through, but an absent checker falling out of
    the report.

    The library already made missing *data* visible — a provider returning
    ``NoData`` yields ``UNDECIDABLE``. ``expected`` extends the same
    discipline to a missing *checker*. An expectation you cannot meet
    lowers the strict score; silence would have raised it.
    """
    if isinstance(expected, str):
        raise TypeError(
            "expected must be a sequence of constraint ids, not a bare string "
            "(a string would iterate as individual characters)"
        )
    selected: Sequence[Constraint | type[Constraint]]
    selected = default_constraints() if constraints is None else constraints
    verdicts = [run_constraint(c, plan, providers) for c in selected]
    if not expected:
        return verdicts
    produced = {v.constraint_id for v in verdicts}
    for constraint_id in dict.fromkeys(expected):  # dedupe, keep order
        if constraint_id not in produced:
            verdicts.append(_unavailable_verdict(constraint_id))
    return verdicts
