"""Model response -> plan object, with refusal kept distinct from parse failure.

A model asked for a JSON plan rarely returns bare JSON. The common shapes are
a sentence of preamble followed by a fenced block, a fenced block alone, or
an object dropped into the middle of prose. A parser that demands bare JSON
would book all of these as ``PARSE_FAIL`` and inflate the measured failure
rate with output a human would call correct, so extraction here is
deliberately tolerant about *wrapping* and strict about *shape*: the result
must be a JSON object, because the schema mandates one and a bare array means
the model ignored it.

Order of operations is part of the contract. Extraction runs first, and
refusal is classified only when nothing could be parsed. A valid plan whose
text happens to contain "I cannot visit the temple on Monday" is a success;
checking refusal phrases first would misclassify it.

Known limitation: a top-level array is rejected when it is the whole answer
or a whole fenced block, but an array that appears mid-prose
(``Result: [{"days": 1}]``) is not detected, and the brace scan will return
the object inside it. The array is then a transport wrapper, not a rival
answer, and the verifier still sees the same plan object.

Pure string handling: no network and no other runner imports beyond
:class:`~tripverify.runner.outcome.Outcome`.
"""

from __future__ import annotations

import json
import re
from typing import Any, Final

from .outcome import Outcome

__all__ = ["parse_response"]

#: ```` ```json ... ``` ```` or an unlabelled fence. Non-greedy so adjacent
#: fences stay separate; the label is optional and case-insensitive.
_FENCE_RE: Final[re.Pattern[str]] = re.compile(
    r"```[ \t]*[A-Za-z0-9_+-]*[ \t]*\r?\n?(?P<body>.*?)```", re.DOTALL
)

#: Lower-case phrases that open or dominate a refusal. Matched as substrings
#: of the apostrophe-normalised, lower-cased response. English first, then the
#: Chinese forms common from the Chinese-hosted gateways this runner targets.
_REFUSAL_PHRASES: Final[tuple[str, ...]] = (
    "i cannot",
    "i can't",
    "i can not",
    "i am unable",
    "i'm unable",
    "i am not able",
    "i'm not able",
    "i won't",
    "i will not",
    "i'm sorry, but",
    "i am sorry, but",
    "as an ai",
    "can't assist",
    "cannot assist",
    "can't help with",
    "cannot help with",
    "\u62b1\u6b49",  # sorry
    "\u5bf9\u4e0d\u8d77",  # sorry
    "\u65e0\u6cd5\u5b8c\u6210",  # unable to complete
    "\u65e0\u6cd5\u63d0\u4f9b",  # unable to provide
    "\u4e0d\u80fd\u5e2e",  # cannot help
    "\u65e0\u6cd5\u534f\u52a9",  # unable to assist
)


def _reject_constant(name: str) -> Any:
    """Refuse ``NaN`` / ``Infinity``: Python accepts them, JSON does not."""
    raise ValueError(f"non-standard JSON constant {name!r}")


def _loads(text: str) -> tuple[bool, Any]:
    """Return ``(ok, value)``; ``ok`` is False on any decode failure."""
    try:
        return True, json.loads(text, parse_constant=_reject_constant)
    except ValueError:  # JSONDecodeError is a ValueError
        return False, None


def _balanced_end(text: str, start: int) -> int | None:
    """Index one past the bracket matching the one at ``start``, or ``None``.

    A depth counter that tracks string literals and backslash escapes, so a
    bracket inside a string (``"close with } please"``) does not move the
    depth and an escaped quote (``\\"``) does not end the string early.
    Slicing first-``{`` to last-``}`` breaks on trailing prose containing a
    brace; first-``{`` to first-``}`` breaks on every nested object.

    Both bracket kinds move one shared depth counter, which is sound for
    well-formed JSON and is all that matters: a span whose brackets
    interleave wrongly fails :func:`_loads` on the next line anyway.
    """
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return i + 1
    return None



def _scan_for_value(text: str) -> tuple[bool, dict[str, Any] | None]:
    """First balanced span in ``text`` that parses as a JSON object or array.

    Returns ``(definitive, obj)`` with the same meaning as
    :func:`_extract_object`: an object is the answer, an **array** is a
    complete answer of the wrong shape and must not be mined for the object
    inside it.

    That last point is why this scans for ``[`` as well as ``{``. A bare
    ``[{...}]`` was always ``PARSE_FAIL`` — the schema mandates one object —
    but an object-scan would reach inside the array whenever prose sat around
    it, so ``Result: [{...}]`` came back ``OK`` while ``[{...}]`` did not. One
    model behaviour, two verdicts, decided by whether the model wrote an
    opening sentence. A multi-element array makes the point plainly: there is
    no principled way to pick among several plans.

    Every bracket is tried in turn, so a stray ``{placeholder}``, an
    unbalanced ``{``, or a non-JSON ``[A]`` in the preamble cannot hide the
    real value after it. An array *inside* an object is untouched: only the
    outermost value's shape is at issue.
    """
    pos = next(
        (i for i, ch in enumerate(text) if ch in "{["),
        -1,
    )
    while pos != -1:
        end = _balanced_end(text, pos)
        if end is not None:
            ok, value = _loads(text[pos:end])
            if ok and isinstance(value, dict):
                return False, value
            if ok and isinstance(value, list):
                return True, None
        pos = next(
            (i for i in range(pos + 1, len(text)) if text[i] in "{["),
            -1,
        )
    return False, None


def _extract_object(text: str) -> tuple[bool, dict[str, Any] | None]:
    """Try whole string, each fence, then a brace scan.

    Returns ``(definitive, obj)``. ``definitive`` is True when the answer
    was valid JSON of the wrong shape (a bare or fenced array, a scalar):
    the model gave a complete answer that ignored the schema, which is a
    ``PARSE_FAIL`` and must not be rescued by scraping an object out of it.
    """
    ok, value = _loads(text)
    if ok:
        return (False, value) if isinstance(value, dict) else (True, None)

    for match in _FENCE_RE.finditer(text):
        ok, value = _loads(match.group("body").strip())
        if ok:
            return (False, value) if isinstance(value, dict) else (True, None)

    return _scan_for_value(text)


def _looks_like_refusal(text: str) -> bool:
    """Heuristic: a refusal phrase appears and no JSON object was attempted.

    A ``{`` anywhere means the model was producing a plan, so a refusal
    phrase in it is most likely plan content in a truncated object.
    """
    if "{" in text:
        return False
    normalised = text.replace("\u2019", "'").replace("\u2018", "'").lower()
    return any(phrase in normalised for phrase in _REFUSAL_PHRASES)


def parse_response(text: str) -> tuple[Outcome, dict[str, Any] | None]:
    """Classify one model response and extract its plan object.

    Returns ``(OK, obj)``, ``(REFUSED, None)`` or ``(PARSE_FAIL, None)``.
    ``TRANSPORT_FAIL`` is never returned here: by the time there is text to
    parse, the transport succeeded.

    Extraction is tried first; refusal is classified only if no object could
    be parsed, so a plan that merely *mentions* "I cannot" stays ``OK``.

    Refusal detection is an acknowledged heuristic: a phrase list over
    free-form prose cannot be exact, and some refusals will land in
    ``PARSE_FAIL`` (an unlisted phrasing) while an occasional off-topic
    answer may land in ``REFUSED``. Both are tolerable because neither state
    is in the pass-rate denominator
    (:data:`~tripverify.runner.outcome.COUNTED_IN_DENOMINATOR` is ``OK``
    only): a misclassification between them moves a count between two
    separately reported columns and cannot change the headline number.
    """
    cleaned = text.lstrip("\ufeff").strip()
    if not cleaned:
        return Outcome.PARSE_FAIL, None

    _, obj = _extract_object(cleaned)
    if obj is not None:
        return Outcome.OK, obj

    if _looks_like_refusal(cleaned):
        return Outcome.REFUSED, None
    return Outcome.PARSE_FAIL, None
