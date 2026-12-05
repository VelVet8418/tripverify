"""The five-component ruleset hash.

A results table that says "pass rate 0.73" is meaningless unless the reader
can tell *which* rules, *which* fixtures, *which* code, and -- the part that is
routinely forgotten -- *which map* produced it. :func:`ruleset_sha256`
condenses those five coordinates into one 64-character identifier that is
stamped onto every :class:`~tripverify.verdict.Report`.

The five components, in their fixed order (:data:`HASH_FIELD_ORDER`):

``ruleset``
    Which constraints ran, and with what configuration.
``fixture_id``
    Which plans were judged.
``code_version``
    Which implementation of the checkers ran.
``osm_extract_id``
    Which OpenStreetMap extract the routing graph was built from.
``osrm_params``
    Which OSRM profile and graph-construction parameters were used.

**Why the last two (spec D20).** Travel-time feasibility is decided against a
routing engine. Two machines running byte-identical code over an identical
ruleset and identical fixtures will still disagree about whether a 25-minute
transfer is possible if one built its graph from a November extract and the
other from a December one, or if one used the ``foot`` profile and the other
``car``. Omit those two components and both machines publish the *same* hash
while producing *different* verdicts -- a false claim of reproducibility,
which is worse than no claim at all. So both are first-class inputs, and a
change to either one alone must move the digest.

**Why the framing matters.** Plain concatenation is not injective:
``"ab" + "c"`` and ``"a" + "bc"`` are the same byte string, so two different
rulesets would share one identity. Every component is therefore serialised
with a *type tag* and a *length prefix* (``s3:abc``), which makes the encoding
unambiguous: the decoder -- and hence the hash -- can always tell where one
component ends and the next begins. The scheme is additionally domain
separated by :data:`HASH_SCHEME_VERSION` so that a future change of encoding
cannot collide with digests produced today.

Determinism is the whole point, so unsupported types raise :class:`TypeError`
rather than falling back to ``repr``, which would fold memory addresses into
the digest.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Final

__all__ = [
    "HASH_FIELD_ORDER",
    "HASH_SCHEME_VERSION",
    "HashComponent",
    "ruleset_sha256",
]

#: Domain separator. Bump this if the encoding below ever changes, so digests
#: produced by two different schemes can never be confused for each other.
HASH_SCHEME_VERSION: Final[str] = "tripverify-ruleset-hash-v1"

#: The five components, in the order they are fed to the digest. The order is
#: part of the contract: swapping two components must change the hash.
HASH_FIELD_ORDER: Final[tuple[str, ...]] = (
    "ruleset",
    "fixture_id",
    "code_version",
    "osm_extract_id",
    "osrm_params",
)

#: What a component may be. Structured values (a dict of OSRM parameters, a
#: list of constraint ids) are canonicalised rather than stringified by the
#: caller, so that key insertion order cannot perturb the digest.
HashComponent = (
    str
    | int
    | float
    | bool
    | Decimal
    | None
    | Sequence["HashComponent"]
    | Mapping[str, "HashComponent"]
)


def _frame(payload: bytes) -> bytes:
    """Length-prefix ``payload`` so concatenation stays unambiguous."""
    return f"{len(payload)}:".encode("ascii") + payload


def _encode(value: object) -> bytes:
    """Canonically encode ``value`` as ``<tag><len>:<payload>``.

    Tags keep types apart: the string ``"1"``, the integer ``1`` and the
    boolean ``True`` are three different ruleset descriptions and must not
    share a digest. Mappings are sorted by key (insertion order is not
    semantic); sequences keep their order (it is).
    """
    # bool before int: bool is a subclass of int and must not be conflated.
    if value is None:
        return b"n" + _frame(b"")
    if isinstance(value, bool):
        return b"b" + _frame(b"1" if value else b"0")
    if isinstance(value, str):
        return b"s" + _frame(value.encode("utf-8"))
    if isinstance(value, int):
        return b"i" + _frame(str(value).encode("ascii"))
    if isinstance(value, Decimal):
        return b"d" + _frame(str(value).encode("ascii"))
    if isinstance(value, float):
        return b"f" + _frame(repr(value).encode("ascii"))
    if isinstance(value, Mapping):
        body = b"".join(
            _encode(str(key)) + _encode(val)
            for key, val in sorted(value.items(), key=lambda kv: str(kv[0]))
        )
        return b"m" + _frame(body)
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return b"l" + _frame(b"".join(_encode(item) for item in value))
    raise TypeError(
        f"ruleset_sha256 cannot hash {type(value).__name__!r} deterministically; "
        f"convert it to a str, number, Decimal, list or dict first"
    )


def ruleset_sha256(
    ruleset: HashComponent,
    fixture_id: HashComponent,
    code_version: HashComponent,
    osm_extract_id: HashComponent,
    osrm_params: HashComponent,
) -> str:
    """Return the 64-character hex digest identifying one experimental setup.

    All five components are required -- there is no default for
    ``osm_extract_id`` or ``osrm_params``, because a defaulted value is exactly
    the silent omission spec D20 warns about. Pass ``None`` explicitly when a
    run genuinely used no routing engine; ``None`` and ``""`` hash differently,
    so "no extract" stays distinguishable from "an extract named empty".

    >>> a = ruleset_sha256("budget", "fx1", "0.1.0", "xiamen-2026-12-01", "foot")
    >>> b = ruleset_sha256("budget", "fx1", "0.1.0", "xiamen-2026-11-01", "foot")
    >>> a == b
    False
    """
    digest = hashlib.sha256()
    digest.update(_encode(HASH_SCHEME_VERSION))
    for component in (
        ruleset,
        fixture_id,
        code_version,
        osm_extract_id,
        osrm_params,
    ):
        digest.update(_encode(component))
    return digest.hexdigest()
