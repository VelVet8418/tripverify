"""Tests for the five-component ruleset hash.

Two families of property matter here:

1. **Sensitivity** -- every one of the five components must influence the
   digest. Spec D20 singles out ``osm_extract_id`` and ``osrm_params``: omit
   them and two machines with different map extracts or different OSRM graph
   parameters compute different travel times yet publish the *same* ruleset
   hash, which reads as "identical experimental conditions" when it is not.
2. **Unambiguity** -- the concatenation must be injective. A naive
   ``"".join(parts)`` makes ``("ab", "c")`` and ``("a", "bc")`` collide, which
   would let two genuinely different rulesets claim one identity.
"""

from __future__ import annotations

import re
from decimal import Decimal

import pytest

from tripverify.hashing import HASH_FIELD_ORDER, HASH_SCHEME_VERSION, ruleset_sha256

BASE = {
    "ruleset": "budget_total,temporal_consistency",
    "fixture_id": "xiamen-mini-v1",
    "code_version": "tripverify 0.1.0",
    "osm_extract_id": "xiamen-2026-12-01",
    "osrm_params": "profile=foot;algorithm=MLD",
}


def h(**overrides: object) -> str:
    return ruleset_sha256(**{**BASE, **overrides})  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# shape and stability
# --------------------------------------------------------------------------


def test_hash_is_stable_across_calls() -> None:
    assert h() == h()


def test_hash_is_lowercase_hex_sha256() -> None:
    assert re.fullmatch(r"[0-9a-f]{64}", h())


def test_positional_and_keyword_forms_agree() -> None:
    assert ruleset_sha256(*(BASE[name] for name in HASH_FIELD_ORDER)) == h()


def test_field_order_is_fixed_and_load_bearing() -> None:
    # Swapping two components must change the digest; if it did not, the
    # five slots would be interchangeable and the hash would not identify
    # *which* extract went with *which* ruleset.
    swapped = ruleset_sha256(
        ruleset=BASE["fixture_id"],
        fixture_id=BASE["ruleset"],
        code_version=BASE["code_version"],
        osm_extract_id=BASE["osm_extract_id"],
        osrm_params=BASE["osrm_params"],
    )
    assert swapped != h()


def test_scheme_version_is_declared() -> None:
    assert HASH_SCHEME_VERSION
    assert HASH_FIELD_ORDER == (
        "ruleset",
        "fixture_id",
        "code_version",
        "osm_extract_id",
        "osrm_params",
    )


# --------------------------------------------------------------------------
# sensitivity: all five components
# --------------------------------------------------------------------------


def test_hash_changes_when_ruleset_changes() -> None:
    assert h(ruleset="budget_total") != h()


def test_hash_changes_when_fixture_id_changes() -> None:
    assert h(fixture_id="xiamen-mini-v2") != h()


def test_hash_changes_when_code_version_changes() -> None:
    assert h(code_version="tripverify 0.2.0") != h()


def test_hash_changes_when_osm_extract_changes() -> None:
    # Spec D20: same ruleset, different map extract -> different travel times.
    h1 = h(osm_extract_id="xiamen-2026-12-01")
    h2 = h(osm_extract_id="xiamen-2026-11-01")
    assert h1 != h2


def test_hash_changes_when_osrm_profile_changes() -> None:
    # Spec D20: same extract, different OSRM graph parameters -> different
    # routes. Reporting one hash for both would be a false reproducibility
    # claim.
    h1 = h(osrm_params="profile=foot;algorithm=MLD")
    h2 = h(osrm_params="profile=car;algorithm=MLD")
    assert h1 != h2


def test_every_component_alone_changes_the_hash() -> None:
    digests = {h()}
    for name in HASH_FIELD_ORDER:
        digests.add(h(**{name: "CHANGED"}))
    assert len(digests) == len(HASH_FIELD_ORDER) + 1


# --------------------------------------------------------------------------
# unambiguity of the concatenation
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (("ab", "c"), ("a", "bc")),
        (("", "abc"), ("abc", "")),
        (("a:b", "c"), ("a", "b:c")),
        (("1", "2abc"), ("12", "abc")),
    ],
)
def test_shifting_a_character_between_components_changes_the_hash(
    left: tuple[str, str], right: tuple[str, str]
) -> None:
    # The classic length-extension-style collision of plain concatenation.
    assert h(ruleset=left[0], fixture_id=left[1]) != h(
        ruleset=right[0], fixture_id=right[1]
    )


def test_boundary_shift_detected_on_every_adjacent_pair() -> None:
    for i in range(len(HASH_FIELD_ORDER) - 1):
        a, b = HASH_FIELD_ORDER[i], HASH_FIELD_ORDER[i + 1]
        assert h(**{a: "xy", b: "z"}) != h(**{a: "x", b: "yz"})


def test_none_is_distinct_from_empty_string() -> None:
    assert h(osrm_params=None) != h(osrm_params="")


def test_sequence_is_distinct_from_its_concatenation() -> None:
    assert h(ruleset=["a", "b"]) != h(ruleset="ab")
    assert h(ruleset=["a", "b"]) != h(ruleset=["ab"])


def test_mapping_is_distinct_from_flattened_string() -> None:
    assert h(osrm_params={"profile": "foot"}) != h(osrm_params="profile=foot")


# --------------------------------------------------------------------------
# canonicalisation of structured components
# --------------------------------------------------------------------------


def test_mapping_key_insertion_order_is_irrelevant() -> None:
    a = h(osrm_params={"profile": "foot", "algorithm": "MLD"})
    b = h(osrm_params={"algorithm": "MLD", "profile": "foot"})
    assert a == b


def test_mapping_value_change_is_detected() -> None:
    a = h(osrm_params={"profile": "foot", "algorithm": "MLD"})
    b = h(osrm_params={"profile": "car", "algorithm": "MLD"})
    assert a != b


def test_sequence_order_is_significant() -> None:
    assert h(ruleset=["a", "b"]) != h(ruleset=["b", "a"])


def test_nested_structures_are_supported() -> None:
    nested = {"profile": "foot", "weights": ["a", "b"], "tolerance": Decimal("0.5")}
    assert re.fullmatch(r"[0-9a-f]{64}", h(osrm_params=nested))
    assert h(osrm_params=nested) == h(osrm_params=dict(nested))


def test_numeric_types_are_not_conflated() -> None:
    assert h(code_version=1) != h(code_version="1")
    assert h(code_version=1) != h(code_version=True)
    assert h(code_version=Decimal("1")) != h(code_version=1)


def test_unsupported_type_is_rejected_loudly() -> None:
    # Silently falling back to repr() would make the digest depend on memory
    # addresses, i.e. non-deterministic across runs.
    with pytest.raises(TypeError):
        h(ruleset=object())


def test_all_five_components_are_required() -> None:
    with pytest.raises(TypeError):
        ruleset_sha256("a", "b", "c", "d")  # type: ignore[call-arg]
