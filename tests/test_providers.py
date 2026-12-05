"""Tests for the provider layer (Task 3).

Contract under test: ``NoData`` is the *sole* legitimate source of
``UNDECIDABLE``. A provider must never signal "I have no data" by raising —
raising is reserved for genuine faults and is classified as ``ERROR`` upstream.
"""

import pytest

from tripverify.providers import NoData, Provider, ProviderValue
from tripverify.providers.base import NoDataType
from tripverify.providers.null import NullProvider


# --- NoData sentinel -------------------------------------------------------


def test_nodata_is_singleton():
    assert NoData is NoData
    assert bool(NoData) is False


def test_nodata_repr_is_stable():
    assert repr(NoData) == "NoData"


def test_nodata_cannot_be_reinstantiated_into_a_second_object():
    assert NoDataType() is NoData


# --- ProviderValue ---------------------------------------------------------


def test_provider_value_carries_value_source_and_version():
    pv = ProviderValue(value=42, source="osm", version="osm@2026-12-01")
    assert pv.value == 42
    assert pv.source == "osm"
    assert pv.version == "osm@2026-12-01"


def test_provider_value_is_truthy_even_when_value_is_falsy():
    # Distinguishing "known to be zero" from "no data" is load-bearing:
    # `if not result:` must only be true for NoData.
    pv = ProviderValue(value=0, source="osm", version="v1")
    assert bool(pv) is True
    assert bool(NoData) is False


# --- Provider ABC ----------------------------------------------------------


def test_provider_must_declare_version():
    class Bad(Provider):
        def lookup(self, entity, field):
            return NoData

    with pytest.raises(TypeError):
        Bad()  # 未实现 version 属性


def test_provider_must_implement_lookup():
    class NoLookup(Provider):
        version = "v0"

    with pytest.raises(TypeError):
        NoLookup()


def test_concrete_provider_with_class_attribute_version_instantiates():
    class Fine(Provider):
        version = "v0"

        def lookup(self, entity, field):
            return ProviderValue(value=1, source="fine", version=self.version)

    p = Fine()
    assert p.version == "v0"
    assert p.lookup("x", "y").value == 1


# --- NullProvider ----------------------------------------------------------


def test_null_provider_always_returns_nodata():
    p = NullProvider()
    assert p.lookup("鼓浪屿", "opening_hours") is NoData


def test_null_provider_returns_nodata_for_any_entity_and_field():
    p = NullProvider()
    for entity, field in [("", ""), ("a->b", "minutes"), ("南普陀", "ticket")]:
        assert p.lookup(entity, field) is NoData


def test_null_provider_is_a_provider_with_a_version():
    p = NullProvider()
    assert isinstance(p, Provider)
    assert isinstance(p.version, str) and p.version


def test_null_provider_is_registered_as_an_entry_point():
    from importlib.metadata import entry_points

    eps = entry_points(group="tripverify.providers")
    assert eps["null"].load() is NullProvider
