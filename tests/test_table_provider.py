"""Tests for ``TableProvider`` (Task 1).

The provider contract these pin down is the one stated in
:mod:`tripverify.providers.base`: absence is answered with ``NoData``, and only
a broken *source* raises. The two edges that carry the argument are the cell
whose value is ``None`` — indistinguishable from a missing column, therefore
``NoData`` rather than a value — and the duplicate name with conflicting
cells, where returning ``NoData`` would misreport a corrupt table as an honest
gap in the world's knowledge.
"""

import pytest

from tripverify.providers import NoData, TableProvider


def test_known_name_and_field_returns_a_tagged_value():
    p = TableProvider([{"name": "豫园", "opentime": "08:45", "price": 40}],
                      source="sandbox", version="885c7dad14")
    got = p.lookup("豫园", "opentime")
    assert got.value == "08:45" and got.source == "sandbox" and got.version == "885c7dad14"


def test_unknown_name_is_NoData_not_an_exception():
    p = TableProvider([{"name": "豫园", "opentime": "08:45"}], source="s", version="v")
    assert p.lookup("不存在的景点ZZZ", "opentime") is NoData


def test_known_name_unknown_field_is_NoData():
    p = TableProvider([{"name": "豫园", "opentime": "08:45"}], source="s", version="v")
    assert p.lookup("豫园", "endtime") is NoData


def test_a_null_cell_is_NoData_but_a_zero_cell_is_a_value():
    p = TableProvider([{"name": "A", "price": None}, {"name": "B", "price": 0}],
                      source="s", version="v")
    assert p.lookup("A", "price") is NoData
    assert p.lookup("B", "price").value == 0


def test_lookup_strips_the_entity_name():
    # Activity.poi_name is stripped by the model layer; table names may not be.
    p = TableProvider([{"name": "  豫园  ", "opentime": "08:45"}], source="s", version="v")
    assert p.lookup("豫园", "opentime").value == "08:45"


def test_duplicate_name_with_identical_cells_is_accepted():
    p = TableProvider([{"name": "A", "opentime": "09:00"},
                       {"name": "A", "opentime": "09:00"}], source="s", version="v")
    assert p.lookup("A", "opentime").value == "09:00"


def test_duplicate_name_with_conflicting_cells_raises_at_construction():
    # Review Focus #4. The lookup has no basis to choose, and silently picking
    # one would make the verdict depend on row order. A broken source raises;
    # it does not answer NoData, which would read as "the world does not know".
    with pytest.raises(ValueError, match="conflicting"):
        TableProvider([{"name": "A", "opentime": "09:00"},
                       {"name": "A", "opentime": "10:00"}], source="s", version="v")


def test_a_row_without_the_name_field_raises_at_construction():
    with pytest.raises(ValueError, match="name_field"):
        TableProvider([{"opentime": "09:00"}], source="s", version="v")


def test_from_jsonl_round_trips(tmp_path):
    f = tmp_path / "poi.jsonl"
    f.write_text('{"name":"豫园","opentime":"08:45"}\n', encoding="utf-8")
    p = TableProvider.from_jsonl(f, source="sandbox", version="v1")
    assert p.lookup("豫园", "opentime").value == "08:45"
