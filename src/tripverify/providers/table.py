"""A provider backed by an in-memory row table, loaded from JSONL.

The kernel must be able to judge opening hours, ticket prices and the like
without touching the network, so the facts have to arrive as data rather than
as a service. ``TableProvider`` is that shape: a snapshot of a dataset, read
once from disk, served from memory, tagged with the ``source`` and ``version``
of the snapshot it came from — so a verdict traced back through
``Evidence.provider_version`` names the exact revision that produced it.

``None`` is absence, ``0`` is a fact
====================================

A cell holding ``None`` is indexed as though the column were not there at all.
"The column exists and is empty" and "there is no such column" are the same
fact about the world — nobody recorded this — and both must reach the checker
as :data:`~tripverify.providers.base.NoData`, which is the sole legitimate
route to ``UNDECIDABLE``. A cell holding ``0`` or ``""`` is the opposite case:
somebody recorded a value and it happens to be falsy. "Free admission" is
knowledge, and collapsing it into "price unknown" would lose a true answer and
widen the undecidable rate for no reason. Hence the index drops ``None`` and
keeps every other value, and :class:`ProviderValue` stays truthy regardless.

A conflicting duplicate raises; it does not answer ``NoData``
=============================================================

When one name appears twice with disagreeing cells, the table is broken: the
lookup has no basis on which to prefer either row, and silently taking the
first would make every downstream verdict a function of row order in a file.
The failure is detected at construction and raised, because per the contract
in :mod:`tripverify.providers.base` a broken *source* is a property of the run
and belongs in ``ERROR``. Answering ``NoData`` instead would file a corrupt
dataset under ``UNDECIDABLE``, which asserts something false — that the world
does not know these hours — and would hide the corruption behind a verdict
state the semantics treats as legitimate. A duplicate row that merely adds a
*new* field is not a conflict; it is the same entity described twice over.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from os import PathLike
from typing import Any

from tripverify.providers.base import NoData, NoDataType, Provider, ProviderValue

__all__ = ["TableProvider"]


class TableProvider(Provider):
    """Serves one snapshot of a row table as provider facts.

    Rows are indexed at construction into a name → cells mapping keyed on the
    stripped name, so that lookups are O(1) and — more importantly — a broken
    source is discovered once, at load, rather than intermittently depending on
    which entity a particular plan happens to mention.
    """

    def __init__(
        self,
        rows: Iterable[Mapping[str, Any]],
        *,
        source: str,
        version: str,
        name_field: str = "name",
    ) -> None:
        self._source = source
        self._version = version
        self._name_field = name_field
        self._table: dict[str, dict[str, Any]] = {}
        for position, row in enumerate(rows):
            self._index(position, row)

    def _index(self, position: int, row: Mapping[str, Any]) -> None:
        """Fold one row into the index, refusing a row that cannot be keyed."""
        if self._name_field not in row:
            raise ValueError(
                f"row {position} has no {self._name_field!r} cell; "
                f"name_field={self._name_field!r} does not describe this table"
            )
        raw_name = row[self._name_field]
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(
                f"row {position} has an unusable {self._name_field!r} cell "
                f"({raw_name!r}); name_field={self._name_field!r} must name a "
                f"non-empty string column"
            )
        name = raw_name.strip()
        cells = {
            field: value
            for field, value in row.items()
            if value is not None and field != self._name_field
        }
        cells[self._name_field] = name
        known = self._table.setdefault(name, {})
        for field, value in cells.items():
            if field in known and known[field] != value:
                raise ValueError(
                    f"{name!r} appears more than once with conflicting "
                    f"{field!r}: {known[field]!r} and {value!r} (row "
                    f"{position}). The table cannot be asked which is true."
                )
            known[field] = value

    @classmethod
    def from_jsonl(
        cls,
        path: str | PathLike[str],
        *,
        source: str,
        version: str,
        name_field: str = "name",
    ) -> TableProvider:
        """Load a table from one JSON object per line.

        JSONL because the datasets this reads are distributed that way and
        because a malformed line can be reported with its line number instead
        of failing the whole document. Such a line raises: a file that does not
        parse is a broken source, not a gap in the data.
        """
        rows: list[Mapping[str, Any]] = []
        with open(path, encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}: line {line_number} is not JSON: {exc}") from exc
                if not isinstance(record, dict):
                    raise ValueError(
                        f"{path}: line {line_number} is {type(record).__name__}, "
                        f"not a JSON object; a row must be a mapping of fields"
                    )
                rows.append(record)
        return cls(rows, source=source, version=version, name_field=name_field)

    @property
    def version(self) -> str:
        """Revision of the snapshot, recorded in the evidence of every verdict."""
        return self._version

    def lookup(self, entity: str, field: str) -> ProviderValue | NoDataType:
        """Return ``field`` for ``entity``, or ``NoData`` when nobody recorded it.

        The entity name is stripped before matching. The model layer already
        strips ``Activity.poi_name``, but a raw dataset need not be so tidy,
        and an entity missed over trailing whitespace would be reported as an
        honest ``UNDECIDABLE`` — the one misreport this class exists to avoid.
        """
        cells = self._table.get(entity.strip())
        if cells is None or field not in cells:
            return NoData
        return ProviderValue(value=cells[field], source=self._source, version=self._version)
