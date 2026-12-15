"""Show nested JSON becoming relational rows on one small example."""

from __future__ import annotations

import json
from pathlib import Path

from nestedrel import relationalize_records

source = json.loads((Path(__file__).parents[1] / "examples" / "nested_event.json").read_text())
tables, fkeys = relationalize_records(
    [source],
    root_name="events",
    primary_key="event_id",
    time_col="created_at",
)
for name, table in tables.items():
    print(f"\n{name}  ({len(table)} row, {len(table.columns)} columns)")
    preferred = [
        column
        for column in table.columns
        if column.endswith(("event_id", "row_id"))
        or column in {"created_at", "item_index", "item__sha", "item__message", "item__author__name", "item__path", "item__additions"}
    ]
    print(table[preferred].to_string(index=False))
print("\nforeign keys")
for table, mapping in fkeys.items():
    if mapping:
        print(f"{table}: {mapping}")
