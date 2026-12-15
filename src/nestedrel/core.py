"""Nested JSON to relational tables.

The helpers in this module turn the two shapes TabPFN-Rel cannot consume
natively — dictionaries inside a column and lists of objects inside a column —
into ordinary relational tables and scalar columns. They are deliberately
small and dataframe-agnostic enough to use before writing any RPI database.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import pandas as pd

_KEY_CLEAN_RE = re.compile(r"[^0-9a-zA-Z_]+")
_NOISY_EXACT_KEYS = {
    "url",
    "html_url",
    "node_id",
    "gravatar_id",
    "avatar_url",
    "id",
}
_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_NOISY_SUFFIXES = ("_url", "_uri")


def clean_key(key: Any) -> str:
    """Return a stable snake-case-ish relational column key."""
    text = _KEY_CLEAN_RE.sub("_", str(key).strip()).strip("_").lower()
    return text or "value"


def is_noisy_key(key: str) -> bool:
    """Whether a flattened key is normally integration noise rather than signal."""
    leaf = key.rsplit("__", 1)[-1]
    return leaf in _NOISY_EXACT_KEYS or leaf.endswith(_NOISY_SUFFIXES)


def is_scalar(value: Any) -> bool:
    """Return whether `value` can be represented as one relational cell."""
    return value is None or isinstance(value, (str, int, float, bool))


def text_features(
    value: Any,
    *,
    prefix: str,
    hash_buckets: int = 8,
    max_tokens: int = 8,
) -> dict[str, Any]:
    """Expose leakage-free lexical features for a string scalar.

    Feature synthesis commonly aggregates numbers, booleans, timestamps, and
    low-cardinality categories, while long strings are ignored. Rather than
    learning a vocabulary from the dataset (which can leak future label
    information), this uses fixed lexical statistics and fixed hash buckets.
    The buckets are intentionally small and collision-prone; they make token
    presence visible without pretending that a hash is a semantic embedding.
    """
    if not isinstance(value, str) or not value:
        return {}
    tokens = _TOKEN_RE.findall(value.lower())
    buckets = {
        int.from_bytes(hashlib.blake2s(token.encode(), digest_size=2).digest(), "little")
        % hash_buckets
        for token in tokens[:max_tokens]
    }
    features: dict[str, Any] = {
        f"{prefix}__length": len(value),
        f"{prefix}__words": len(tokens),
        f"{prefix}__unique_word_ratio": len(set(tokens)) / len(tokens) if tokens else 0.0,
    }
    for bucket in range(hash_buckets):
        features[f"{prefix}__token_bucket_{bucket}"] = bucket in buckets
    return features


def augment_text_features(
    row: dict[str, Any],
    *,
    include_leaf_keys: Iterable[str] = ("message", "name", "title", "body"),
    hash_buckets: int = 8,
) -> dict[str, Any]:
    """Add fixed lexical features for selected string leaves in a flat row."""
    leaves = set(include_leaf_keys)
    additions: dict[str, Any] = {}
    for key, value in row.items():
        leaf = key.rsplit("__", 1)[-1]
        if leaf in leaves:
            additions.update(text_features(value, prefix=key, hash_buckets=hash_buckets))
    row.update(additions)
    return row


def flatten_nested(
    value: Any,
    *,
    prefix: str = "",
    sep: str = "__",
    max_depth: int = 3,
    max_string: int = 500,
    drop_key: Callable[[str], bool] | None = is_noisy_key,
) -> dict[str, Any]:
    """Flatten scalar leaves of a nested mapping into one dictionary.

    Lists are intentionally not flattened: they are relational children and
    should be expanded with :func:`explode_list_column` (or an equivalent
    streaming use of :func:`flatten_nested`). Empty mappings and unsupported
    objects are omitted. Strings are truncated so one paste/bin dump cannot
    dominate a table.
    """
    out: dict[str, Any] = {}

    def visit(obj: Any, path: str, depth: int) -> None:
        if isinstance(obj, Mapping):
            if depth >= max_depth:
                return
            for key, child in obj.items():
                part = clean_key(key)
                child_path = f"{path}{sep}{part}" if path else part
                visit(child, child_path, depth + 1)
            return
        if isinstance(obj, (list, tuple)):
            return
        if not is_scalar(obj) or not path:
            return
        if drop_key is not None and drop_key(path):
            return
        if isinstance(obj, str):
            obj = obj[:max_string]
        out[path] = obj

    visit(value, prefix, 0)
    return out


def scalar_list_value(values: Iterable[Any], *, max_items: int = 8) -> str | None:
    """Represent a list of scalars as a compact pipe-separated categorical string."""
    vals: list[str] = []
    for value in values:
        if not is_scalar(value) or value is None:
            continue
        vals.append(str(value))
        if len(vals) >= max_items:
            break
    return "|".join(vals) if vals else None


def explode_list_column(
    df: pd.DataFrame,
    column: str,
    *,
    parent_key: str,
    carry_columns: Iterable[str] = (),
    index_column: str = "item_index",
    prefix: str = "item",
    max_depth: int = 3,
    drop_key: Callable[[str], bool] | None = is_noisy_key,
) -> pd.DataFrame:
    """Explode a list-of-objects column into a child dataframe.

    Every output row carries `parent_key`, `carry_columns`, and the item's
    zero-based position. Scalar item fields are flattened with
    :func:`flatten_nested`; nested lists inside an item are omitted and can be
    exploded into a further generation by calling this function again.
    """
    carry = [parent_key, *carry_columns]
    rows: list[dict[str, Any]] = []
    for row in df[carry + [column]].itertuples(index=False, name=None):
        *carried, values = row
        if not isinstance(values, list):
            continue
        for index, item in enumerate(values):
            if isinstance(item, Mapping):
                flat = flatten_nested(
                    item,
                    prefix=prefix,
                    max_depth=max_depth,
                    drop_key=drop_key,
                )
            elif is_scalar(item):
                flat = {prefix: item}
            else:
                continue
            child = dict(zip(carry, carried, strict=True))
            child[index_column] = index
            child.update(flat)
            rows.append(child)
    return pd.DataFrame(rows)


def relationalize_records(
    records: Iterable[Mapping[str, Any]],
    *,
    root_name: str = "events",
    primary_key: str = "id",
    time_col: str | None = None,
    max_depth: int = 3,
    text_leaf_keys: Iterable[str] = ("message", "name", "title", "body"),
    drop_key: Callable[[str], bool] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, str]]]:
    """Convert homogeneous nested JSON records into linked relational tables.

    Scalar dictionary leaves stay on their nearest parent row. Every list of
    objects becomes a child table. Nested lists are supported recursively:
    each generated row receives a surrogate ``<table>_row_id`` that deeper
    lists can reference. The returned foreign-key map is shaped as
    ``{table: {column: parent_table}}`` and can be passed to ``schema_entry``.
    """
    drop = drop_key or is_noisy_key
    rows: dict[str, list[dict[str, Any]]] = {root_name: []}
    fkeys: dict[str, dict[str, str]] = {}
    row_counters: dict[str, int] = {}

    def next_row_id(table: str) -> int:
        row_counters[table] = row_counters.get(table, 0) + 1
        return row_counters[table]

    def split_scalars(
        mapping: Mapping[str, Any],
        *,
        prefix: str,
        depth: int,
    ) -> tuple[dict[str, Any], list[tuple[str, Any]]]:
        scalars: dict[str, Any] = {}
        lists: list[tuple[str, Any]] = []
        for key, value in mapping.items():
            cleaned = clean_key(key)
            full_key = f"{prefix}__{cleaned}" if prefix else cleaned
            if isinstance(value, list):
                lists.append((cleaned, value))
            elif isinstance(value, Mapping) and depth < max_depth:
                child_scalars, child_lists = split_scalars(
                    value, prefix=full_key, depth=depth + 1
                )
                scalars.update(child_scalars)
                lists.extend(
                    (f"{cleaned}__{child_name}", child_value)
                    for child_name, child_value in child_lists
                )
            elif (
                value is None or isinstance(value, str | int | float | bool)
            ) and not drop(full_key):
                scalars[full_key] = value[:500] if isinstance(value, str) else value
        return scalars, lists

    def emit_lists(
        lists: list[tuple[str, Any]],
        *,
        parent_table: str,
        parent_column: str,
        parent_value: Any,
        parent_time: Any,
    ) -> None:
        for list_name, values in lists:
            table = f"{parent_table}_{list_name.replace('__', '_')}"
            rows.setdefault(table, [])
            fkeys.setdefault(table, {})[parent_column] = parent_table
            row_id_column = f"{table}_row_id"
            for index, item in enumerate(values):
                row_id = next_row_id(table)
                row: dict[str, Any] = {
                    parent_column: parent_value,
                    row_id_column: row_id,
                    "item_index": index,
                }
                if time_col is not None:
                    row[time_col] = parent_time
                nested_lists: list[tuple[str, Any]] = []
                if isinstance(item, Mapping):
                    scalars, nested_lists = split_scalars(item, prefix="item", depth=1)
                    augment_text_features(scalars, include_leaf_keys=text_leaf_keys)
                    row.update(scalars)
                elif item is not None:
                    row["item"] = item if not isinstance(item, str) else item[:500]
                rows[table].append(row)
                if nested_lists:
                    emit_lists(
                        nested_lists,
                        parent_table=table,
                        parent_column=row_id_column,
                        parent_value=row_id,
                        parent_time=parent_time,
                    )

    for record in records:
        if primary_key not in record:
            raise ValueError(f"record is missing primary key {primary_key!r}")
        root_scalars, root_lists = split_scalars(record, prefix="", depth=1)
        root_scalars[primary_key] = record[primary_key]
        if time_col is not None:
            root_scalars[time_col] = record.get(time_col)
        rows[root_name].append(root_scalars)
        emit_lists(
            root_lists,
            parent_table=root_name,
            parent_column=primary_key,
            parent_value=record[primary_key],
            parent_time=record.get(time_col) if time_col else None,
        )

    tables = {
        name: pd.DataFrame(table_rows)
        for name, table_rows in rows.items()
        if table_rows
    }
    return tables, {name: fkeys.get(name, {}) for name in tables}


def relational_schema(
    tables: Mapping[str, pd.DataFrame],
    fkeys: Mapping[str, Mapping[str, str]],
    *,
    root_name: str = "events",
    primary_key: str = "id",
    time_col: str | None = None,
    path_prefix: str = "tables",
) -> dict[str, dict[str, Any]]:
    """Build RPI ``database.yaml`` entries for relationalized tables."""
    schema: dict[str, dict[str, Any]] = {}
    for name, frame in tables.items():
        generated_key = f"{name}_row_id"
        pkey = primary_key if name == root_name else generated_key if generated_key in frame else None
        schema[name] = schema_entry(
            frame,
            pkey=pkey,
            time_col=time_col,
            fkeys=fkeys.get(name, {}),
            path=f"{path_prefix}/{name}.parquet",
        )
    return schema


def schema_entry(
    df: pd.DataFrame,
    *,
    path: str,
    pkey: str | None = None,
    time_col: str | None = None,
    fkeys: dict[str, str] | None = None,
    columns: list[str] | None = None,
) -> dict[str, Any]:
    """Build one RPI `database.yaml` table entry for a prepared dataframe."""
    entry: dict[str, Any] = {"path": path}
    if pkey is not None:
        entry = {"pkey": pkey, **entry}
    if time_col is not None:
        entry["time_col"] = time_col
    if fkeys:
        entry["fkeys"] = dict(fkeys)
    entry["columns"] = columns or list(df.columns)
    return entry
