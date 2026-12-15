"""Utilities for making nested JSON relational for TabPFN-Rel."""

from nestedrel.core import (
    augment_text_features,
    clean_key,
    explode_list_column,
    flatten_nested,
    is_noisy_key,
    relational_schema,
    relationalize_records,
    scalar_list_value,
    schema_entry,
    text_features,
)

__all__ = [
    "augment_text_features",
    "clean_key",
    "explode_list_column",
    "flatten_nested",
    "is_noisy_key",
    "relational_schema",
    "relationalize_records",
    "scalar_list_value",
    "schema_entry",
    "text_features",
]
