import pandas as pd

from nestedrel import (
    augment_text_features,
    explode_list_column,
    flatten_nested,
    relational_schema,
    relationalize_records,
    schema_entry,
    text_features,
)


def test_flatten_nested_dicts_and_drops_urls():
    row = flatten_nested(
        {
            "action": "opened",
            "issue": {
                "number": 42,
                "title": "Nested payloads work",
                "html_url": "https://example.invalid/42",
                "user": {"login": "octocat", "site_admin": False},
            },
        },
        prefix="payload",
    )
    assert row["payload__action"] == "opened"
    assert row["payload__issue__number"] == 42
    assert row["payload__issue__user__login"] == "octocat"
    assert "payload__issue__html_url" not in row


def test_flatten_nested_ignores_lists_for_child_expansion():
    row = flatten_nested({"commits": [{"sha": "abc"}], "size": 1}, prefix="payload")
    assert row == {"payload__size": 1}


def test_explode_list_column_links_children_to_parent():
    events = pd.DataFrame(
        {
            "event_id": [7, 8],
            "created_at": pd.to_datetime(["2024-01-01", "2024-01-01"]),
            "commits": [
                [{"sha": "a", "author": {"name": "Ada"}}, {"sha": "b"}],
                [{"sha": "c"}],
            ],
        }
    )
    children = explode_list_column(
        events,
        "commits",
        parent_key="event_id",
        carry_columns=["created_at"],
    )
    assert len(children) == 3
    assert children.loc[0, "event_id"] == 7
    assert children.loc[0, "item__author__name"] == "Ada"
    assert children.loc[1, "item_index"] == 1
    assert children.loc[2, "item__sha"] == "c"


def test_schema_entry_minimal_shape():
    df = pd.DataFrame({"event_id": [1], "created_at": [pd.Timestamp("2024-01-01")]})
    entry = schema_entry(df, pkey="event_id", time_col="created_at", path="tables/events.parquet")
    assert entry["pkey"] == "event_id"
    assert entry["time_col"] == "created_at"
    assert entry["columns"] == ["event_id", "created_at"]


def test_text_features_use_fixed_buckets():
    row = {"item__message": "fix: retry flaky webhook"}
    features = text_features(row["item__message"], prefix="item__message", hash_buckets=4)
    assert features["item__message__length"] == 24
    assert features["item__message__words"] == 4
    assert 1 <= sum(features[f"item__message__token_bucket_{i}"] for i in range(4)) <= 4
    augment_text_features(row, include_leaf_keys=("message",), hash_buckets=4)
    assert "item__message__token_bucket_0" in row


def test_relationalize_records_handles_nested_lists_recursively():
    tables, fkeys = relationalize_records(
        [
            {
                "event_id": 1,
                "created_at": "2024-01-01",
                "payload": {
                    "action": "opened",
                    "commits": [
                        {
                            "message": "fix nested json",
                            "files": [{"path": "a.py"}, {"path": "b.py"}],
                        }
                    ],
                },
            }
        ],
        root_name="events",
        primary_key="event_id",
        time_col="created_at",
    )
    assert set(tables) == {"events", "events_payload_commits", "events_payload_commits_files"}
    assert tables["events"].loc[0, "payload__action"] == "opened"
    commits = tables["events_payload_commits"]
    files = tables["events_payload_commits_files"]
    assert commits.loc[0, "event_id"] == 1
    assert commits.loc[0, "created_at"] == "2024-01-01"
    assert files.loc[0, "events_payload_commits_row_id"] == commits.loc[0, "events_payload_commits_row_id"]
    assert fkeys["events_payload_commits"] == {"event_id": "events"}
    assert fkeys["events_payload_commits_files"] == {"events_payload_commits_row_id": "events_payload_commits"}


def test_relational_schema_uses_generated_child_keys():
    tables, fkeys = relationalize_records(
        [{"event_id": 1, "created_at": "2024-01-01", "payload": {"commits": [{"message": "x"}]}}],
        root_name="events",
        primary_key="event_id",
        time_col="created_at",
    )
    schema = relational_schema(
        tables,
        fkeys,
        root_name="events",
        primary_key="event_id",
        time_col="created_at",
    )
    assert schema["events"]["pkey"] == "event_id"
    assert schema["events_payload_commits"]["pkey"] == "events_payload_commits_row_id"
    assert schema["events_payload_commits"]["fkeys"] == {"event_id": "events"}


def test_readme_demo_event_shape():
    """Pin the one-event demo output that the README describes."""
    import json
    from pathlib import Path

    example = Path(__file__).resolve().parents[1] / "examples" / "nested_event.json"
    tables, fkeys = relationalize_records(
        [json.loads(example.read_text())],
        root_name="events",
        primary_key="event_id",
        time_col="created_at",
    )
    assert {name: len(t) for name, t in tables.items()} == {
        "events": 1,
        "events_payload_commits": 2,
        "events_payload_commits_files": 2,
    }
    assert fkeys["events_payload_commits"] == {"event_id": "events"}
    assert fkeys["events_payload_commits_files"] == {
        "events_payload_commits_row_id": "events_payload_commits"
    }
    files = tables["events_payload_commits_files"]
    # grandchild rows inherit the parent event time, so DFS cutoffs cannot leak
    assert set(files["created_at"]) == {"2024-01-02T05:12:00Z"}
