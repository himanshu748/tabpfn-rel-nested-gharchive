"""Prepare a relational GH Archive sample for TabPFN-Rel.

The raw GH Archive files are newline-delimited JSON. Their `payload` column is
heterogeneous nested JSON. This script keeps every event for a deterministic
slice of repositories, flattens scalar payload dictionaries onto the event row,
and explodes nested object lists into child tables linked back to `events`.

The repository slice is by repository id, not by event row, so labels computed
from the selected repositories' event history remain exact.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import orjson
import pandas as pd
import yaml

from nestedrel import augment_text_features, flatten_nested, schema_entry

EVENT_NUMERIC_COLUMNS = {
    "payload__repository_id",
    "payload__push_id",
    "payload__size",
    "payload__distinct_size",
    "payload__number",
    "payload__pull_request__number",
    "payload__pull_request__comments",
    "payload__pull_request__review_comments",
    "payload__pull_request__commits",
    "payload__pull_request__additions",
    "payload__pull_request__deletions",
    "payload__pull_request__changed_files",
    "payload__issue__number",
    "payload__issue__comments",
    "payload__issue__reactions__total_count",
    "payload__comment__reactions__total_count",
    "payload__forkee__size",
    "payload__forkee__stargazers_count",
    "payload__forkee__watchers_count",
    "payload__forkee__forks_count",
}

# A compact but representative set: collaboration state, size/count fields,
# reaction counts, repository metadata carried by fork events, and short text.
EVENT_FEATURE_COLUMNS = [
    "payload__action",
    "payload__ref",
    "payload__ref_type",
    "payload__pusher_type",
    "payload__repository_id",
    "payload__push_id",
    "payload__size",
    "payload__distinct_size",
    "payload__number",
    "payload__master_branch",
    "payload__description",
    "payload__pull_request__number",
    "payload__pull_request__state",
    "payload__pull_request__locked",
    "payload__pull_request__title",
    "payload__pull_request__body",
    "payload__pull_request__draft",
    "payload__pull_request__merged",
    "payload__pull_request__mergeable_state",
    "payload__pull_request__comments",
    "payload__pull_request__review_comments",
    "payload__pull_request__commits",
    "payload__pull_request__additions",
    "payload__pull_request__deletions",
    "payload__pull_request__changed_files",
    "payload__pull_request__author_association",
    "payload__issue__number",
    "payload__issue__state",
    "payload__issue__locked",
    "payload__issue__title",
    "payload__issue__comments",
    "payload__issue__author_association",
    "payload__issue__reactions__total_count",
    "payload__issue__state_reason",
    "payload__comment__body",
    "payload__comment__author_association",
    "payload__comment__reactions__total_count",
    "payload__comment__path",
    "payload__review__body",
    "payload__review__state",
    "payload__review__author_association",
    "payload__release__tag_name",
    "payload__release__name",
    "payload__release__draft",
    "payload__release__prerelease",
    "payload__release__body",
    "payload__forkee__description",
    "payload__forkee__size",
    "payload__forkee__stargazers_count",
    "payload__forkee__watchers_count",
    "payload__forkee__forks_count",
    "payload__forkee__language",
]


def is_curated_payload_column(key: str) -> bool:
    if key in EVENT_FEATURE_COLUMNS:
        return True
    base, _, suffix = key.rpartition("__")
    return base in EVENT_FEATURE_COLUMNS and (
        suffix in {"length", "words", "unique_word_ratio"}
        or suffix.startswith("token_bucket_")
    )


def parse_ts(value: str) -> datetime:
    """Parse GH Archive's UTC ISO timestamp as a naive pandas-compatible time."""
    return datetime.fromisoformat(value.replace("Z", "+00:00")).replace(tzinfo=None)  # noqa: FURB162


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def flatten_list_item(item: Any, *, prefix: str) -> dict[str, Any]:
    """Flatten one nested-list item while tolerating scalar or malformed items."""
    if isinstance(item, dict):
        return augment_text_features(
            flatten_nested(item, prefix=prefix, max_depth=3),
            include_leaf_keys=("message", "name"),
            hash_buckets=8,
        )
    if item is None:
        return {}
    return {prefix: item}


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    raw_files = sorted(args.raw_dir.glob(args.pattern))
    if not raw_files:
        raise FileNotFoundError(f"no files match {args.pattern} in {args.raw_dir}")

    events: list[dict[str, Any]] = []
    commit_rows: list[dict[str, Any]] = []
    issue_label_rows: list[dict[str, Any]] = []
    pr_label_rows: list[dict[str, Any]] = []
    reviewer_rows: list[dict[str, Any]] = []
    repos: dict[int, dict[str, Any]] = {}
    actors: dict[int, dict[str, Any]] = {}
    source_rows = 0
    selected_rows = 0
    duplicate_events = 0
    seen_event_ids: set[int] = set()

    for path in raw_files:
        with gzip.open(path, "rb") as fh:
            for line in fh:
                source_rows += 1
                record = orjson.loads(line)
                repo = record.get("repo") or {}
                actor = record.get("actor") or {}
                try:
                    repo_id = int(repo["id"])
                except (KeyError, TypeError, ValueError):
                    continue
                if repo_id % args.modulus != args.remainder:
                    continue

                created_at = parse_ts(record["created_at"])
                event_id = int(record["id"])
                if event_id in seen_event_ids:
                    duplicate_events += 1
                    continue
                seen_event_ids.add(event_id)
                selected_rows += 1
                actor_id = int(actor["id"])
                repo_name = str(repo.get("name", ""))
                repos.setdefault(
                    repo_id,
                    {
                        "repo_id": repo_id,
                        "repo_name": repo_name,
                        "repo_owner": repo_name.split("/", 1)[0],
                        "first_seen_at": created_at,
                    },
                )
                repos[repo_id]["first_seen_at"] = min(
                    repos[repo_id]["first_seen_at"], created_at
                )
                actors.setdefault(
                    actor_id,
                    {
                        "actor_id": actor_id,
                        "actor_login": actor.get("login", ""),
                        "actor_display_login": actor.get("display_login", ""),
                        "first_seen_at": created_at,
                    },
                )
                actors[actor_id]["first_seen_at"] = min(
                    actors[actor_id]["first_seen_at"], created_at
                )

                payload = record.get("payload") or {}
                flat_payload = flatten_nested(payload, prefix="payload", max_depth=3)
                if args.scalar_text_features:
                    flat_payload = augment_text_features(flat_payload)
                event = {
                    "event_id": event_id,
                    "event_type": record.get("type"),
                    "created_at": created_at,
                    "actor_id": actor_id,
                    "repo_id": repo_id,
                    "is_public": bool(record.get("public", False)),
                }
                for key, value in flat_payload.items():
                    if is_curated_payload_column(key):
                        event[key] = value
                events.append(event)

                child_base = {
                    "event_id": event_id,
                    "created_at": created_at,
                }
                for index, item in enumerate(payload.get("commits") or []):
                    row = dict(child_base)
                    row["item_index"] = index
                    row.update(flatten_list_item(item, prefix="item"))
                    commit_rows.append(row)

                issue = payload.get("issue")
                if isinstance(issue, dict):
                    for index, item in enumerate(issue.get("labels") or []):
                        row = dict(child_base)
                        row["item_index"] = index
                        row.update(flatten_list_item(item, prefix="item"))
                        issue_label_rows.append(row)

                pull_request = payload.get("pull_request")
                if isinstance(pull_request, dict):
                    for index, item in enumerate(pull_request.get("labels") or []):
                        row = dict(child_base)
                        row["item_index"] = index
                        row.update(flatten_list_item(item, prefix="item"))
                        pr_label_rows.append(row)
                    for index, item in enumerate(
                        pull_request.get("requested_reviewers") or []
                    ):
                        row = dict(child_base)
                        row["item_index"] = index
                        row.update(flatten_list_item(item, prefix="item"))
                        reviewer_rows.append(row)

    tables_dir = args.out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    events_df = pd.DataFrame(events)
    for column in EVENT_NUMERIC_COLUMNS:
        if column in events_df:
            events_df[column] = pd.to_numeric(events_df[column], errors="coerce")
    repos_df = pd.DataFrame(repos.values())
    actors_df = pd.DataFrame(actors.values())
    commits_df = pd.DataFrame(commit_rows)
    issue_labels_df = pd.DataFrame(issue_label_rows)
    pr_labels_df = pd.DataFrame(pr_label_rows)
    reviewers_df = pd.DataFrame(reviewer_rows)

    frames = {
        "repos.parquet": repos_df,
        "actors.parquet": actors_df,
        "events.parquet": events_df,
        "event_commits.parquet": commits_df,
        "event_issue_labels.parquet": issue_labels_df,
        "event_pr_labels.parquet": pr_labels_df,
        "event_pr_requested_reviewers.parquet": reviewers_df,
    }
    for filename, frame in frames.items():
        frame.to_parquet(tables_dir / filename, index=False)

    database = {
        "repos": schema_entry(
            repos_df,
            pkey="repo_id",
            time_col="first_seen_at",
            path="tables/repos.parquet",
        ),
        "actors": schema_entry(
            actors_df,
            pkey="actor_id",
            time_col="first_seen_at",
            path="tables/actors.parquet",
        ),
        "events": schema_entry(
            events_df,
            pkey="event_id",
            time_col="created_at",
            fkeys={"repo_id": "repos", "actor_id": "actors"},
            path="tables/events.parquet",
        ),
        "event_commits": schema_entry(
            commits_df,
            time_col="created_at",
            fkeys={"event_id": "events"},
            path="tables/event_commits.parquet",
        ),
        "event_issue_labels": schema_entry(
            issue_labels_df,
            time_col="created_at",
            fkeys={"event_id": "events"},
            path="tables/event_issue_labels.parquet",
        ),
        "event_pr_labels": schema_entry(
            pr_labels_df,
            time_col="created_at",
            fkeys={"event_id": "events"},
            path="tables/event_pr_labels.parquet",
        ),
        "event_pr_requested_reviewers": schema_entry(
            reviewers_df,
            time_col="created_at",
            fkeys={"event_id": "events"},
            path="tables/event_pr_requested_reviewers.parquet",
        ),
    }
    database_path = args.out_dir / "database.yaml"
    database_path.write_text(yaml.safe_dump(database, sort_keys=False))

    manifest = {
        "source": "GH Archive hourly public GitHub event export",
        "source_urls": [f"https://data.gharchive.org/{p.name}" for p in raw_files],
        "downloaded_files": [
            {
                "path": str(p),
                "bytes": p.stat().st_size,
                "sha256": file_sha256(p),
            }
            for p in raw_files
        ],
        "selection": {
            "rule": f"repo_id % {args.modulus} == {args.remainder}",
            "source_rows_read": source_rows,
            "selected_events": selected_rows,
            "duplicate_events_dropped": duplicate_events,
        },
        "prepared_tables": {
            name: {"rows": len(frame), "columns": len(frame.columns)}
            for name, frame in frames.items()
        },
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/gharchive"))
    parser.add_argument("--pattern", default="2024-01-02-*.json.gz")
    parser.add_argument("--modulus", type=int, default=10)
    parser.add_argument("--remainder", type=int, default=3)
    parser.add_argument(
        "--scalar-text-features",
        action="store_true",
        help="also derive fixed lexical features for long strings in scalar payload dictionaries",
    )
    args = parser.parse_args()
    manifest = prepare(args)
    print(json.dumps(manifest["prepared_tables"], indent=2))
    print(json.dumps(manifest["selection"], indent=2))


if __name__ == "__main__":
    main()
