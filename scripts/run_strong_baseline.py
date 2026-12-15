"""Hand-engineered LightGBM baseline using leakage-safe event-window aggregates."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import duckdb
import lightgbm as lgb
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)

WINDOW = pd.Timedelta(minutes=30)
EVENT_TYPES = [
    "PushEvent",
    "IssueCommentEvent",
    "PullRequestEvent",
    "IssuesEvent",
    "CreateEvent",
    "WatchEvent",
    "ForkEvent",
    "PullRequestReviewEvent",
    "PullRequestReviewCommentEvent",
    "DeleteEvent",
    "ReleaseEvent",
]


def numeric_sum(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series(dtype="float64")
    return frame.groupby("repo_id")[column].sum(min_count=1)


def aggregate_events(events: pd.DataFrame, anchor: pd.Timestamp, *, prior: bool) -> pd.DataFrame:
    if prior:
        part = events[events.created_at <= anchor]
        prefix = "prior"
    else:
        part = events[(events.created_at <= anchor) & (events.created_at > anchor - WINDOW)]
        prefix = "last30"
    if part.empty:
        return pd.DataFrame({"repo_id": []})
    out = part.groupby("repo_id").agg(
        **{
            f"{prefix}_events": ("event_id", "count"),
            f"{prefix}_actors": ("actor_id", "nunique"),
            f"{prefix}_push_size_sum": ("payload__size", "sum"),
            f"{prefix}_push_size_max": ("payload__size", "max"),
            f"{prefix}_pr_additions_sum": ("payload__pull_request__additions", "sum"),
            f"{prefix}_pr_deletions_sum": ("payload__pull_request__deletions", "sum"),
            f"{prefix}_pr_changed_files_sum": ("payload__pull_request__changed_files", "sum"),
            f"{prefix}_issue_comments_sum": ("payload__issue__comments", "sum"),
            f"{prefix}_reactions_sum": ("payload__issue__reactions__total_count", "sum"),
        }
    )
    type_counts = part.pivot_table(
        index="repo_id",
        columns="event_type",
        values="event_id",
        aggfunc="count",
        fill_value=0,
    )
    for event_type in EVENT_TYPES:
        out[f"{prefix}_type_{event_type.removesuffix('Event').lower()}"] = type_counts.get(
            event_type, pd.Series(0, index=out.index)
        )
    if prior:
        times = part.groupby("repo_id").created_at.agg(["min", "max"])
        out["prior_repo_seen_seconds"] = (anchor - times["min"]).dt.total_seconds()
        out["seconds_since_last_event"] = (anchor - times["max"]).dt.total_seconds()
        pushes = part[part.event_type == "PushEvent"].groupby("repo_id").created_at.max()
        out["seconds_since_last_push"] = (anchor - pushes).dt.total_seconds()
    return out.reset_index()


def aggregate_child(
    child: pd.DataFrame,
    events: pd.DataFrame,
    anchor: pd.Timestamp,
    name: str,
) -> pd.DataFrame:
    linked = child.merge(
        events[["event_id", "repo_id"]], on="event_id", how="left", validate="many_to_one"
    )
    part = linked[(linked.created_at <= anchor) & (linked.created_at > anchor - WINDOW)]
    if part.empty:
        return pd.DataFrame({"repo_id": []})
    aggregations: dict[str, tuple[str, str]] = {f"last30_{name}_rows": ("event_id", "count")}
    optional = {
        "item__distinct": "mean",
        "item__message__length": "mean",
        "item__message__words": "mean",
        "item__name__length": "mean",
        "item__name__words": "mean",
    }
    for column, agg in optional.items():
        if column in part:
            aggregations[f"last30_{name}_{column.removeprefix('item__')}"] = (column, agg)
    out = part.groupby("repo_id").agg(**aggregations)
    if "item__author__name" in part:
        out[f"last30_{name}_authors"] = part.groupby("repo_id")["item__author__name"].nunique()
    for bucket in range(8):
        column = f"item__message__token_bucket_{bucket}"
        if column in part:
            out[f"last30_{name}_message_bucket_{bucket}"] = part.groupby("repo_id")[column].mean()
        column = f"item__name__token_bucket_{bucket}"
        if column in part:
            out[f"last30_{name}_name_bucket_{bucket}"] = part.groupby("repo_id")[column].mean()
    return out.reset_index()


def compute_labels(task_path: str, data_dir: str, anchors: list[pd.Timestamp]) -> pd.DataFrame:
    spec = yaml.safe_load(Path(task_path).read_text())
    query = spec["query"].replace("{timedelta}", spec["timedelta"])
    con = duckdb.connect()
    base = Path(data_dir) / "tables"
    for table in ["repos", "events"]:
        con.register(table, pd.read_parquet(base / f"{table}.parquet"))
    frames = []
    for anchor in anchors:
        con.register("timestamp_df", pd.DataFrame({"timestamp": [anchor]}))
        frame = con.execute(query).df()
        frame["timestamp"] = pd.Timestamp(anchor)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def build_features(labels: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    events = tables["events"]
    rows = []
    for anchor in sorted(labels.timestamp.unique()):
        anchor = pd.Timestamp(anchor)
        anchor_rows = labels[labels.timestamp == anchor][["timestamp", "repo_id", "push_next"]].copy()
        for frame in [
            aggregate_events(events, anchor, prior=False),
            aggregate_events(events, anchor, prior=True),
            aggregate_child(tables["event_commits"], events, anchor, "commits"),
            aggregate_child(tables["event_issue_labels"], events, anchor, "issue_labels"),
            aggregate_child(tables["event_pr_labels"], events, anchor, "pr_labels"),
            aggregate_child(tables["event_pr_requested_reviewers"], events, anchor, "reviewers"),
        ]:
            anchor_rows = anchor_rows.merge(frame, on="repo_id", how="left")
        anchor_rows["anchor_minute"] = anchor.hour * 60 + anchor.minute
        rows.append(anchor_rows)
    features = pd.concat(rows, ignore_index=True)
    return labels[["timestamp", "repo_id", "push_next"]].merge(
        features,
        on=["timestamp", "repo_id", "push_next"],
        how="left",
        validate="one_to_one",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_yaml", nargs="?", default="tasks/repo_push_30m.yaml")
    parser.add_argument("--data-dir", default="data/gharchive")
    parser.add_argument("--data-end", default="2024-01-02 05:59:59")
    parser.add_argument("--out", type=Path, default=Path("results/lightgbm_handcrafted.json"))
    args = parser.parse_args()
    start = time.perf_counter()

    tables = {
        name: pd.read_parquet(Path(args.data_dir) / "tables" / f"{name}.parquet")
        for name in [
            "events",
            "event_commits",
            "event_issue_labels",
            "event_pr_labels",
            "event_pr_requested_reviewers",
        ]
    }
    train_anchors = list(pd.date_range("2024-01-02 00:20:00", "2024-01-02 03:50:00", freq="30min"))
    splits = {
        "train": compute_labels(args.task_yaml, args.data_dir, train_anchors),
        "val": compute_labels(args.task_yaml, args.data_dir, [pd.Timestamp("2024-01-02 04:20:00")]),
        "test": compute_labels(args.task_yaml, args.data_dir, [pd.Timestamp("2024-01-02 05:00:00")]),
    }
    frames = {name: build_features(df.copy(), tables) for name, df in splits.items()}
    drop = {"timestamp", "repo_id", "push_next"}
    columns = [column for column in frames["train"].columns if column not in drop]
    x_train = frames["train"][columns].apply(pd.to_numeric, errors="coerce")
    x_val = frames["val"][columns].apply(pd.to_numeric, errors="coerce")
    x_test = frames["test"][columns].apply(pd.to_numeric, errors="coerce")
    y_train = frames["train"].push_next
    y_val = frames["val"].push_next
    y_test = frames["test"].push_next

    model = lgb.LGBMClassifier(
        n_estimators=1200,
        learning_rate=0.035,
        num_leaves=63,
        min_child_samples=30,
        feature_fraction=0.75,
        bagging_fraction=0.85,
        bagging_freq=1,
        lambda_l2=0.2,
        random_state=0,
    )
    model.fit(
        x_train,
        y_train,
        eval_set=[(x_val, y_val)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(120, verbose=False)],
    )
    predictions = pd.Series(model.predict_proba(x_test)[:, 1], index=x_test.index)
    result = {
        "model": "lightgbm-handcrafted-window",
        "average_precision": round(float(average_precision_score(y_test, predictions)), 4),
        "accuracy": round(float(accuracy_score(y_test, predictions >= 0.5)), 4),
        "f1": round(float(f1_score(y_test, predictions >= 0.5)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, predictions)), 4),
        "seconds": round(time.perf_counter() - start, 2),
        "test_rows": len(y_test),
        "positive_rate": round(float(y_test.mean()), 4),
        "best_iteration": model.best_iteration_,
        "feature_count": len(columns),
    }
    args.out.write_text(json.dumps([result], indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
