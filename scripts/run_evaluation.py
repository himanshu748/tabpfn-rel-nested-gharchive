"""Fit baselines and TabPFN-Rel on the GH Archive task and save test metrics."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
from tabpfn_rel import PredictiveContext, PredictiveQuery

BASELINES = ["constant-global", "constant-per-entity", "lightgbm"]


def score(
    context: PredictiveContext,
    labels: pd.DataFrame,
    model: str,
    n_trials: int,
    cache_dir: str | None,
) -> dict[str, object]:
    """Fit one model, predict every labelled test row, and compute task metrics."""
    start = time.perf_counter()
    fitted = context.fit(model, n_trials=n_trials, cache_dir=cache_dir)
    batches = [
        fitted.predict(PredictiveQuery(entities=ids, at_timestamp=timestamp))
        for timestamp, ids in context.group_test_entities(labels)
    ]
    task = context.task
    scored = labels.merge(
        pd.concat(batches, ignore_index=True),
        on=[task.time_col, task.entity_col],
        how="left",
        validate="one_to_one",
    )
    predicted = scored[f"{task.target_col}_pred"]
    if predicted.isna().any():
        raise ValueError(f"{model} left {predicted.isna().sum()} test rows unscored")
    row: dict[str, object] = {"model": model}
    for metric in task.metrics:
        row[metric.__name__] = round(float(metric(scored[task.target_col], predicted)), 4)
    row["seconds"] = round(time.perf_counter() - start, 2)
    row["test_rows"] = len(labels)
    row["positive_rate"] = round(float(labels[task.target_col].mean()), 4)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_yaml")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--data-end", default=None)
    parser.add_argument("--backend", choices=("client", "local"), default="client")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--n-trials", type=int, default=0)
    parser.add_argument("--cache-dir", default=".cache/relarena")
    parser.add_argument("--out", type=Path, default=Path("results/metrics.json"))
    args = parser.parse_args()

    models = args.models or [*BASELINES, f"tabpfn-rel-{args.backend}-latest"]
    context = PredictiveContext.from_yaml(args.task_yaml, data_dir=args.data_dir)
    labels = context.compute_test_labels(data_end_timestamp=args.data_end)
    print(f"{len(labels):,} labelled test rows")

    rows = []
    for model in models:
        print(f"fitting {model}", flush=True)
        row = score(context, labels, model, args.n_trials, args.cache_dir)
        print(json.dumps(row), flush=True)
        rows.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
