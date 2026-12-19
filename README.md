# NestedRel for TabPFN-Rel

**[▶ Play the 27-second demo](https://himanshu748.github.io/tabpfn-workshop/nested/)** · [Full walkthrough on YouTube](https://youtu.be/XoPVF-mJxnQ)

[![CI](https://github.com/himanshu748/tabpfn-rel-nested-gharchive/actions/workflows/ci.yml/badge.svg)](https://github.com/himanshu748/tabpfn-rel-nested-gharchive/actions/workflows/ci.yml)

Advent of TabPFN-4, Door 15 (TabPFN-Rel Challenge).

**Teaching TabPFN-Rel to read the dictionaries, lists, and sequences hiding inside real event payloads — then proving it on 884k public GitHub events.**

TabPFN-Rel already understands linked relational tables. Real event streams often arrive one step earlier than that: JSON records whose fields are nested dictionaries and arrays. The usual answer is a brittle, hand-written flattening pass. NestedRel makes that step relational and reusable:

1. `relationalize_records()` converts homogeneous nested JSON records into linked tables, including recursively nested lists.
2. `flatten_nested()` and `explode_list_column()` expose the smaller primitives when a pipeline needs explicit control.
3. `text_features()` makes long strings visible to feature synthesis through fixed lexical statistics and fixed token-hash buckets — no vocabulary is learned from the future.
4. `relational_schema()` emits ordinary RPI/`database.yaml` entries, so TabPFN-Rel can follow the new foreign-key paths with Deep Feature Synthesis.

```mermaid
flowchart LR
    J[Nested JSON events<br/>GH Archive] --> F[flatten_nested<br/>dicts to parent__child columns]
    J --> E[explode_list_column<br/>lists to child tables, recursively]
    F --> EV[events]
    E --> C1[event_commits]
    E --> C2[event_*_labels / reviewers]
    C1 --> T[text_features<br/>fixed lexical stats + hash buckets]
    EV --> S[relational_schema<br/>RPI database.yaml + foreign keys]
    C1 --> S
    C2 --> S
    T --> S
    S --> R[TabPFN-Rel<br/>Deep Feature Synthesis at the cutoff]
    R --> P[Push in next 30 min?]
```

The demonstration uses the public GH Archive stream. A deterministic repository slice keeps the benchmark small enough for a laptop while preserving complete histories for every selected repository.

**Video:** [3-minute NestedRel walkthrough](https://youtu.be/XoPVF-mJxnQ).

## The prediction task

> Among repositories with any public GitHub event in the previous 30 minutes, which repositories receive at least one `PushEvent` in the next 30 minutes?

This is a repository-pulse forecasting problem. A maintainer dashboard, trending-repository monitor, or CI capacity planner cares about the answer because pushes are the event that usually triggers downstream work.

The entity is a repository. The label is computed only from forward-window events; the scored population is selected only from backward-window events.

## Data and relational shape

Source: [GH Archive](https://www.gharchive.org/) hourly public GitHub event export, 2 January 2024, hours 00–05 UTC.

The pipeline reads **884,273 raw events** and selects every event for repositories satisfying `repo_id % 10 == 3`. Sampling by repository rather than by event is deliberate: the future-window label is still exact for each selected repository. One duplicate source event is dropped because `event_id` is the primary key.

| table | rows | relationship |
| --- | ---: | --- |
| `repos` | 21,120 | entity table |
| `actors` | 16,856 | actor lookup |
| `events` | 70,001 | links repos and actors; scalar payload dictionaries flattened here |
| `event_commits` | 59,927 | `payload.commits[]` exploded into a child table |
| `event_issue_labels` | 3,794 | `payload.issue.labels[]` exploded |
| `event_pr_labels` | 3,155 | `payload.pull_request.labels[]` exploded |
| `event_pr_requested_reviewers` | 1,079 | `payload.pull_request.requested_reviewers[]` exploded |

The important part is not GitHub specifically. The same pattern appears in clickstreams (`items[]`), payment events (`line_items[]`), application logs (`labels[]`, `context{}`), and warehouse JSON columns.

## Results

Held-out test anchor: `2024-01-02 05:00 UTC`, **2,223 repository rows**, positive rate **24.79%**. All models use the same temporal labels.

| model | average precision | ROC AUC | accuracy | F1 |
| --- | ---: | ---: | ---: | ---: |
| Constant global | 0.2479 | 0.5000 | 0.7521 | 0.0000 |
| Constant per-repository | 0.5055 | 0.7471 | 0.8268 | 0.6058 |
| LightGBM, entity columns only | 0.6206 | 0.7363 | 0.8376 | 0.5281 |
| LightGBM, hand-engineered event windows | 0.7516 | 0.8642 | 0.8489 | **0.6300** |
| TabPFN-Rel, events-only ablation | 0.7766 | 0.8766 | 0.8556 | **0.6365** |
| **TabPFN-Rel + NestedRel** | **0.7873** | **0.8828** | **0.8565** | 0.6260 |

![Metric comparison](docs/assets/results.png)

The strongest baseline is not the entity-only GBDT: `lightgbm-handcrafted-window` uses 80 leakage-safe features for event counts, recency, actor diversity, push sizes, commit/label/reviewer rows, and fixed token buckets in the previous 30 minutes and prior history. TabPFN-Rel + NestedRel still improves over it by **+0.0357 average precision** and **+0.0186 ROC AUC**.

Against the events-only TabPFN-Rel ablation, the nested-list representation adds **+0.0107 average precision** and **+0.0062 ROC AUC**. The events-only ablation has a slightly better F1 at the default 0.5 threshold; the ranking metrics are the more informative comparison for this imbalanced task.

### Representation ablations

| representation | average precision | ROC AUC |
| --- | ---: | ---: |
| Events only, no nested-list tables | 0.7766 | 0.8766 |
| Nested-list tables, structure only | 0.7820 | 0.8798 |
| **Nested-list tables + fixed lexical features** | **0.7873** | **0.8828** |
| Events only + scalar-dictionary lexical features | 0.7819 | 0.8810 |
| Nested-list tables + all scalar-dictionary lexical features | 0.7843 | 0.8816 |

Two honest observations:

- Child tables alone add a small gain (+0.0054 AP). Exposing commit-message and label text through fixed lexical statistics adds about the same again.
- Deriving lexical features for every parent title/body helps the events-only representation, but slightly dilutes the full nested model on this burst-dominated 30-minute task. The result is reported rather than hidden: nested text is useful, but more hashed text is not automatically better.

## One-event demo

`examples/nested_event.json` contains one push with a `commits` array, including a recursively nested `files` array. This command shows the exact relational output without downloading data or calling the API:

```bash
uv run python scripts/demo_nested.py
```

Output shape:

```text
events:                         one parent row with scalar payload fields
events_payload_commits:          two child rows linked by event_id
events_payload_commits_files:    two grandchild rows linked to their commit row
```

## Why this is an improvement, not just an application

The Door 15 brief explicitly asks whether TabPFN(-Rel) can be taught to handle data types like dictionaries, sequences, and lists. This repository is a small, complete answer:

- **Dictionaries:** recursively flattened with stable `parent__child` names, depth limits, URL/ID noise filtering, and string truncation.
- **Sequences/lists:** exploded into child tables with parent keys, cutoff timestamps, and item positions preserved; recursively nested lists get surrogate row keys.
- **Long strings:** represented with leakage-free length/word statistics and fixed hash buckets rather than a vocabulary learned from the dataset.
- **Relational schema generation:** `relational_schema()` emits RPI table entries and foreign-key mappings directly.
- **Temporal safety:** child rows copy the parent event timestamp, so rows after the prediction cutoff cannot leak into Deep Feature Synthesis.
- **Reusable package:** the transformation code is independent of GH Archive and has unit tests.

## Reproduce

Requires Python 3.12 and a Prior Labs API key. The raw download is about 323 MiB compressed.

```bash
git clone https://github.com/himanshu748/tabpfn-rel-nested-gharchive.git
cd tabpfn-rel-nested-gharchive
uv sync

./scripts/download_data.sh
uv run python scripts/prepare_gharchive.py
uv run python scripts/make_ablation.py

# Check split sizes and class balance.
uv run python scripts/check_labels.py

# Hosted TabPFN-4 inference.
export TABPFN_TOKEN=tabpfn_sk_...
OMP_NUM_THREADS=1 uv run python scripts/run_evaluation.py \
  tasks/repo_push_30m.yaml \
  --data-dir data/gharchive \
  --data-end '2024-01-02 05:59:59' \
  --models tabpfn-rel-client-latest \
  --out results/tabpfn_rel_nested.json
```

The default evaluation uses `n_trials=0`: one default TabPFN-Rel configuration, not a tuning sweep. Hosted inference consumes the caller's Prior Labs allowance.

Run the stronger GBDT baseline with:

```bash
uv run python scripts/run_strong_baseline.py
```

Run the unit tests and lint checks with:

```bash
uv run pytest -q
uv run ruff check src scripts tests video
```

## Leakage controls

- Labels use only `(timestamp, timestamp + 30 minutes]`; population selection uses only `(timestamp - 30 minutes, timestamp]`.
- Every generated child row copies `created_at` from its parent event and declares that column as `time_col`.
- The database is frozen at the test cutoff by TabPFN-Rel/RPI.
- The source is sampled by repository id before event filtering, so no selected repository has missing future pushes caused by row sampling.
- Token features use fixed hash functions; no vocabulary or category inventory is learned from future rows.
- `event_id` duplicates are removed because primary keys must be unique.
- Repository and actor `first_seen_at` values are availability timestamps, not outcome-derived fields.

## Repository layout

```text
src/nestedrel/               reusable nested-JSON relationalizer
scripts/prepare_gharchive.py GH Archive JSONL -> relational parquet + database.yaml
scripts/run_evaluation.py    constant/entity LightGBM/TabPFN-Rel scoring
scripts/run_strong_baseline.py hand-engineered event-window LightGBM baseline
scripts/make_ablation.py     events-only ablation schema
tasks/repo_push_30m.yaml     temporal prediction task
tests/                       unit tests for recursive dict/list normalization
video/make_video.py          explainer-video generation script
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
