#!/usr/bin/env bash
set -euo pipefail

mkdir -p data/raw
for hour in 0 1 2 3 4 5; do
  url="https://data.gharchive.org/2024-01-02-${hour}.json.gz"
  out="data/raw/2024-01-02-${hour}.json.gz"
  if [[ ! -s "$out" ]]; then
    curl -L --retry 3 -sS -o "$out" "$url" &
  fi
done
wait
ls -lh data/raw/2024-01-02-*.json.gz
