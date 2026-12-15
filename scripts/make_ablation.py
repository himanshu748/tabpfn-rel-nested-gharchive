"""Write the events-only ablation database used to isolate nested-list value."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/gharchive"))
    args = parser.parse_args()
    database_path = args.data_dir / "database.yaml"
    database = yaml.safe_load(database_path.read_text())
    ablated = {name: database[name] for name in ("repos", "actors", "events")}
    out = args.data_dir / "database_no_nested.yaml"
    out.write_text(yaml.safe_dump(ablated, sort_keys=False))
    print(out)


if __name__ == "__main__":
    main()
