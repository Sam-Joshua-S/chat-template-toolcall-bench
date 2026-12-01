#!/usr/bin/env python3
"""Write data/*.parquet from the released JSONL files.

The dataset that ships here is data/cases.jsonl and data/results.jsonl.
An earlier copy of this script read a machine-local dataset directory and
imported a module that is not in this repository. This one only converts the
local JSONL, and only when pyarrow is installed. `validate.py` does not need
parquet.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def main() -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        print("pyarrow is not installed; data/*.jsonl is the released form", file=sys.stderr)
        sys.exit(1)
    for name in ("cases", "results"):
        rows = load_jsonl(DATA / f"{name}.jsonl")
        pq.write_table(pa.Table.from_pylist(rows), DATA / f"{name}.parquet")
        print(f"wrote data/{name}.parquet ({len(rows)} rows)")


if __name__ == "__main__":
    main()
