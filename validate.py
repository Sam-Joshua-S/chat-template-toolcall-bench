#!/usr/bin/env python3
"""Check the released CTT-Bench files. Standard library only.

Confirms the headline counts in summary.json against data/cases.jsonl and
data/results.jsonl: 10 cases, 410 model-case rows, 41 models, and the
string-argument and tool-name results among templates that render dict arguments.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def main() -> None:
    cases = load_jsonl(ROOT / "data" / "cases.jsonl")
    results = load_jsonl(ROOT / "data" / "results.jsonl")
    summary = json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))

    if len(cases) != 10 or len(results) != 410:
        raise SystemExit(f"expected 10 cases and 410 results, got {len(cases)} and {len(results)}")
    if cases[0]["id"] != "C1_dict_args" or cases[9]["id"] != "C10_name_escape":
        raise SystemExit("case ids are not C1_dict_args ... C10_name_escape")
    for case in cases:
        messages = json.loads(case["messages_json"])
        tools = json.loads(case["tools_json"])
        if not messages[1]["tool_calls"] or not tools:
            raise SystemExit(f"{case['id']} is missing a tool call or a tool schema")

    model_ids = {row["model_id"] for row in results}
    if len(model_ids) != 41:
        raise SystemExit(f"expected 41 models, got {len(model_ids)}")

    dict_ok = {
        row["model_id"]
        for row in results
        if row["case_id"] == "C1_dict_args" and row["outcome"] == "pass"
    }
    string_status = Counter(
        row["status"]
        for row in results
        if row["case_id"] == "C2_string_args" and row["model_id"] in dict_ok
    )
    expected = {"fail_crash": 31, "fail_clear": 5, "pass": 3, "fail_double_encoded": 1}
    if len(dict_ok) != 40 or dict(string_status) != expected:
        raise SystemExit(f"C2 among dict-pass: {len(dict_ok)} {dict(string_status)}")
    raw_names = sum(
        1 for row in results if row["case_id"] == "C10_name_escape" and row["status"] == "fail_raw_name"
    )
    if raw_names != 40:
        raise SystemExit(f"expected 40 raw tool-name failures, got {raw_names}")

    if summary["of_dict_pass_string_crash"] != 31 or summary["n_perfect"] != 0:
        raise SystemExit("summary.json headline does not match the released results")
    if summary["C10_name_escape_raw"] != 40 or summary["n_repos_measured"] != 41:
        raise SystemExit("summary.json model counts do not match the released results")
    if summary["best_score"] != 9 or summary["n_with_best"] != 3:
        raise SystemExit("summary.json best-score counts changed")

    print("C2 among dict-pass:", len(dict_ok), dict(string_status))
    print("VALID")


if __name__ == "__main__":
    main()
