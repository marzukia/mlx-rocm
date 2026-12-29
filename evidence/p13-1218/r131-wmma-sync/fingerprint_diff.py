#!/usr/bin/env python3
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PATHS = {
    "r124": ROOT
    / "evidence/p13-1218/r124-fullwidth-layout/sweep/r124-sweep-analysis.json",
    "r129": ROOT / "evidence/p13-1218/r129-kblock-handoff/sweep/analysis.json",
    "r131": HERE / "sweep/analysis.json",
}
FIELDS = ("max_abs", "entries_above_1e-3", "head_dim_index", "row_index")


def load(path):
    return {
        item["case"]: item["difference"]
        for item in json.loads(path.read_text())["cases"]
    }


def fingerprint(row):
    return {field: row[field] for field in FIELDS}


data = {name: load(path) for name, path in PATHS.items()}
names = sorted(data["r131"])
rows = []
for name in names:
    item = {"case": name}
    for label in PATHS:
        item[label] = fingerprint(data[label][name])
    item["r124_vs_r129"] = item["r124"] == item["r129"]
    item["r124_vs_r131"] = item["r124"] == item["r131"]
    item["r129_vs_r131"] = item["r129"] == item["r131"]
    item["all_three_identical"] = (
        item["r124_vs_r129"] and item["r124_vs_r131"] and item["r129_vs_r131"]
    )
    rows.append(item)
result = {
    "fields": list(FIELDS),
    "cases": rows,
    "all_three_identical_count": sum(row["all_three_identical"] for row in rows),
    "case_count": len(rows),
}
(HERE / "fingerprint-diff.json").write_text(
    json.dumps(result, indent=2, sort_keys=True) + "\n"
)
lines = []
for row in rows:
    lines.append("FINGERPRINT-DIFF " + json.dumps(row, sort_keys=True))
lines.append(
    "FINGERPRINT-DIFF-SUMMARY "
    + json.dumps(
        {
            "case_count": len(rows),
            "all_three_identical_count": result["all_three_identical_count"],
        },
        sort_keys=True,
    )
)
(HERE / "fingerprint-diff.log").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
