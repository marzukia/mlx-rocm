#!/usr/bin/env python3
"""Reproduce the R175 tracked-.env interval ledger from git's index."""

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
THRESHOLD_EPOCH = 1797813716


def iso(epoch):
    return (
        datetime.fromtimestamp(epoch, timezone.utc).isoformat().replace("+00:00", "Z")
    )


def main():
    raw = subprocess.check_output(["git", "ls-files", "-z", "--", "*.env"], cwd=REPO)
    files = [item.decode() for item in raw.split(b"\0") if item]
    records = []
    missing_pair_files = []
    invalid_pair_files = []
    for relative in files:
        values = {}
        for line in (REPO / relative).read_text(errors="replace").splitlines():
            if "=" not in line or line.lstrip().startswith("#"):
                continue
            key, value = line.split("=", 1)
            values[key] = value
        if "start_epoch" not in values or "elapsed_s" not in values:
            missing_pair_files.append(relative)
            continue
        try:
            start = int(values["start_epoch"])
            elapsed = float(values["elapsed_s"])
        except (TypeError, ValueError):
            invalid_pair_files.append(relative)
            continue
        if start < THRESHOLD_EPOCH:
            continue
        records.append(
            {
                "path": relative,
                "start_iso": values.get("start_iso") or iso(start),
                "start_epoch": start,
                "end_epoch": start + elapsed,
                "elapsed_s": elapsed,
            }
        )
    ordered = sorted(
        records, key=lambda row: (row["start_epoch"], -row["end_epoch"], row["path"])
    )
    containers = []
    nested_drops = []
    for row in ordered:
        containing = next(
            (
                candidate
                for candidate in reversed(containers)
                if candidate["start_epoch"] <= row["start_epoch"]
                and candidate["end_epoch"] >= row["end_epoch"]
            ),
            None,
        )
        if containing is not None:
            nested_drops.append(
                {
                    "path": row["path"],
                    "start_iso": row["start_iso"],
                    "elapsed_s": row["elapsed_s"],
                    "contained_by": containing["path"],
                }
            )
        else:
            containers.append(row)
    merged = []
    for row in sorted(
        records, key=lambda item: (item["start_epoch"], item["end_epoch"])
    ):
        if merged and row["start_epoch"] <= merged[-1]["end_epoch"]:
            merged[-1]["end_epoch"] = max(merged[-1]["end_epoch"], row["end_epoch"])
        else:
            merged.append(
                {"start_epoch": row["start_epoch"], "end_epoch": row["end_epoch"]}
            )
    source_head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
    ).strip()
    payload = {
        "source_head": source_head,
        "threshold_epoch": THRESHOLD_EPOCH,
        "threshold_iso": iso(THRESHOLD_EPOCH),
        "tracked_env_count": len(files),
        "included_record_count": len(records),
        "missing_pair_count": len(missing_pair_files),
        "missing_pair_files": missing_pair_files,
        "invalid_pair_files": invalid_pair_files,
        "records": records,
        "nested_drops": nested_drops,
        "naive_sum_s": sum(row["elapsed_s"] for row in records),
        "union_s": sum(row["end_epoch"] - row["start_epoch"] for row in merged),
        "merged_intervals": merged,
    }
    json.dump(payload, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
