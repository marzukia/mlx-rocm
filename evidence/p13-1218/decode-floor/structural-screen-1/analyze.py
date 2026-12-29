#!/usr/bin/env python3
import json
import re
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
records = {}
for path in root.rglob("*.json"):
    if path.name.startswith("structural-screen-analysis") or not path.name.endswith(
        "-unprofiled.json"
    ):
        continue
    data = json.loads(path.read_text())
    arm_dir = path.parent.name
    pair, arm = arm_dir.split("-", 1)
    face = path.parent.parent.name
    records[(face, pair, arm)] = {
        "path": path,
        "data": data,
        "wheel_so_md5": data.get("wheel_so_md5"),
        "valid": data.get("valid"),
        "stream_bank_match": data.get("stream_bank_match"),
        "stream_stable": data.get("stream_stable"),
        "complete": data.get("complete"),
        "steady_median_decode_ms": data.get("steady", {}).get("median_decode_ms"),
        "steady_decode_tok_s": data.get("steady", {}).get("decode_tok_s"),
        "cache_peak": max((r.get("cache_peak") or 0) for r in data.get("reps", [])),
    }


def steady(data):
    return {
        r["rep"]: r
        for r in data.get("reps", [])
        if not r.get("cold") and not r.get("error")
    }


pairs = []
for (face, pair, first), a in sorted(records.items()):
    for second in (
        "candidate",
        "revert_on",
        "revert_off",
        "revert_off_notiled",
        "revert_off_nowarp",
    ):
        b = records.get((face, pair, second))
        if not b or first == second:
            continue
        if (first, second) not in {
            ("candidate", "revert_on"),
            ("revert_on", "revert_off"),
            ("revert_off", "revert_off_notiled"),
            ("revert_off", "revert_off_nowarp"),
        }:
            continue
        left = steady(a["data"])
        right = steady(b["data"])
        ids = sorted(set(left) & set(right))
        if not ids:
            continue
        deltas = [right[i]["decode_wall_ms"] - left[i]["decode_wall_ms"] for i in ids]
        median = statistics.median(deltas)
        mean = statistics.mean(deltas)
        sd = statistics.stdev(deltas) if len(deltas) > 1 else None
        three_se = 3 * sd / (len(deltas) ** 0.5) if sd is not None else None
        pairs.append(
            {
                "face": face,
                "pair": pair,
                "comparison": f"{second}_minus_{first}",
                "steady_rep_ids": ids,
                "delta_ms": deltas,
                "median_delta_ms": median,
                "mean_delta_ms": mean,
                "sample_sd_ms": sd,
                "three_se_ms": three_se,
                "absolute_delta_exceeds_three_se": (
                    abs(median) > three_se if three_se is not None else None
                ),
            }
        )

session = (root / "session.log").read_text()
starts = re.findall(r"^SCREEN_ARM_START .*$", session, re.MULTILINE)
dones = re.findall(r"^SCREEN_ARM_DONE .*$", session, re.MULTILINE)
result = {
    "status": "PARTIAL_NOT_A_TERMINAL",
    "reason": "Stopped to run the required RULING-4644 GATE0b pair; no phi4-mini arms completed. The two no-warp attempts produced no result JSON: one rc=124 and one interrupted at handoff.",
    "completed_result_files": len(records),
    "arm_start_lines": len(starts),
    "arm_done_lines": len(dones),
    "timeout_lines": [line for line in dones if "rc=124" in line],
    "arms": [
        {k: v for k, v in item.items() if k not in ("path", "data")}
        | {"path": item["path"].relative_to(root).as_posix()}
        for item in records.values()
    ],
    "paired_comparisons": pairs,
    "raw_probe_logs": [p.relative_to(root).as_posix() for p in root.rglob("probe.log")],
}
print(json.dumps(result, indent=2, sort_keys=True))
