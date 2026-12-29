#!/usr/bin/env python3
"""Compute Gate 9B reference-repeat medians, spreads, and dispositions."""

import json
import statistics
import sys
from pathlib import Path


def load(out, index):
    path = out / f"start{index}.json"
    return json.loads(path.read_text()) if path.exists() else None


def stats(values):
    return {
        "values": values,
        "median": statistics.median(values) if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "spread": max(values) - min(values) if values else None,
    }


def main():
    out = Path(sys.argv[1])
    starts = {str(index): load(out, index) for index in range(1, 6)}
    if any(starts[str(index)] is None for index in range(1, 6)):
        raise SystemExit("one or more Gate 9B start records are missing")
    complete = [
        starts[str(index)]
        for index in range(1, 6)
        if starts[str(index)].get("status") == "COMPLETE"
    ]
    decode = [item["eval_tok_s"] for item in complete]
    prefill = [item["prompt_tok_s"] for item in complete]
    first_excluded_decode = [
        starts[str(index)]["eval_tok_s"]
        for index in range(2, 6)
        if starts[str(index)].get("status") == "COMPLETE"
    ]
    first_excluded_prefill = [
        starts[str(index)]["prompt_tok_s"]
        for index in range(2, 6)
        if starts[str(index)].get("status") == "COMPLETE"
    ]
    decode_stats = stats(decode)
    prefill_stats = stats(prefill)
    excluded_decode_stats = stats(first_excluded_decode)
    excluded_prefill_stats = stats(first_excluded_prefill)
    decode_deviation = (
        (decode_stats["median"] / 111.7 - 1.0) * 100 if decode_stats["median"] else None
    )
    prefill_deviation = (
        (prefill_stats["median"] / 9609.1 - 1.0) * 100
        if prefill_stats["median"]
        else None
    )
    spread_covers_decode = decode_stats["min"] <= 111.7 <= decode_stats["max"]
    spread_covers_prefill = prefill_stats["min"] <= 9609.1 <= prefill_stats["max"]
    sign_split = bool(
        decode_deviation is not None
        and prefill_deviation is not None
        and (decode_deviation < 0) != (prefill_deviation < 0)
    )
    if len(complete) != 5:
        status = "INCOMPLETE"
    elif abs(decode_deviation) <= 1.0:
        status = "ONE_SAMPLE_MISS"
    elif not spread_covers_decode:
        status = "MEASURED_ANCHOR_DEVIATION_WITH_SPREAD"
    else:
        status = "SPREAD_COVERS_GAP"
    leg_b_path = out / "leg-b.json"
    leg_b = (
        json.loads(leg_b_path.read_text())
        if leg_b_path.exists()
        else {"status": "NOT_BANKED"}
    )
    result = {
        "gate": "R454 Gate 9B reference repeats and timing-definition read",
        "status": status,
        "sign_split": sign_split,
        "verdict": "SPLIT" if sign_split else status,
        "anchor_action": (
            "MEASURED_ANCHOR_DEVIATION_WITH_SPREAD"
            if status == "MEASURED_ANCHOR_DEVIATION_WITH_SPREAD"
            else "NO_ANCHOR_CHANGE"
        ),
        "anchor_changed": False,
        "board_edited": False,
        "answer_key_repinned": False,
        "decode": {
            "frozen_tok_s": 111.7,
            "all_five": decode_stats,
            "first_excluded": excluded_decode_stats,
            "median_deviation_pct": decode_deviation,
            "spread_covers_frozen": spread_covers_decode,
        },
        "prefill": {
            "frozen_tok_s": 9609.1,
            "all_five": prefill_stats,
            "first_excluded": excluded_prefill_stats,
            "median_deviation_pct": prefill_deviation,
            "spread_covers_frozen": spread_covers_prefill,
        },
        "starts": starts,
        "leg_b": leg_b,
    }
    (out / "analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "status": status,
                "verdict": result["verdict"],
                "decode_median": decode_stats["median"],
                "decode_deviation_pct": decode_deviation,
                "prefill_median": prefill_stats["median"],
                "prefill_deviation_pct": prefill_deviation,
                "sign_split": sign_split,
            },
            sort_keys=True,
        )
    )
    return 0 if len(complete) == 5 else 1


if __name__ == "__main__":
    raise SystemExit(main())
