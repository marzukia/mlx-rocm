#!/usr/bin/env python3
"""Compare the two R142 sweep arms without rerunning either arm."""

import json
import sys
from pathlib import Path

import numpy as np


def summary(delta, relative):
    flat_index = int(np.argmax(delta))
    index = np.unravel_index(flat_index, delta.shape)
    return {
        "max_abs": float(delta.max()),
        "mean_abs": float(delta.mean()),
        "max_relative": float(relative.max()),
        "entries_above_1e-3": int((delta > 1e-3).sum()),
        "total_entries": int(delta.size),
        "bitwise_equal": bool(np.all(delta == 0)),
        "batch_index": int(index[0]),
        "head_index": int(index[1]),
        "row_index": int(index[2]),
        "head_dim_index": int(index[3]),
    }


def main():
    if len(sys.argv) != 4:
        raise SystemExit(
            "usage: r142_sweep_compare.py CONTROL_DIR CANDIDATE_DIR OUTPUT_JSON"
        )
    control_dir, candidate_dir, output_path = (
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        Path(sys.argv[3]),
    )
    control_cases = sorted(control_dir.glob("*.json"))
    candidate_cases = sorted(candidate_dir.glob("*.json"))
    control_names = {p.stem for p in control_cases}
    candidate_names = {p.stem for p in candidate_cases}
    if control_names != candidate_names:
        raise RuntimeError(
            f"case mismatch: {sorted(control_names)} != {sorted(candidate_names)}"
        )
    results = []
    for control_meta_path in control_cases:
        name = control_meta_path.stem
        candidate_meta_path = candidate_dir / f"{name}.json"
        control_meta = json.loads(control_meta_path.read_text())
        candidate_meta = json.loads(candidate_meta_path.read_text())
        a = np.load(control_meta["output"]).astype(np.float64)
        b = np.load(candidate_meta["output"]).astype(np.float64)
        if a.shape != b.shape:
            raise RuntimeError(f"shape mismatch for {name}: {a.shape} != {b.shape}")
        if control_meta["input_sha256"] != candidate_meta["input_sha256"]:
            raise RuntimeError(f"input digest mismatch for {name}")
        delta = np.abs(b - a)
        relative = delta / np.maximum(np.abs(a), 1e-30)
        item = {
            "case": name,
            "axis": control_meta["axis"],
            "input_sha256": control_meta["input_sha256"],
            "input_digest_match": True,
            "input_shapes": control_meta["input_shapes"],
            "output_shape": list(a.shape),
            "control_output_sha256": control_meta["output_sha256"],
            "candidate_output_sha256": candidate_meta["output_sha256"],
            "control_wheel_md5": control_meta["wheel_md5"],
            "candidate_wheel_md5": candidate_meta["wheel_md5"],
            "difference": summary(delta, relative),
        }
        results.append(item)
    result = {
        "wheel_md5_control": results[0]["control_wheel_md5"],
        "wheel_md5_candidate": results[0]["candidate_wheel_md5"],
        "same_wheel": results[0]["control_wheel_md5"]
        == results[0]["candidate_wheel_md5"],
        "all_input_digests_match": all(x["input_digest_match"] for x in results),
        "cases": results,
    }
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    for item in results:
        d = item["difference"]
        print(
            "R142-SWEEP-CASE "
            + json.dumps(
                {
                    "case": item["case"],
                    "axis": item["axis"],
                    "input_sha256": item["input_sha256"],
                    "output_shape": item["output_shape"],
                    **d,
                },
                sort_keys=True,
            ),
            flush=True,
        )
    print(
        "R142-SWEEP-COMPARE "
        + json.dumps(
            {
                "same_wheel": result["same_wheel"],
                "all_input_digests_match": result["all_input_digests_match"],
                "cases": len(results),
                "output": str(output_path),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
