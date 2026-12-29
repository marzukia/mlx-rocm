#!/usr/bin/env python3
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

CASES = ["heads_single", "rows64"]


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: r136_compare.py CONTROL_DIR CANDIDATE_DIR OUTPUT_DIR")
    control_dir, candidate_dir, out_dir = map(Path, sys.argv[1:])
    out_dir.mkdir(parents=True, exist_ok=True)
    failed = 0
    results = []
    for name in CASES:
        control_meta_path = control_dir / f"{name}.json"
        candidate_meta_path = candidate_dir / f"{name}.json"
        if not control_meta_path.is_file() or not candidate_meta_path.is_file():
            raise FileNotFoundError(f"missing result metadata for {name}")
        control_meta = json.loads(control_meta_path.read_text())
        candidate_meta = json.loads(candidate_meta_path.read_text())
        if control_meta["input_sha256"] != candidate_meta["input_sha256"]:
            raise RuntimeError(f"input digest mismatch for {name}")
        control = np.load(control_dir / f"{name}.npy")
        candidate = np.load(candidate_dir / f"{name}.npy")
        shipped_path = Path(f"<HOME>/r124-sweep/flag0/{name}.npy")
        if not shipped_path.is_file():
            raise FileNotFoundError(f"missing shipped array: {shipped_path}")
        shipped = np.load(shipped_path)
        control_matches_shipped = bool(np.array_equal(control, shipped))
        delta = np.abs(candidate - control)
        item = {
            "case": name,
            "input_sha256": control_meta["input_sha256"],
            "control_wheel_md5": control_meta["wheel_md5"],
            "candidate_wheel_md5": candidate_meta["wheel_md5"],
            "same_wheel": control_meta["wheel_md5"] == candidate_meta["wheel_md5"],
            "control_matches_uninstrumented_shipped": control_matches_shipped,
            "control_output_sha256": hashlib.sha256(control.tobytes()).hexdigest(),
            "candidate_output_sha256": hashlib.sha256(candidate.tobytes()).hexdigest(),
            "candidate_max_abs": float(delta.max()),
            "candidate_entries_above_1e-3": int((delta > 1e-3).sum()),
            "instrument_void": not control_matches_shipped,
        }
        results.append(item)
        (out_dir / f"comparison-{name}.json").write_text(
            json.dumps(item, indent=2, sort_keys=True) + "\n"
        )
        print("R136-GATE-CASE " + json.dumps(item, sort_keys=True), flush=True)
        failed |= int(not control_matches_shipped)
    summary = {"cases": results, "instrument_void": bool(failed)}
    (out_dir / "comparison.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(
        "R136-GATE-SUMMARY "
        + json.dumps({"instrument_void": bool(failed)}, sort_keys=True),
        flush=True,
    )
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
