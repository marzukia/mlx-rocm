#!/usr/bin/env python3
"""Compare R144 flag-off arrays with the banked R124 flag-off arrays."""

import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

CASES = [
    "d32",
    "d64",
    "d96",
    "d128",
    "rows32",
    "rows64",
    "rows128",
    "rows512",
    "rows978",
    "heads_single",
    "heads_grouped",
]


def main():
    if len(sys.argv) != 4:
        raise SystemExit(
            "usage: r144_invariant.py CURRENT_FLAG0_DIR R124_FLAG0_DIR OUT_DIR"
        )
    current_dir, reference_dir, out_dir = map(Path, sys.argv[1:])
    out_dir.mkdir(parents=True, exist_ok=True)
    start_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    start_epoch = int(time.time())
    failed = 0
    rc = 0
    try:
        rows = []
        for name in CASES:
            current_path = current_dir / f"{name}.npy"
            reference_path = reference_dir / f"{name}.npy"
            current = np.load(current_path, allow_pickle=False)
            reference = np.load(reference_path, allow_pickle=False)
            if current.shape != reference.shape:
                raise RuntimeError(f"shape mismatch for {name}")
            equal = bool(np.array_equal(current, reference))
            delta = np.abs(current.astype(np.float64) - reference.astype(np.float64))
            row = {
                "case": name,
                "byte_identical_to_r124": equal,
                "current_output_sha256": hashlib.sha256(current.tobytes()).hexdigest(),
                "reference_output_sha256": hashlib.sha256(
                    reference.tobytes()
                ).hexdigest(),
                "max_abs": float(delta.max()),
            }
            rows.append(row)
            (out_dir / f"{name}.json").write_text(
                json.dumps(row, indent=2, sort_keys=True) + "\n"
            )
            print("R144-INVARIANT-CASE " + json.dumps(row, sort_keys=True), flush=True)
        summary = {
            "cases": rows,
            "shipped_invariant_pass": all(
                row["byte_identical_to_r124"] for row in rows
            ),
        }
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )
        print(
            "R144-INVARIANT-SUMMARY "
            + json.dumps(
                {"shipped_invariant_pass": summary["shipped_invariant_pass"]},
                sort_keys=True,
            ),
            flush=True,
        )
        rc = 0 if summary["shipped_invariant_pass"] else 1
        failed = int(not summary["shipped_invariant_pass"])
    except Exception as error:
        failed = 1
        rc = 1
        print(
            f"R144-INVARIANT-ABORT {type(error).__name__}: {error}",
            file=sys.stderr,
            flush=True,
        )
        raise
    finally:
        done_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        done_epoch = int(time.time())
        (out_dir / "session.env").write_text(
            f"start_iso={start_iso}\nstart_epoch={start_epoch}\ndone_iso={done_iso}\ndone_epoch={done_epoch}\n"
            f"elapsed_s={done_epoch - start_epoch}\nfailed={failed}\nrc={rc}\ngpu_used=false\nbuild=false\n"
        )
    print(f"R144-INVARIANT-SESSION-DONE failed={failed} rc={rc}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
