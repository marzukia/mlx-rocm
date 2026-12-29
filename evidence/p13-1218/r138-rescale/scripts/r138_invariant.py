#!/usr/bin/env python3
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
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
start_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
start_epoch = int(time.time())
failed = 0
rc = 0
try:
    results = []
    for name in CASES:
        current_path = Path(f"<HOME>/r138-sweep/flag0/{name}.npy")
        shipped_path = Path(f"<HOME>/r124-sweep/flag0/{name}.npy")
        for path in (current_path, shipped_path):
            if not path.is_file():
                raise FileNotFoundError(f"missing array: {path}")
        current = np.load(current_path)
        shipped = np.load(shipped_path)
        equal = bool(np.array_equal(current, shipped))
        delta = np.abs(current - shipped)
        item = {
            "case": name,
            "byte_identical_to_r124": equal,
            "current_output_sha256": hashlib.sha256(current.tobytes()).hexdigest(),
            "shipped_output_sha256": hashlib.sha256(shipped.tobytes()).hexdigest(),
            "max_abs": float(delta.max()),
        }
        results.append(item)
        (OUT / f"{name}.json").write_text(
            json.dumps(item, indent=2, sort_keys=True) + "\n"
        )
        print("R138-INVARIANT-CASE " + json.dumps(item, sort_keys=True), flush=True)
    summary = {
        "cases": results,
        "shipped_invariant_pass": all(
            item["byte_identical_to_r124"] for item in results
        ),
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(
        "R138-INVARIANT-SUMMARY "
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
        f"R138-INVARIANT-ABORT {type(error).__name__}: {error}",
        file=sys.stderr,
        flush=True,
    )
    raise
finally:
    done_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    done_epoch = int(time.time())
    (OUT / "session.env").write_text(
        f"start_iso={start_iso}\nstart_epoch={start_epoch}\ndone_iso={done_iso}\ndone_epoch={done_epoch}\nelapsed_s={done_epoch - start_epoch}\nfailed={failed}\nrc={rc}\ngpu_used=false\n"
    )
print(f"R138-INVARIANT-SESSION-DONE failed={failed} rc={rc}", flush=True)
raise SystemExit(rc)
