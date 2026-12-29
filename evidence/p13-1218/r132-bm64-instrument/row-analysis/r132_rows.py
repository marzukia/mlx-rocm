#!/usr/bin/env python3
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

CASES = [
    "d64",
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
    summary = []
    for name in CASES:
        paths = [Path(f"<HOME>/r132-sweep/flag{flag}/{name}.npy") for flag in (0, 2)]
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"missing array: {path}")
        control = np.load(paths[0])
        candidate = np.load(paths[1])
        if control.shape != candidate.shape:
            raise RuntimeError(f"shape mismatch for {name}")
        delta = np.abs(control - candidate)
        row_delta = np.max(delta, axis=-1)
        differing = np.any(row_delta > 0, axis=(0, 1))
        indices = np.flatnonzero(differing)
        first = int(indices[0]) if indices.size else None
        item = {
            "case": name,
            "shape": list(candidate.shape),
            "first_different_row_any": first,
            "differing_rows_any": int(differing.sum()),
            "total_sequence_rows": int(differing.size),
            "rows_0_31_bit_equal": bool(np.all(row_delta[:, :, :32] == 0)),
            "rows_0_63_bit_equal": (
                bool(np.all(row_delta[:, :, :64] == 0))
                if candidate.shape[2] >= 64
                else None
            ),
            "max_abs": float(delta.max()),
            "boundary_class": (
                "NO_DIFFERENCE"
                if first is None
                else ("BOUNDARY_32" if first < 64 else "BOUNDARY_64")
            ),
        }
        (OUT / f"{name}.json").write_text(
            json.dumps(item, indent=2, sort_keys=True) + "\n"
        )
        summary.append(item)
        print("R132-ROW-CASE " + json.dumps(item, sort_keys=True), flush=True)
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    rc = 0
except Exception as error:
    failed = 1
    rc = 1
    print(
        f"R132-ROW-ABORT {type(error).__name__}: {error}", file=sys.stderr, flush=True
    )
    raise
finally:
    done_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    done_epoch = int(time.time())
    (OUT / "session.env").write_text(
        f"start_iso={start_iso}\nstart_epoch={start_epoch}\ndone_iso={done_iso}\ndone_epoch={done_epoch}\nelapsed_s={done_epoch - start_epoch}\nfailed={failed}\nrc={rc}\ngpu_used=false\n"
    )
print(f"R132-ROW-SESSION-DONE failed={failed} rc={rc}", flush=True)
raise SystemExit(rc)
