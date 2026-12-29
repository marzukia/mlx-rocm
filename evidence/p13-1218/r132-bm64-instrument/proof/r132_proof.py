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
LAUNCHED = {
    "d64",
    "d128",
    "rows64",
    "rows128",
    "rows512",
    "rows978",
    "heads_single",
    "heads_grouped",
}
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
start_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
start_epoch = int(time.time())
failed = 0
rc = 0


def path(round_name, flag, name):
    if round_name == "r124":
        return Path(f"<HOME>/r124-sweep/flag{flag}/{name}.npy")
    if round_name == "r129":
        return Path(f"<HOME>/r129-sweep/flag{flag}/{name}.npy")
    if round_name == "r131":
        return Path(f"<HOME>/r131-sweep/flag{flag}/{name}.npy")
    if round_name == "r132":
        return Path(f"<HOME>/r132-sweep/flag{flag}/{name}.npy")
    raise ValueError(round_name)


def load(path):
    if not path.is_file():
        raise FileNotFoundError(f"missing array: {path}")
    return np.load(path)


try:
    results = []
    for name in CASES:
        current = load(path("r132", 2, name))
        control = load(path("r132", 0, name))
        delta = np.abs(current - control)
        row_delta = np.max(delta, axis=-1)
        differing = np.any(row_delta > 0, axis=(0, 1))
        indices = np.flatnonzero(differing)
        first = int(indices[0]) if indices.size else None
        item = {
            "case": name,
            "launched_case": name in LAUNCHED,
            "output_sha256": hashlib.sha256(current.tobytes()).hexdigest(),
            "first_differing_row": first,
            "differing_rows": int(differing.sum()),
            "total_rows": int(differing.size),
            "entries_above_1e-3": int((delta > 1e-3).sum()),
            "max_abs": float(delta.max()),
            "digest_different_from": {},
        }
        for previous in ("r124", "r129", "r131"):
            other = load(path(previous, 1, name))
            item["digest_different_from"][previous] = not np.array_equal(current, other)
        item["digest_different_from_all_previous"] = all(
            item["digest_different_from"].values()
        )
        item["boundary_not_64"] = first is None or first < 64
        results.append(item)
        (OUT / f"{name}.json").write_text(
            json.dumps(item, indent=2, sort_keys=True) + "\n"
        )
        print("R132-PROOF-CASE " + json.dumps(item, sort_keys=True), flush=True)
    launched = [item for item in results if item["launched_case"]]
    summary = {
        "cases": results,
        "launched_count": len(launched),
        "digest_different_from_all_previous_count": sum(
            item["digest_different_from_all_previous"] for item in launched
        ),
        "boundary_not_64_count": sum(item["boundary_not_64"] for item in launched),
        "execution_proof_pass": all(
            item["digest_different_from_all_previous"] for item in launched
        ),
        "block_boundary_framing_dead": all(
            item["boundary_not_64"] for item in launched
        ),
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(
        "R132-PROOF-SUMMARY "
        + json.dumps(
            {k: v for k, v in summary.items() if k != "cases"}, sort_keys=True
        ),
        flush=True,
    )
    rc = 0
except Exception as error:
    failed = 1
    rc = 1
    print(
        f"R132-PROOF-ABORT {type(error).__name__}: {error}", file=sys.stderr, flush=True
    )
    raise
finally:
    done_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    done_epoch = int(time.time())
    (OUT / "session.env").write_text(
        f"start_iso={start_iso}\nstart_epoch={start_epoch}\ndone_iso={done_iso}\ndone_epoch={done_epoch}\nelapsed_s={done_epoch - start_epoch}\nfailed={failed}\nrc={rc}\ngpu_used=false\n"
    )
print(f"R132-PROOF-SESSION-DONE failed={failed} rc={rc}", flush=True)
raise SystemExit(rc)
