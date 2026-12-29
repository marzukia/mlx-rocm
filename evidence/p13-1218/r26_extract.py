#!/usr/bin/env python3
"""CPU-only extraction of the steady L32 GEMM shape multiset."""

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

MARKER = re.compile(r"B-R25-REP L=32 rep=(\d+)")
DECIDE = re.compile(
    r"\[gemm-decide\] M=(?P<M>\d+) N=(?P<N>\d+) K=(?P<K>\d+) "
    r"dt=(?P<dt>\d+) batch=(?P<batch>\d+) path=(?P<path>\S+) "
    r"algo=(?P<algo>\S+) ws_needed=(?P<ws_needed>\d+) "
    r"ws_granted=(?P<ws_granted>\d+) ws_ptr=(?P<ws_ptr>\S+)"
)
DTYPES = {14: "bfloat16"}


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r26_extract.py L32_LOG OUT_JSON")
    log_path, out_path = map(Path, sys.argv[1:])
    text = log_path.read_text(errors="replace")
    current = -1
    counts = {}
    for line in text.splitlines():
        marker = MARKER.search(line)
        if marker:
            current += 1
            continue
        if "B-R25-OUTPUT-GATE" in line:
            current = 999
        match = DECIDE.search(line)
        if not match:
            continue
        rep = current + 1
        values = {key: int(match.group(key)) for key in ("M", "N", "K", "dt", "batch")}
        values.update(
            path=match.group("path"),
            algo=match.group("algo"),
            ws_needed=int(match.group("ws_needed")),
            ws_granted=int(match.group("ws_granted")),
            ws_ptr=match.group("ws_ptr"),
        )
        key = (
            values["M"],
            values["N"],
            values["K"],
            values["dt"],
            values["batch"],
            values["path"],
            values["algo"],
        )
        counts.setdefault(rep, Counter())[key] += 1
    steady_reps = [1, 2, 3, 4]
    if any(rep not in counts for rep in steady_reps):
        raise RuntimeError("missing steady rep in banked L32 log")
    reference = counts[steady_reps[0]]
    if any(counts[rep] != reference for rep in steady_reps[1:]):
        raise RuntimeError("steady reps have different GEMM class multisets")
    if sum(reference.values()) != 125:
        raise RuntimeError(
            "expected 125 steady GEMM decisions, got %d" % sum(reference.values())  # noqa: UP031
        )
    classes = []
    for key, count in sorted(reference.items()):
        M, N, K, dt, batch, path, algo = key
        if dt not in DTYPES:
            raise RuntimeError("unsupported replay dtype %d" % dt)  # noqa: UP031
        classes.append(
            {
                "M": M,
                "N": N,
                "K": K,
                "dt": dt,
                "dtype": DTYPES[dt],
                "batch": batch,
                "path": path,
                "algo": algo,
                "launches_per_rep": count,
                "launches_per_layer": count / 32,
                "replay_A_shape": [N, K],
                "replay_B_shape": [K, M],
                "replay_output_shape": [N, M],
            }
        )
    canonical = json.dumps(classes, sort_keys=True, separators=(",", ":")).encode()
    digest = sha256_bytes(canonical)
    payload = {
        "source_log": "evidence/p13-1218/r25a1/L32.log",
        "source_log_sha256": sha256_bytes(log_path.read_bytes()),
        "selection": "steady reps 1-4; rep 0 cold excluded",
        "layer_count": 32,
        "class_count": len(classes),
        "launches_per_rep": sum(reference.values()),
        "classes": classes,
        "shape_list_digest_sha256": digest,
        "replay_orientation": "backend M/N are column-major swapped; standalone A=[N,K], B=[K,M]",
        "parameter_count_definition": "sum of array.size over tree_flatten(model.parameters()) after depth truncation; loaded parameter-tree element count, not a config model-size metric",
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print("R26-SELECTION steady_reps=1,2,3,4 layer_count=32")
    for row in classes:
        print(
            "R26-CLASS M=%d N=%d K=%d dt=%d batch=%d path=%s algo=%s launches_per_rep=%d launches_per_layer=%.6f"  # noqa: UP031
            % (
                row["M"],
                row["N"],
                row["K"],
                row["dt"],
                row["batch"],
                row["path"],
                row["algo"],
                row["launches_per_rep"],
                row["launches_per_layer"],
            )
        )
    print(f"R26-SHAPE-DIGEST {digest}")
    print(
        "R26-EXTRACT-DONE classes=%d launches_per_rep=%d"  # noqa: UP031
        % (len(classes), sum(reference.values()))
    )


if __name__ == "__main__":
    main()
