#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path

PATTERN = re.compile(r"\[qmm-path\] PREFILL-SELECT M=(\d+) N=(\d+) K=(\d+) bits=(\d+)")
EXPECTED_RESIDENT_BYTES = 6272581632


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: r151_price.py R141_CONTROL_LOG")
    path = Path(sys.argv[1])
    segments = {}
    pending = []
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("R70-REP "):
            record = json.loads(line[len("R70-REP ") :])
            segments[record["rep"]] = pending
            pending = []
        else:
            pending.append(line)
    per_rep = []
    for rep, lines in sorted(segments.items()):
        counts = {}
        for line in lines:
            match = PATTERN.search(line)
            if match:
                shape = tuple(map(int, match.groups()))
                counts[shape] = counts.get(shape, 0) + 1
        per_rep.append({"rep": rep, "counts": counts})
    if len(per_rep) != 10:
        raise RuntimeError(f"expected 10 reps, got {len(per_rep)}")
    first = per_rep[0]["counts"]
    if any(row["counts"] != first for row in per_rep[1:]):
        raise RuntimeError("QMM shape counts differ between reps")
    if sum(first.values()) != 125:
        raise RuntimeError(f"expected 125 QMM calls, got {sum(first.values())}")
    rows = []
    totals = {
        "activation_bytes": 0,
        "full_width_weight_bytes": 0,
        "output_bytes": 0,
        "packed_weight_bytes": 0,
    }
    for (m, n, k, bits), count in sorted(first.items()):
        if bits != 8:
            raise RuntimeError(f"unexpected packed width: {bits}")
        activation = count * m * k * 2
        full_width = count * n * k * 2
        packed = count * n * k * (bits // 8)
        output = count * m * n * 2
        rows.append(
            {
                "count": count,
                "M": m,
                "N": n,
                "K": k,
                "bits": bits,
                "activation_bytes": activation,
                "full_width_weight_bytes": full_width,
                "packed_weight_bytes": packed,
                "output_bytes": output,
            }
        )
        totals["activation_bytes"] += activation
        totals["full_width_weight_bytes"] += full_width
        totals["packed_weight_bytes"] += packed
        totals["output_bytes"] += output
    if totals["full_width_weight_bytes"] != EXPECTED_RESIDENT_BYTES:
        raise RuntimeError(f"cache mismatch: {totals['full_width_weight_bytes']}")
    matrix_bytes = (
        totals["activation_bytes"]
        + totals["full_width_weight_bytes"]
        + totals["output_bytes"]
    )
    packed_matrix_bytes = (
        totals["activation_bytes"]
        + totals["packed_weight_bytes"]
        + totals["output_bytes"]
    )
    result = {
        "reps": len(per_rep),
        "qmm_calls_per_rep": sum(first.values()),
        "shape_counts": rows,
        "bytes": totals,
        "resident_cache_bytes": totals["full_width_weight_bytes"],
        "resident_cache_match": True,
        "idealized_matrix_bytes": matrix_bytes,
        "idealized_packed_matrix_bytes": packed_matrix_bytes,
        "full_width_weight_fraction": totals["full_width_weight_bytes"] / matrix_bytes,
        "packed_weight_fraction": totals["packed_weight_bytes"] / packed_matrix_bytes,
        "packed_byte_reduction": totals["full_width_weight_bytes"]
        - totals["packed_weight_bytes"],
        "caveat": "IDEALIZED_GEMM_TRAFFIC_NOT_MEASURED_DRAM_TRAFFIC_OR_WALL",
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
