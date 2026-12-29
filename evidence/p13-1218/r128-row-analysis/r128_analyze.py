#!/usr/bin/env python3
"""R128 CPU-only row analysis of the banked R127 attempt2 arrays."""

import hashlib
import json
import sys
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
TIP = "1a670dbcc0f7d2bbb7ad476c4df61faeb35e5767"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit("usage: r128_analyze.py OUTPUT_DIR [ARRAY_ROOT]")
    out = Path(sys.argv[1])
    root = (
        Path(sys.argv[2]) if len(sys.argv) == 3 else Path("<HOME>/r127-repeat-attempt2")
    )
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    missing = []
    for case in CASES:
        for flag in (0, 1):
            path = root / f"flag{flag}" / f"{case}.rep0.npy"
            paths[(case, flag)] = path
            if not path.is_file():
                missing.append(str(path))
    if missing:
        abort = {
            "status": "R128_ABORT",
            "reason": "missing_file",
            "missing_paths": missing,
        }
        (out / "abort.json").write_text(
            json.dumps(abort, indent=2, sort_keys=True) + "\n"
        )
        print("R128-ABORT " + json.dumps(abort, sort_keys=True), flush=True)
        return 2
    summaries = []
    row_log = (out / "per-query-row.jsonl").open("w")
    for case in CASES:
        arrays = {}
        metadata = {}
        for flag in (0, 1):
            path = paths[(case, flag)]
            array = np.load(path, allow_pickle=False)
            arrays[flag] = array
            metadata[flag] = {
                "path": str(path),
                "sha256": sha256(path),
                "shape": list(array.shape),
                "dtype": str(array.dtype),
            }
        a, b = arrays[0], arrays[1]
        if a.shape != b.shape or a.ndim != 4:
            abort = {
                "status": "R128_ABORT",
                "reason": "shape_mismatch",
                "case": case,
                "flag0_shape": list(a.shape),
                "flag1_shape": list(b.shape),
            }
            (out / "abort.json").write_text(
                json.dumps(abort, indent=2, sort_keys=True) + "\n"
            )
            print("R128-ABORT " + json.dumps(abort, sort_keys=True), flush=True)
            return 3
        delta = np.abs(b.astype(np.float64) - a.astype(np.float64))
        batch, heads, rows, _head_dim = a.shape
        axes = (0, 1, 3)
        entries_any = np.count_nonzero(delta != 0, axis=axes)
        entries_gt = np.count_nonzero(delta > 1e-3, axis=axes)
        rows_any = entries_any > 0
        rows_gt = entries_gt > 0
        first_any = int(np.argmax(rows_any)) if rows_any.any() else None
        first_gt = int(np.argmax(rows_gt)) if rows_gt.any() else None
        evaluated = min(32, rows)
        first_32_equal = bool(np.all(delta[:, :, :evaluated, :] == 0))
        per_row = []
        for row in range(rows):
            item = {
                "row": row,
                "entries_different_at_all": int(entries_any[row]),
                "entries_different_gt_1e-3": int(entries_gt[row]),
                "different_at_all": bool(rows_any[row]),
                "different_gt_1e-3": bool(rows_gt[row]),
            }
            per_row.append(item)
            row_log.write(json.dumps({"case": case, **item}, sort_keys=True) + "\n")
        row_log.flush()
        if first_any is None:
            read_class = "NO_DIFFERENCE"
        elif first_32_equal and first_any >= 32:
            read_class = "READ_A_BLOCK_LOCAL"
        elif first_any < 32:
            read_class = "READ_B_CROSS_BLOCK"
        elif rows_any.all():
            read_class = "READ_C_UNIFORM"
        else:
            read_class = "MIXED"
        summary = {
            "case": case,
            "flag0": metadata[0],
            "flag1": metadata[1],
            "shape": list(a.shape),
            "sequence_rows": rows,
            "batch_head_rows": batch * heads,
            "total_scalar_entries": int(a.size),
            "row_counts": {
                "sequence_rows": rows,
                "batch_head_rows": batch * heads,
                "scalar_entries": int(a.size),
            },
            "first_different_row_any": first_any,
            "first_different_row_gt_1e-3": first_gt,
            "differing_rows_any": int(rows_any.sum()),
            "differing_rows_gt_1e-3": int(rows_gt.sum()),
            "total_sequence_rows": rows,
            "all_rows_different_any": bool(rows_any.all()),
            "rows_0_31_bit_equal": first_32_equal,
            "first_32_rows_evaluated": evaluated,
            "first_32_rows_max_abs": (
                float(delta[:, :, :evaluated, :].max()) if evaluated else 0.0
            ),
            "max_abs": float(delta.max()),
            "entries_different_at_all": int((delta != 0).sum()),
            "entries_different_gt_1e-3": int((delta > 1e-3).sum()),
            "row_count_uniform": bool(np.all(entries_any == entries_any[0])),
            "read_class": read_class,
            "per_query_row": per_row,
        }
        (out / f"{case}.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )
        summaries.append(summary)
        print(
            "R128-CASE "
            + json.dumps(
                {k: v for k, v in summary.items() if k != "per_query_row"},
                sort_keys=True,
            ),
            flush=True,
        )
    row_log.close()
    all_rows = all(x["all_rows_different_any"] for x in summaries)
    all_with_differences = [x for x in summaries if x["differing_rows_any"] > 0]
    all_with_differences_uniform = all(
        x["all_rows_different_any"] for x in all_with_differences
    )
    read_a = all(
        x["read_class"] in ("READ_A_BLOCK_LOCAL", "NO_DIFFERENCE") for x in summaries
    )
    read_b = any(x["read_class"] == "READ_B_CROSS_BLOCK" for x in summaries)
    read_c = all(x["read_class"] == "READ_C_UNIFORM" for x in summaries)
    result = {
        "status": "R128_CPU_ONLY_ROW_ANALYSIS",
        "analysis_device": "cpu",
        "gpu_used": False,
        "source": "R127 attempt2 rep0 arrays",
        "tip": TIP,
        "cases": summaries,
        "all_launched_cases_all_rows_different": all_rows,
        "all_cases_with_differences_uniform_across_rows": all_with_differences_uniform,
        "read_a_all_cases": read_a,
        "read_b_any_case": read_b,
        "read_c_all_cases": read_c,
        "d64_read_class": next(
            x["read_class"] for x in summaries if x["case"] == "d64"
        ),
        "d128_read_class": next(
            x["read_class"] for x in summaries if x["case"] == "d128"
        ),
    }
    (out / "r128-analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    print(
        "R128-ANALYSIS "
        + json.dumps({k: v for k, v in result.items() if k != "cases"}, sort_keys=True),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
