#!/usr/bin/env python3
"""Compare all R127 repetitions without rerunning either arm."""

import json
import sys
from pathlib import Path

import numpy as np


def load_arm(directory, case, repeat):
    meta_path = directory / f"{case}.rep{repeat}.json"
    meta = json.loads(meta_path.read_text())
    array = np.load(meta["output"])
    return meta, array


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: r127_compare.py FLAG0_DIR FLAG1_DIR OUTPUT_JSON")
    flag0_dir, flag1_dir, output_path = (
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        Path(sys.argv[3]),
    )
    first_meta = json.loads((flag0_dir / "d32.rep0.json").read_text())
    case_names = sorted(
        {p.name.split(".rep")[0] for p in flag0_dir.glob("*.rep0.json")}
    )
    if not case_names:
        raise RuntimeError("no R127 cases found")
    results = []
    for case in case_names:
        arms = {}
        for flag, directory in ((0, flag0_dir), (1, flag1_dir)):
            arms[flag] = [load_arm(directory, case, repeat) for repeat in range(3)]
        metas0 = [x[0] for x in arms[0]]
        metas1 = [x[0] for x in arms[1]]
        arrays0 = [x[1] for x in arms[0]]
        arrays1 = [x[1] for x in arms[1]]
        input_digests = [m["input_sha256"] for m in metas0 + metas1]
        if len(set(input_digests)) != 1:
            raise RuntimeError(f"input digest mismatch for {case}")
        if any(m["wheel_md5"] != first_meta["wheel_md5"] for m in metas0 + metas1):
            raise RuntimeError(f"wheel mismatch for {case}")
        pairwise = []
        labelled = [("off", i, arrays0[i]) for i in range(3)] + [
            ("on", i, arrays1[i]) for i in range(3)
        ]
        for i in range(len(labelled)):
            for j in range(i + 1, len(labelled)):
                left, right = labelled[i], labelled[j]
                delta = np.abs(left[2].astype(np.float64) - right[2].astype(np.float64))
                pairwise.append(
                    {
                        "left": f"{left[0]}{left[1]}",
                        "right": f"{right[0]}{right[1]}",
                        "bitwise_equal": bool(np.array_equal(left[2], right[2])),
                        "max_abs": float(delta.max()),
                    }
                )
        on_stable = all(np.array_equal(arrays1[0], x) for x in arrays1[1:])
        off_stable = all(np.array_equal(arrays0[0], x) for x in arrays0[1:])
        on_off_equal = all(np.array_equal(a, b) for a in arrays0 for b in arrays1)
        engages = bool(metas0[0]["engages_re_tiled_path"])
        null = (not engages) and on_stable and off_stable and on_off_equal
        if not on_stable:
            read = "NON_DETERMINISM_INSIDE_KERNEL"
        elif on_stable and off_stable and not on_off_equal:
            read = "DETERMINISTIC_LAYOUT"
        elif on_stable and off_stable and on_off_equal:
            read = "NULL" if null else "STABLE_IDENTICAL_LAUNCHED"
        else:
            read = "MIXED_OR_OTHER"
        results.append(
            {
                "case": case,
                "rows": metas0[0]["rows"],
                "head_dim": metas0[0]["head_dim"],
                "engages_re_tiled_path": engages,
                "route_basis": metas0[0]["route_basis"],
                "input_sha256": input_digests[0],
                "all_input_digests_match": True,
                "flag0_output_sha256": [m["output_sha256"] for m in metas0],
                "flag1_output_sha256": [m["output_sha256"] for m in metas1],
                "flag0_stable": off_stable,
                "flag1_stable": on_stable,
                "flag0_flag1_bitwise_equal": on_off_equal,
                "null": null,
                "read": read,
                "pairwise": pairwise,
            }
        )
    payload = {
        "status": "R127_REPEAT_COMPARISON",
        "wheel_md5": first_meta["wheel_md5"],
        "repeats_per_arm": 3,
        "cases": results,
    }
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    for row in results:
        print(
            "R127-CASE "
            + json.dumps(
                {
                    "case": row["case"],
                    "rows": row["rows"],
                    "head_dim": row["head_dim"],
                    "engages_re_tiled_path": row["engages_re_tiled_path"],
                    "flag0_digests": row["flag0_output_sha256"],
                    "flag1_digests": row["flag1_output_sha256"],
                    "flag0_stable": row["flag0_stable"],
                    "flag1_stable": row["flag1_stable"],
                    "flag0_flag1_bitwise_equal": row["flag0_flag1_bitwise_equal"],
                    "null": row["null"],
                    "read": row["read"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
    print(
        "R127-COMPARE "
        + json.dumps(
            {"cases": len(results), "output": str(output_path)}, sort_keys=True
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
