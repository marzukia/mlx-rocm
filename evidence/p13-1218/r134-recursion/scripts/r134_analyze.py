#!/usr/bin/env python3
import json
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, "<HOME>")
import r133_fit as f

LOG = Path("<HOME>/r134-run/flag1.log")
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
PATTERN = re.compile(
    r"R134-DUMP y=(\d+) k=(\d+) wave=(\d+) row=(\d+) d=(\d+) col=(\d+) max=(\S+) sum=(\S+) scale=(\S+) value=(\S+)"
)


def reference_states(q_row, k_head, v_head, global_row):
    rows = k_head.shape[0]
    head_dim = q_row.shape[0]
    scores = np.matmul(k_head, q_row) * np.float32(head_dim**-0.5)
    m = np.float32(-np.inf)
    l = np.float32(0)
    o = np.zeros(head_dim, dtype=np.float32)
    states = []
    for start in range(0, rows, 32):
        end = min(start + 32, rows)
        indices = np.arange(start, end)
        masked = np.where(indices <= global_row, scores[start:end], np.float32(-np.inf))
        block_max = np.max(masked)
        new_m = max(m, block_max)
        safe_new_m = new_m if np.isfinite(new_m) else np.float32(0)
        with np.errstate(over="ignore", invalid="ignore"):
            scale = np.exp(m - safe_new_m) if np.isfinite(m) else np.float32(0)
            weights = np.exp(masked - safe_new_m)
        weights = np.where(np.isfinite(masked), weights, np.float32(0))
        block_sum = np.sum(weights)
        block_o = np.matmul(weights, v_head[start:end])
        o = o * scale + block_o
        l = l * scale + block_sum
        m = new_m
        states.append((float(m), float(l), float(scale), o.copy()))
    return states


def main():
    start_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    start_epoch = int(time.time())
    failed = 0
    rc = 0
    try:
        records = {case["name"]: [] for case in f.CASES[:2]}
        current_case = 0
        for line in LOG.read_text().splitlines():
            if line.startswith("R134-ARM "):
                current_case += 1
                continue
            match = PATTERN.search(line)
            if match and current_case < len(records):
                values = match.groups()
                record = {
                    "y": int(values[0]),
                    "k": int(values[1]),
                    "wave": int(values[2]),
                    "row": int(values[3]),
                    "d": int(values[4]),
                    "col": int(values[5]),
                    "max": float(values[6]),
                    "sum": float(values[7]),
                    "scale": float(values[8]),
                    "value": float(values[9]),
                }
                records[f.CASES[current_case]["name"]].append(record)
        results = []
        for case in f.CASES[:2]:
            name = case["name"]
            floor = json.loads(Path(f"<HOME>/r133-reread/{name}.json").read_text())[
                "shipped_reference_floor_max_abs"
            ]
            q, k, v = f.make_inputs(case)
            states_by_row = {}
            first = None
            quantity_first = {key: None for key in ("max", "sum", "scale", "value")}
            quantity_max = {key: 0.0 for key in quantity_first}
            beyond_counts = {key: 0 for key in quantity_first}
            for record in records[name]:
                global_row = record["y"] * 32 + record["row"]
                if global_row >= case["rows"]:
                    continue
                if global_row not in states_by_row:
                    states_by_row[global_row] = reference_states(
                        q[0, 0, global_row], k[0, 0], v[0, 0], global_row
                    )
                states = states_by_row[global_row]
                if record["k"] >= len(states):
                    raise RuntimeError(
                        f"missing reference iteration for {name} row={global_row} k={record['k']}"
                    )
                ref_max, ref_sum, ref_scale, ref_o = states[record["k"]]
                residuals = {
                    "max": float(abs(record["max"] - ref_max)),
                    "sum": float(abs(record["sum"] - ref_sum)),
                    "scale": float(abs(record["scale"] - ref_scale)),
                    "value": float(abs(record["value"] - ref_o[record["col"]])),
                }
                for quantity, residual in residuals.items():
                    quantity_max[quantity] = max(quantity_max[quantity], residual)
                    if residual > floor:
                        beyond_counts[quantity] += 1
                        if (
                            quantity_first[quantity] is None
                            or record["k"] < quantity_first[quantity]["k"]
                        ):
                            quantity_first[quantity] = {
                                **record,
                                "quantity": quantity,
                                "residual": residual,
                                "floor": floor,
                            }
                if first is None and any(
                    residual > floor for residual in residuals.values()
                ):
                    quantity = max(residuals, key=residuals.get)
                    first = {
                        **record,
                        "quantity": quantity,
                        "residual": residuals[quantity],
                        "floor": floor,
                        "residuals": residuals,
                    }
            result = {
                "case": name,
                "floor": floor,
                "dump_records": len(records[name]),
                "first_divergence": first,
                "quantity_first": quantity_first,
                "quantity_max_residual": quantity_max,
                "beyond_floor_counts": beyond_counts,
            }
            (OUT / f"{name}.json").write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n"
            )
            results.append(result)
            print(
                "R134-ANALYSIS-CASE "
                + json.dumps(
                    {
                        "case": name,
                        "first_divergence": first,
                        "quantity_first": quantity_first,
                        "beyond_floor_counts": beyond_counts,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        (OUT / "summary.json").write_text(
            json.dumps(results, indent=2, sort_keys=True) + "\n"
        )
        rc = 0
    except Exception as error:
        failed = 1
        rc = 1
        print(
            f"R134-ANALYSIS-ABORT {type(error).__name__}: {error}",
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
    print(f"R134-ANALYSIS-SESSION-DONE failed={failed} rc={rc}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
