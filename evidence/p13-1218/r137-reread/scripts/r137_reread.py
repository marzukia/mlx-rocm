#!/usr/bin/env python3
# ruff: noqa: B023
import hashlib
import json
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r137_reread.py R136_EVIDENCE_DIR OUT_DIR")
    r136_dir = Path(sys.argv[1]).resolve()
    out_dir = Path(sys.argv[2]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(r136_dir / "scripts"))
    import r136_analyze as r136

    start_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    start_epoch = int(time.time())
    failed = 0
    rc = 0
    try:
        records, malformed = r136.parse_log(r136_dir / "run/flag1.log")
        results = []
        for case in r136.CASES:
            name = case["name"]
            q, k, v = r136.make_inputs(case)
            input_sha = hashlib.sha256(
                q.tobytes() + k.tobytes() + v.tobytes()
            ).hexdigest()
            metadata = json.loads((r136_dir / "run/flag1" / f"{name}.json").read_text())
            if input_sha != metadata["input_sha256"]:
                raise RuntimeError(f"input digest mismatch for {name}")
            floor = json.loads(
                (r136_dir / "run/analysis" / f"{name}.json").read_text()
            )["accumulator_tile"]["reference_floor"]
            states_by_row = {}

            def expected_value(record, row, col, q=q, k=k, v=v):
                key = (record["h"], row)
                if key not in states_by_row:
                    group = case["query_heads"] // case["kv_heads"]
                    kv_h = record["h"] // group
                    states_by_row[key] = r136.reference_states(
                        q[0, record["h"], row],
                        k[0, kv_h],
                        v[0, kv_h],
                        row,
                    )
                states = states_by_row[key]
                if record["k"] >= len(states):
                    return None
                return float(states[record["k"]][col])

            def row_group(row):
                return 0 if row < 32 else (1 if row < 64 else 2)

            def group_name(group):
                return ("0-31", "32-63", "64-127")[group]

            def measure(items, kind, floor=floor):
                buckets = defaultdict(list)
                missing_reference = 0
                for record in items:
                    if kind == "acc":
                        lane = record["lane"]
                        element = record["e"]
                        local_row = element if lane < 16 else 8 + element
                        local_col = lane if lane < 16 else lane - 16
                        row = record["y"] * 32 + record["wave"] * 16 + local_row
                        col = record["d"] * 16 + local_col
                    else:
                        row = record["y"] * 32 + record["row"]
                        col = record["col"]
                    if row >= case["rows"] or col >= case["head_dim"]:
                        continue
                    expected = expected_value(record, row, col)
                    if expected is None:
                        missing_reference += 1
                        continue
                    residual = abs(float(record["value"]) - expected)
                    buckets[(record["k"], row_group(row))].append(residual)
                iterations = []
                for (iteration, group), values in sorted(buckets.items()):
                    iterations.append(
                        {
                            "k": iteration,
                            "row_group": group_name(group),
                            "record_count": len(values),
                            "max_residual": max(values),
                            "beyond_floor_count": sum(
                                value > floor for value in values
                            ),
                            "beyond_10x_floor_count": sum(
                                value > 10 * floor for value in values
                            ),
                            "not_bitwise_equal_count": sum(
                                value != 0 for value in values
                            ),
                        }
                    )
                first_gross = {}
                for group in range(3):
                    candidates = [
                        item["k"]
                        for item in iterations
                        if item["row_group"] == group_name(group)
                        and item["beyond_10x_floor_count"] > 0
                    ]
                    first_gross[group_name(group)] = (
                        min(candidates) if candidates else None
                    )
                gross_iterations = [
                    item["k"]
                    for item in iterations
                    if item["beyond_10x_floor_count"] > 0
                ]
                return {
                    "record_count": len(items),
                    "missing_reference_count": missing_reference,
                    "iterations": iterations,
                    "first_gross_k_by_row_group": first_gross,
                    "first_gross_k_overall": (
                        min(gross_iterations) if gross_iterations else None
                    ),
                }

            acc_metrics = measure(records[name]["acc"], "acc")
            tile_metrics = measure(records[name]["tile"], "tile")
            tile_lookup = {
                (
                    item["y"],
                    item["h"],
                    item["k"],
                    item["wave"],
                    item["row"],
                    item["d"],
                    item["col"],
                ): item["value"]
                for item in records[name]["tile"]
            }
            self_missing = 0
            self_mismatches = 0
            for record in records[name]["acc"]:
                lane = record["lane"]
                element = record["e"]
                local_row = element if lane < 16 else 8 + element
                local_col = lane if lane < 16 else lane - 16
                key = (
                    record["y"],
                    record["h"],
                    record["k"],
                    record["wave"],
                    record["wave"] * 16 + local_row,
                    record["d"],
                    record["d"] * 16 + local_col,
                )
                if key not in tile_lookup:
                    self_missing += 1
                elif tile_lookup[key] != record["value"]:
                    self_mismatches += 1
            first_gross = tile_metrics["first_gross_k_overall"]
            if first_gross is None:
                candidate_read = "NO_GROSS_RESIDUAL"
            elif first_gross == 0:
                candidate_read = "P_OPERAND_OR_MMA"
            else:
                candidate_read = "RESCALE_AND_ACCUMULATE"

            def signals(metrics):
                gross = [
                    item
                    for item in metrics["iterations"]
                    if item["beyond_10x_floor_count"] > 0
                ]
                first = metrics["first_gross_k_overall"]
                return {
                    "gross_at_k0": any(item["k"] == 0 for item in gross),
                    "first_gross_at_k_ge_1": first is not None and first >= 1,
                    "gross_only_rows_ge_32": bool(gross)
                    and all(item["row_group"] != "0-31" for item in gross),
                }

            acc_signals = signals(acc_metrics)
            tile_signals = signals(tile_metrics)
            candidate_reads = [candidate_read]
            if tile_signals["gross_only_rows_ge_32"]:
                candidate_reads.append("INDEX_DEPENDENCE_REOPENED")
            result = {
                "case": name,
                "input_sha256": input_sha,
                "input_digest_match": True,
                "floor": floor,
                "scope": {
                    "acc": "raw R136-ACC lines; d=0 only; explicit lane/element-to-row/column mapping",
                    "tile": "R136-TILE lines; all d; compared with independent reference, not used as proof of mapping correctness",
                    "reference_builder": "r136_analyze.reference_states",
                    "row_groups": ["0-31", "32-63", "64-127"],
                },
                "dump_line_counts": {
                    kind: len(records[name][kind]) for kind in records[name]
                },
                "malformed_dump_lines": malformed[name],
                "fragment_to_tile_self_consistency": {
                    "acc_record_count": len(records[name]["acc"]),
                    "missing_tile_count": self_missing,
                    "mismatch_count": self_mismatches,
                    "note": "self-consistency only; not independent evidence of mapping correctness",
                },
                "acc_d0": acc_metrics,
                "tile_all_d": tile_metrics,
                "candidate_read": candidate_read,
                "candidate_reads": candidate_reads,
                "read_signals": {"acc_d0": acc_signals, "tile_all_d": tile_signals},
            }
            (out_dir / f"{name}.json").write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n"
            )
            results.append(result)
            print(
                "R137-CASE "
                + json.dumps(
                    {
                        "case": name,
                        "floor": floor,
                        "acc_d0": acc_metrics,
                        "tile_all_d": tile_metrics,
                        "candidate_read": candidate_read,
                        "candidate_reads": candidate_reads,
                        "read_signals": {
                            "acc_d0": acc_signals,
                            "tile_all_d": tile_signals,
                        },
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        (out_dir / "summary.json").write_text(
            json.dumps(results, indent=2, sort_keys=True) + "\n"
        )
        rc = 0
    except Exception as error:
        failed = 1
        rc = 1
        print(
            f"R137-ABORT {type(error).__name__}: {error}", file=sys.stderr, flush=True
        )
        raise
    finally:
        done_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        done_epoch = int(time.time())
        (out_dir / "session.env").write_text(
            f"start_iso={start_iso}\nstart_epoch={start_epoch}\ndone_iso={done_iso}\ndone_epoch={done_epoch}\n"
            f"elapsed_s={done_epoch - start_epoch}\nfailed={failed}\nrc={rc}\ngpu_used=false\nbuild=false\n"
            f"r136_tip=9ab73073d6e94d601deb7f008d2b64affb0e2ca1\n"
        )
    print(f"R137-SESSION-DONE failed={failed} rc={rc}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
