#!/usr/bin/env python3
import hashlib
import json
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

CASES = [
    {
        "name": "heads_single",
        "case_index": 9,
        "rows": 128,
        "query_heads": 1,
        "kv_heads": 1,
        "head_dim": 128,
    },
    {
        "name": "rows64",
        "case_index": 5,
        "rows": 64,
        "query_heads": 24,
        "kv_heads": 8,
        "head_dim": 128,
    },
]
PATTERNS = {
    "v": re.compile(
        r"R136-V y=(\d+) h=(\d+) kv_h=(\d+) k=(\d+) k_start=(\d+) dc=(\d+) d0=(\d+) row=(\d+) col=(\d+) value=(\S+)"
    ),
    "acc": re.compile(
        r"R136-ACC y=(\d+) h=(\d+) k=(\d+) k_start=(\d+) wave=(\d+) lane=(\d+) d=(\d+) e=(\d+) value=(\S+)"
    ),
    "tile": re.compile(
        r"R136-TILE y=(\d+) h=(\d+) k=(\d+) k_start=(\d+) wave=(\d+) row=(\d+) d=(\d+) col=(\d+) value=(\S+)"
    ),
}


def bf16_roundtrip(a):
    u = a.view(np.uint32)
    rounded = (
        u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    ) & np.uint32(0xFFFF0000)
    return ((rounded >> np.uint32(16)).astype(np.uint32) << np.uint32(16)).view(
        np.float32
    )


def make_inputs(case):
    rng = np.random.default_rng(9100 + case["case_index"])
    q = rng.normal(
        0.0, 0.1, size=(1, case["query_heads"], case["rows"], case["head_dim"])
    ).astype(np.float32)
    k = rng.normal(
        0.0, 0.1, size=(1, case["kv_heads"], case["rows"], case["head_dim"])
    ).astype(np.float32)
    v = rng.normal(
        0.0, 1.0, size=(1, case["kv_heads"], case["rows"], case["head_dim"])
    ).astype(np.float32)
    return bf16_roundtrip(q), bf16_roundtrip(k), bf16_roundtrip(v)


def reference_states(q_row, k_head, v_head, global_row):
    rows = k_head.shape[0]
    head_dim = q_row.shape[0]
    scores = np.matmul(k_head, q_row) * np.float32(head_dim**-0.5)
    m = np.float32(-np.inf)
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
        block_o = np.matmul(weights, v_head[start:end])
        o = o * scale + block_o
        m = new_m
        states.append(o.copy())
    return states


def parse_log(log_path):
    records = {case["name"]: {"v": [], "acc": [], "tile": []} for case in CASES}
    malformed = {case["name"]: {"v": 0, "acc": 0, "tile": 0} for case in CASES}
    current = CASES[0]["name"]
    arm_count = 0
    for line in log_path.read_text().splitlines():
        if line.startswith("R136-ARM "):
            payload = json.loads(line.split(" ", 1)[1])
            arm_count += 1
            if payload["name"] != CASES[arm_count - 1]["name"]:
                raise RuntimeError(f"unexpected arm marker: {payload['name']}")
            current = CASES[arm_count]["name"] if arm_count < len(CASES) else None
            continue
        if current not in records:
            continue
        for kind, pattern in PATTERNS.items():
            marker = "R136-" + kind.upper()
            if marker not in line:
                continue
            match = pattern.search(line)
            if not match:
                malformed[current][kind] += 1
                continue
            values = match.groups()
            if kind == "v":
                keys = ("y", "h", "kv_h", "k", "k_start", "dc", "d0", "row", "col")
            elif kind == "acc":
                keys = ("y", "h", "k", "k_start", "wave", "lane", "d", "e")
            else:
                keys = ("y", "h", "k", "k_start", "wave", "row", "d", "col")
            record = {key: int(value) for key, value in zip(keys, values[:-1])}
            record["value"] = float(values[-1])
            records[current][kind].append(record)
    return records, malformed


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: r136_analyze.py RUN_DIR")
    run_dir = Path(sys.argv[1])
    out_dir = run_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    start_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    start_epoch = int(time.time())
    failed = 0
    rc = 0
    try:
        records, malformed = parse_log(run_dir / "flag1.log")
        summaries = []
        for case in CASES:
            name = case["name"]
            q, k, v = make_inputs(case)
            input_sha = hashlib.sha256(
                q.tobytes() + k.tobytes() + v.tobytes()
            ).hexdigest()
            metadata = json.loads((run_dir / "flag1" / f"{name}.json").read_text())
            if input_sha != metadata["input_sha256"]:
                raise RuntimeError(f"input digest mismatch for {name}")
            case_records = records[name]
            v_mismatches = []
            v_max_abs = 0.0
            for record in case_records["v"]:
                key_row = record["k_start"] + record["row"]
                column = record["d0"] + record["col"]
                expected = (
                    np.float32(0)
                    if key_row >= case["rows"]
                    else v[0, record["kv_h"], key_row, column]
                )
                actual = np.float32(record["value"])
                residual = abs(float(actual) - float(expected))
                v_max_abs = max(v_max_abs, residual)
                if not np.array_equal(actual, expected):
                    v_mismatches.append(
                        {**record, "expected": float(expected), "residual": residual}
                    )
            floor_path = Path("<HOME>/r133-reread") / f"{name}.json"
            floor = (
                json.loads(floor_path.read_text())["shipped_reference_floor_max_abs"]
                if floor_path.is_file()
                else 1e-6
            )
            states_by_row = {}
            tile_mismatches = []
            tile_max_abs = 0.0
            tile_beyond_floor = 0
            missing_reference = 0
            for record in case_records["tile"]:
                global_row = record["y"] * 32 + record["row"]
                if global_row >= case["rows"]:
                    continue
                state_key = (record["h"], global_row)
                if state_key not in states_by_row:
                    group = case["query_heads"] // case["kv_heads"]
                    kv_h = record["h"] // group
                    states_by_row[state_key] = reference_states(
                        q[0, record["h"], global_row],
                        k[0, kv_h],
                        v[0, kv_h],
                        global_row,
                    )
                states = states_by_row[state_key]
                if record["k"] >= len(states):
                    missing_reference += 1
                    continue
                expected = np.float32(states[record["k"]][record["col"]])
                actual = np.float32(record["value"])
                residual = abs(float(actual) - float(expected))
                tile_max_abs = max(tile_max_abs, residual)
                if residual > floor:
                    tile_beyond_floor += 1
                if not np.array_equal(actual, expected):
                    tile_mismatches.append(
                        {
                            **record,
                            "global_row": global_row,
                            "expected": float(expected),
                            "residual": residual,
                            "floor": floor,
                        }
                    )
            tile_values = {}
            for record in case_records["tile"]:
                if record["d"] == 0:
                    tile_values.setdefault(
                        (record["y"], record["h"], record["k"], record["wave"]), []
                    ).append(np.float32(record["value"]))
            acc_unmatched = 0
            for record in case_records["acc"]:
                candidates = tile_values.get(
                    (record["y"], record["h"], record["k"], record["wave"]), []
                )
                if not any(
                    np.array_equal(np.float32(record["value"]), value)
                    for value in candidates
                ):
                    acc_unmatched += 1
            result = {
                "case": name,
                "input_sha256": input_sha,
                "input_digest_match": True,
                "dump_line_counts": {
                    kind: len(case_records[kind]) for kind in case_records
                },
                "malformed_dump_lines": malformed[name],
                "iteration_index_present": all(
                    "k" in record and "k_start" in record
                    for kind in case_records
                    for record in case_records[kind]
                ),
                "staged_v": {
                    "record_count": len(case_records["v"]),
                    "mismatch_count": len(v_mismatches),
                    "max_abs": v_max_abs,
                    "first_mismatch": v_mismatches[0] if v_mismatches else None,
                },
                "accumulator_tile": {
                    "record_count": len(case_records["tile"]),
                    "reference_floor": floor,
                    "beyond_floor_count": tile_beyond_floor,
                    "not_bitwise_equal_count": len(tile_mismatches),
                    "max_abs": tile_max_abs,
                    "missing_reference_count": missing_reference,
                    "first_beyond_floor": next(
                        (item for item in tile_mismatches if item["residual"] > floor),
                        None,
                    ),
                },
                "fragment_to_tile": {
                    "acc_record_count": len(case_records["acc"]),
                    "unmatched_count": acc_unmatched,
                    "note": "raw fragment elements and materialized tile values are retained in run/flag1.log",
                },
                "candidate_read": (
                    "V_LOAD_OFFSET"
                    if v_mismatches
                    else (
                        "FRAGMENT_OUTPUT_MAPPING"
                        if tile_beyond_floor
                        else "NO_OPERAND_SITE_SURVIVES"
                    )
                ),
            }
            (out_dir / f"{name}.json").write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n"
            )
            with (out_dir / f"{name}-records.jsonl").open("w") as handle:
                for kind in ("v", "acc", "tile"):
                    for record in case_records[kind]:
                        handle.write(
                            json.dumps({"kind": kind, **record}, sort_keys=True) + "\n"
                        )
            summaries.append(result)
            print(
                "R136-ANALYSIS-CASE "
                + json.dumps(
                    {
                        key: result[key]
                        for key in (
                            "case",
                            "staged_v",
                            "accumulator_tile",
                            "fragment_to_tile",
                            "candidate_read",
                        )
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        (out_dir / "summary.json").write_text(
            json.dumps(summaries, indent=2, sort_keys=True) + "\n"
        )
        rc = 0
    except Exception as error:
        failed = 1
        rc = 1
        print(
            f"R136-ANALYSIS-ABORT {type(error).__name__}: {error}",
            file=sys.stderr,
            flush=True,
        )
        raise
    finally:
        done_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        done_epoch = int(time.time())
        (out_dir / "session.env").write_text(
            f"start_iso={start_iso}\nstart_epoch={start_epoch}\ndone_iso={done_iso}\ndone_epoch={done_epoch}\nelapsed_s={done_epoch - start_epoch}\nfailed={failed}\nrc={rc}\ngpu_used=false\n"
        )
    print(f"R136-ANALYSIS-SESSION-DONE failed={failed} rc={rc}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
