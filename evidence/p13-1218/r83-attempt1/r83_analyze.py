#!/usr/bin/env python3
"""R83 off-arm/default-control analysis. No percentage is emitted."""

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

EXPECTED_MD5 = "6552c32444b5a7a4edced958511af1e9"
EXPECTED_HEAD = "8f68671939cc51b19cc868ba5c9e446c1154cfc8"
EXPECTED_TOKENS = [976, 88835, 540, 52186, 382, 261, 9800, 3675]
EXPECTED_ONE_STREAM = "3cb65cad26f0a517"
EXPECTED_FULL_STREAM = "adc48af7fc0a03dc"
EXPECTED_LOGITS = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
FLOPS_TFLOP = 6.128312254464
SHAPE_MIN_MS = 152.4
SHAPE_MAX_MS = 157.8
MATRIX_LIMIT_MS = 79.5884708371948
ARMS = ("default", "off")


def class_for(name):
    n = name.lower()
    if any(x in n for x in ("sdpa", "attention", "flash")):
        return "attention"
    if any(
        x in n
        for x in (
            "copy_gg_byval",
            "sliceupdate",
            "slice_update",
            "copy_v",
            "copy_s",
            "gather_rows",
        )
    ):
        return "cache_write"
    if any(
        x in n
        for x in (
            "qmv",
            "qmm",
            "quantized",
            "matmul",
            "gemm",
            "cijk",
            "dequant",
            "gemv",
        )
    ):
        return "matrix_quant"
    return "other"


def load_run(root, arm):
    payload = json.loads((root / "results" / f"{arm}.json").read_text())
    rc_path = root / "results" / f"{arm}.rc"
    rc = int(rc_path.read_text().strip()) if rc_path.exists() else None
    log_path = root / f"{arm}-measured.log"
    log = log_path.read_text(errors="replace") if log_path.exists() else ""
    return {"arm": arm, "payload": payload, "rc": rc, "log": log}


def identity(payload):
    gate = payload.get("output_gate", {})
    return {
        "tokens": gate.get("generated_token_ids"),
        "full_stream": gate.get("stream_sha"),
        "logits": gate.get("logits_sha256"),
    }


def common_errors(item):
    payload = item["payload"]
    errors = []
    if item["rc"] != 0:
        errors.append(f"rc={item['rc']}")
    for key in ("complete", "valid", "stream_stable", "counter_layout_valid"):
        if payload.get(key) is not True:
            errors.append(f"{key}={payload.get(key)}")
    if payload.get("wheel_so_md5") != EXPECTED_MD5:
        errors.append("wheel_mismatch")
    if payload.get("repo_head") != EXPECTED_HEAD:
        errors.append("repo_head_mismatch")
    gate = payload.get("output_gate", {})
    if gate.get("count") != 8:
        errors.append(f"output_count={gate.get('count')}")
    got = identity(payload)
    if got["tokens"] != EXPECTED_TOKENS:
        errors.append("token_stream_mismatch")
    if got["full_stream"] != EXPECTED_FULL_STREAM:
        errors.append("full_stream_mismatch")
    if got["logits"] != EXPECTED_LOGITS:
        errors.append("logits_mismatch")
    reps = payload.get("reps", [])
    if len(reps) != 10:
        errors.append(f"rep_count={len(reps)}")
    expected_flag = "0" if item["arm"] == "off" else "<absent>"
    for rep in reps:
        if rep.get("error"):
            errors.append(f"rep{rep.get('rep')}_error")
        elif rep.get("stream_sha") != EXPECTED_ONE_STREAM:
            errors.append(f"rep{rep.get('rep')}_stream_mismatch")
        if rep.get("wmma_flag_value") != expected_flag:
            errors.append(f"rep{rep.get('rep')}_flag_value")
        if rep.get("qmm_path_trace") != "1":
            errors.append(f"rep{rep.get('rep')}_route_trace_absent")
    return errors


def steady_records(item):
    return [
        r
        for r in item["payload"].get("reps", [])
        if not r.get("cold") and not r.get("error")
    ]


def route_info(item):
    call_time = None
    qmm_lines = []
    for line in item["log"].splitlines():
        if line.startswith("R83-CALL-TIME "):
            try:
                call_time = json.loads(line.split("R83-CALL-TIME ", 1)[1])
            except Exception:  # noqa: BLE001
                call_time = {"error": "unparseable"}
        if "[qmm-path]" in line:
            qmm_lines.append(line)
    route_counts = {"WMMA": 0, "DEQUANT": 0, "PREFILL-SELECT": 0}
    for line in qmm_lines:
        for key in route_counts:
            if key in line:
                route_counts[key] += 1
    return {
        "call_time": call_time,
        "qmm_path_lines": qmm_lines,
        "route_counts": route_counts,
    }


def matrix_stats(root, item):
    arm = item["arm"]
    records = steady_records(item)
    trace_dir = root / f"trace-{arm}"
    paths = sorted(trace_dir.rglob("*_kernel_trace.csv")) if trace_dir.exists() else []
    if len(paths) != 1:
        return {
            "errors": [f"trace_csv_count={len(paths)}"],
            "matrix_median_ms": None,
            "matrix_rate_tflops_per_s": None,
            "steady_n": 0,
        }
    per_rep = {r["rep"]: defaultdict(lambda: [0, 0]) for r in records}
    csv_rows = 0
    selected_rows = 0
    with paths[0].open(errors="replace", newline="") as handle:
        for row in csv.DictReader(handle):
            csv_rows += 1
            if row.get("Kind") != "KERNEL_DISPATCH":
                continue
            start = int(row["Start_Timestamp"])
            for rec in records:
                if rec.get("start_ns", 0) <= start <= rec.get("end_ns", 0):
                    cls = class_for(row.get("Kernel_Name") or "")
                    per_rep[rec["rep"]][cls][0] += max(
                        0, int(row["End_Timestamp"]) - start
                    )
                    per_rep[rec["rep"]][cls][1] += 1
                    selected_rows += 1
                    break
    matrix_values = []
    rates = []
    per_rep_rows = []
    for rec in records:
        values = per_rep[rec["rep"]]
        matrix_ms = values["matrix_quant"][0] / 1e6
        gpu_ms = sum(value[0] for value in values.values()) / 1e6
        wall_ms = rec.get("wall_ms")
        rate = FLOPS_TFLOP / (matrix_ms / 1000) if matrix_ms > 0 else None
        if rate is not None:
            matrix_values.append(matrix_ms)
            rates.append(rate)
        per_rep_rows.append(
            {
                "rep": rec["rep"],
                "wall_ms": wall_ms,
                "matrix_ms": matrix_ms,
                "matrix_rate_tflops_per_s": rate,
                "coverage_ratio": gpu_ms / wall_ms if wall_ms else None,
            }
        )
    errors = [] if matrix_values else ["no_matrix_rows"]
    return {
        "errors": errors,
        "csv": str(paths[0]),
        "csv_rows": csv_rows,
        "selected_rows": selected_rows,
        "matrix_median_ms": statistics.median(matrix_values) if matrix_values else None,
        "matrix_spread_ms": (
            max(matrix_values) - min(matrix_values) if matrix_values else None
        ),
        "matrix_rate_tflops_per_s": statistics.median(rates) if rates else None,
        "steady_n": len(matrix_values),
        "per_rep": per_rep_rows,
    }


def session_metrics(root):
    path = root / "session.env"
    if path.exists():
        result = {}
        for line in path.read_text().splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                result[key] = value
        return result
    return {}


def full(root):
    items = {arm: load_run(root, arm) for arm in ARMS}
    errors = []
    stats = {}
    for arm, item in items.items():
        arm_errors = common_errors(item)
        errors.extend(f"{arm}:{error}" for error in arm_errors)
        records = steady_records(item)
        walls = [
            r.get("wall_ms")
            for r in records
            if isinstance(r.get("wall_ms"), (int, float))
        ]
        stats[arm] = {
            "full_wall_median_ms": statistics.median(walls) if walls else None,
            "full_wall_spread_ms": max(walls) - min(walls) if walls else None,
            "steady_n": len(walls),
            "identity": identity(item["payload"]),
            "route": route_info(item),
        }
        stats[arm].update(matrix_stats(root, item))
        errors.extend(f"{arm}:matrix:{error}" for error in stats[arm]["errors"])
    default_median = stats["default"]["full_wall_median_ms"]
    shape_pass = (
        default_median is not None and SHAPE_MIN_MS <= default_median <= SHAPE_MAX_MS
    )
    digest_moved = any(
        stats[arm]["identity"]
        != {
            "tokens": EXPECTED_TOKENS,
            "full_stream": EXPECTED_FULL_STREAM,
            "logits": EXPECTED_LOGITS,
        }
        for arm in ARMS
    )
    default_matrix = stats["default"]["matrix_median_ms"]
    off_matrix = stats["off"]["matrix_median_ms"]
    off_rate = stats["off"]["matrix_rate_tflops_per_s"]
    if errors:
        status = "R83_PARTIAL"
    elif not shape_pass:
        status = "SHAPE_NON_GRADED"
    elif digest_moved:
        status = "R83_DIGEST_MOVED"
    elif (
        off_matrix is not None
        and off_rate is not None
        and off_matrix <= MATRIX_LIMIT_MS
        and 77 <= off_rate <= 87
    ):
        status = "R83_SELECTION_CONFIRMED"
    elif (
        off_matrix is not None
        and default_matrix is not None
        and off_matrix > default_matrix
    ):
        status = "R83_UNJUDGED"
    else:
        status = "R83_UNRESOLVED"
    result = {
        "status": status,
        "wall_scored": status in ("R83_SELECTION_CONFIRMED", "R83_UNJUDGED"),
        "rate_sentence": "NONE",
        "shape_gate": {
            "status": "SHAPE_PASS" if shape_pass else "SHAPE_NON_GRADED",
            "band_ms": [SHAPE_MIN_MS, SHAPE_MAX_MS],
            "control_median_ms": default_median,
        },
        "digest_moved": digest_moved,
        "matrix_limit_ms": MATRIX_LIMIT_MS,
        "flops_per_rep_tflops": FLOPS_TFLOP,
        "arms": stats,
        "errors": errors,
        "session": session_metrics(root),
        "three_way_read": {
            "a": "off matrix wall <=79.5884708371948 ms AND rate in 77-87 AND digests identical -> selection confirmed as a live route",
            "b": "off-arm slower with digests identical -> UNJUDGED for mechanism; packed rows decoded inside the tile becomes the build candidate",
            "c": "digests move -> different job, NO rate sentence, knob route is dead as a discriminator",
        },
    }
    (root / "r83-results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R83 off-arm/default-control terminal",
        "",
        f"STATUS: {status}.",
        f"SESSION: {result['session']}",
        f"SHAPE: {result['shape_gate']}",
        f"DIGEST_MOVED={digest_moved}",
    ]
    for arm in ARMS:
        row = stats[arm]
        lines.append(
            f"ARM {arm} full_wall_median_ms={row['full_wall_median_ms']} full_wall_spread_ms={row['full_wall_spread_ms']} matrix_median_ms={row['matrix_median_ms']} matrix_rate_tflops_per_s={row['matrix_rate_tflops_per_s']} steady_n={row['steady_n']} identity={row['identity']} route={row['route']['route_counts']} call_time={row['route']['call_time']}"
        )
    lines += [
        "",
        "READ_A=off matrix wall <=79.5884708371948 ms AND rate in 77-87 AND digests identical -> selection confirmed as a live route",
        "READ_B=off-arm slower with digests identical -> UNJUDGED for mechanism; packed rows decoded inside the tile becomes the build candidate",
        "READ_C=digests move -> different job, NO rate sentence, knob route is dead as a discriminator",
        f"WALL_SCORED={result['wall_scored']}",
        "PERCENTAGE=NONE",
        "No build, PR, merge, answer-key, precision, anchor, or vLLM claim.",
        "Contrary source: the 2026-12-19 route-flip knob experience cost 5x and moved scores; the digest leg is mandatory.",
    ]
    (root / "terminal.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {"status": status, "wall_scored": result["wall_scored"], "errors": errors},
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def main():
    if len(sys.argv) != 3 or sys.argv[1] != "full":
        raise SystemExit("usage: r83_analyze.py full ROOT")
    try:
        return full(Path(sys.argv[2]).resolve())
    except Exception as exc:  # noqa: BLE001
        print(
            json.dumps(
                {
                    "status": "ANALYZER_ERROR",
                    "errors": [f"{type(exc).__name__}: {exc}"],
                },
                indent=2,
            )
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
