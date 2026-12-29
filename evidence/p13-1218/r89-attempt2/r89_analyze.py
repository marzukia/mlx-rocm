#!/usr/bin/env python3
"""R89 three-way no-build WMMA A/B analysis. No percentage is emitted."""

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

EXPECTED_MD5 = "6552c32444b5a7a4edced958511af1e9"
EXPECTED_HEAD = "8f68671939cc51b19cc868ba5c9e446c1154cfc8"
PROFILER_MD5 = "132cb6a860aa84f0457251da97f6aa73"
PROFILER_SUFFIX = "radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3"
EXPECTED_TOKENS = [976, 88835, 540, 52186, 382, 261, 9800, 3675]
EXPECTED_ONE_STREAM = "3cb65cad26f0a517"
EXPECTED_FULL_STREAM = "adc48af7fc0a03dc"
EXPECTED_LOGITS = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
SHAPE_MIN_MS = 152.4
SHAPE_MAX_MS = 157.8
RUNS = (
    "default-unprofiled",
    "alternative-unprofiled",
    "default-profiled",
    "alternative-profiled",
)


def scrub_path(path):
    return str(path).replace(str(Path.home()), "$HOME")


def load_run(root, name):
    result = root / "results" / f"{name}.json"
    rc_path = root / "results" / f"{name}.rc"
    log_path = root / "logs" / f"{name}.log"
    payload = json.loads(result.read_text()) if result.exists() else None
    rc = int(rc_path.read_text().strip()) if rc_path.exists() else None
    log = log_path.read_text(errors="replace") if log_path.exists() else ""
    return {"name": name, "payload": payload, "rc": rc, "log": log}


def identity(payload):
    gate = (payload or {}).get("output_gate", {})
    return {
        "tokens": gate.get("generated_token_ids"),
        "full_stream": gate.get("stream_sha"),
        "logits": gate.get("logits_sha256"),
    }


def call_time(item):
    for line in item["log"].splitlines():
        if line.startswith("R89-CALL-TIME "):
            try:
                return json.loads(line.split("R89-CALL-TIME ", 1)[1])
            except Exception:  # noqa: BLE001
                return {"error": "unparseable"}
    return None


def common_errors(item, grade_identity):
    payload = item["payload"]
    errors = []
    if payload is None:
        return ["missing_result"]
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
    if grade_identity and got["logits"] != EXPECTED_LOGITS:
        errors.append("logits_mismatch")
    reps = payload.get("reps", [])
    if len(reps) != 10:
        errors.append(f"rep_count={len(reps)}")
    alternative = item["name"].startswith("alternative")
    expected_presence = alternative
    expected_value = "1" if alternative else "<absent>"
    for rep in reps:
        if rep.get("error"):
            errors.append(f"rep{rep.get('rep')}_error")
        elif rep.get("stream_sha") != EXPECTED_ONE_STREAM:
            errors.append(f"rep{rep.get('rep')}_stream_mismatch")
        if rep.get("sdpa_flag_presence") is not expected_presence:
            errors.append(f"rep{rep.get('rep')}_flag_presence")
        if rep.get("sdpa_flag_value") != expected_value:
            errors.append(f"rep{rep.get('rep')}_flag_value")
        if not isinstance(rep.get("installed_package_grep_count"), int):
            errors.append(f"rep{rep.get('rep')}_grep_count_absent")
    call = call_time(item)
    if call is None:
        errors.append("call_time_absent")
    else:
        if call.get("so_md5") != EXPECTED_MD5:
            errors.append("call_time_wheel_mismatch")
        if not call.get("wheel_version"):
            errors.append("call_time_wheel_version_absent")
        if call.get("sdpa_flag_presence") is not expected_presence:
            errors.append("call_time_flag_presence")
        if call.get("sdpa_flag_value") != expected_value:
            errors.append("call_time_flag_value")
        if not isinstance(call.get("installed_package_grep_count"), int):
            errors.append("call_time_grep_count_absent")
    return errors


def steady_records(item):
    return [
        row
        for row in (item["payload"] or {}).get("reps", [])
        if not row.get("cold") and not row.get("error")
    ]


def wall_stats(item):
    walls = [
        row["wall_ms"]
        for row in steady_records(item)
        if isinstance(row.get("wall_ms"), (int, float))
    ]
    return {
        "median_ms": statistics.median(walls) if walls else None,
        "spread_ms": max(walls) - min(walls) if walls else None,
        "steady_n": len(walls),
    }


def trace_paths(root, arm):
    directory = root / f"trace-{arm}"
    return sorted(directory.rglob("*_kernel_trace.csv")) if directory.exists() else []


def trace_rows(path):
    rows = []
    with path.open(errors="replace", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("Kind") == "KERNEL_DISPATCH":
                rows.append(row)
    return rows


def profiler_gate(root, item):
    arm = "alternative" if item["name"].startswith("alternative") else "default"
    paths = trace_paths(root, arm)
    if len(paths) != 1:
        return {
            "status": "FAIL",
            "checks": {"trace_csv_count": False, "trace_csv_count_value": len(paths)},
            "errors": [f"trace_csv_count={len(paths)}"],
        }
    rows = trace_rows(paths[0])
    session = (root / "session.log").read_text(errors="replace")
    ratios = []
    for record in steady_records(item):
        wall = record.get("wall_ms")
        if not isinstance(wall, (int, float)) or not wall:
            continue
        start = record.get("start_ns", 0)
        end = record.get("end_ns", 0)
        gpu_ms = sum(
            max(0, int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6
            for row in rows
            if start <= int(row["Start_Timestamp"]) <= end
        )
        ratios.append(gpu_ms / wall)
    coverage = statistics.median(ratios) if ratios else None
    checks = {
        "support_banner": "rocprofv3" in session.lower(),
        "resolved_profiler_path": PROFILER_SUFFIX in session,
        "profiler_md5": PROFILER_MD5 in session,
        "nonzero_kernel_rows": len(rows) > 0,
        "coverage_ok": coverage is not None and 0.85 <= coverage <= 1.0,
    }
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "coverage_ratio_median": coverage,
        "raw_kernel_rows": len(rows),
        "trace_csv": scrub_path(paths[0]),
        "errors": [] if all(checks.values()) else ["profiler_gate"],
    }


def attention_stats(root, item):
    arm = "alternative" if item["name"].startswith("alternative") else "default"
    paths = trace_paths(root, arm)
    if len(paths) != 1:
        return {"error": f"trace_csv_count={len(paths)}"}
    grouped = defaultdict(
        lambda: {"launches": 0, "gpu_ms_total": 0.0, "vgpr": set(), "lds": set()}
    )
    for row in trace_rows(paths[0]):
        name = row.get("Kernel_Name") or "(unnamed)"
        lower = name.lower()
        if not any(
            token in lower for token in ("sdpa", "attention", "flash", "logsumexp")
        ):
            continue
        entry = grouped[name]
        entry["launches"] += 1
        entry["gpu_ms_total"] += (
            int(row["End_Timestamp"]) - int(row["Start_Timestamp"])
        ) / 1e6
        entry["vgpr"].add(row.get("VGPR_Count", ""))
        entry["lds"].add(row.get("LDS_Block_Size", ""))
    kernels = []
    for name, entry in sorted(grouped.items()):
        kernels.append(
            {
                "kernel_name": name,
                "launches": entry["launches"],
                "gpu_ms_total": entry["gpu_ms_total"],
                "passes": 12,
                "gpu_ms_per_pass": entry["gpu_ms_total"] / 12,
                "vgpr": sorted(entry["vgpr"]),
                "lds_block_size": sorted(entry["lds"]),
            }
        )
    family = {
        "launches": sum(row["launches"] for row in kernels),
        "gpu_ms_total": sum(row["gpu_ms_total"] for row in kernels),
        "passes": 12,
    }
    family["gpu_ms_per_pass"] = family["gpu_ms_total"] / 12
    return {
        "attribution": "direct trace; no wall subtraction",
        "family": family,
        "kernels": kernels,
    }


def session_metrics(root):
    path = root / "session.env"
    if not path.exists():
        return {}
    return dict(
        line.split("=", 1) for line in path.read_text().splitlines() if "=" in line
    )


def full(root):
    items = {name: load_run(root, name) for name in RUNS}
    errors = []
    stats = {}
    for name, item in items.items():
        grade_identity = name.endswith("-unprofiled")
        arm_errors = common_errors(item, grade_identity)
        errors.extend(f"{name}:{error}" for error in arm_errors)
        row = {
            "wall": wall_stats(item),
            "identity": identity(item["payload"]),
            "identity_matches_banked": identity(item["payload"])
            == {
                "tokens": EXPECTED_TOKENS,
                "full_stream": EXPECTED_FULL_STREAM,
                "logits": EXPECTED_LOGITS,
            },
            "call_time": call_time(item),
        }
        if name.endswith("-profiled"):
            row["profiler_gate"] = profiler_gate(root, item)
            row["attention"] = attention_stats(root, item)
            errors.extend(
                f"{name}:profiler:{error}"
                for error in row["profiler_gate"].get("errors", [])
            )
            if "error" in row["attention"]:
                errors.append(f"{name}:attention:{row['attention']['error']}")
        stats[name] = row
    default_median = stats["default-unprofiled"]["wall"]["median_ms"]
    alternative_median = stats["alternative-unprofiled"]["wall"]["median_ms"]
    shape_pass = (
        default_median is not None and SHAPE_MIN_MS <= default_median <= SHAPE_MAX_MS
    )
    profiler_pass = all(
        stats[name]["profiler_gate"]["status"] == "PASS"
        for name in ("default-profiled", "alternative-profiled")
    )
    digest_moved = any(
        not stats[name]["identity_matches_banked"]
        for name in ("default-unprofiled", "alternative-unprofiled")
    )
    alternative_faster = (
        default_median is not None
        and alternative_median is not None
        and alternative_median < default_median
    )
    status_errors = [
        error for error in errors if not error.endswith(":logits_mismatch")
    ]
    if status_errors:
        status = "R89_PARTIAL"
    elif not shape_pass:
        status = "SHAPE_NON_GRADED"
    elif not profiler_pass:
        status = "R89_PROFILER_GATE_FAIL"
    elif digest_moved:
        status = "R89_DIGEST_MOVED"
    elif alternative_faster:
        status = "R89_DESIGN_SWAP_MEASURED"
    else:
        status = "R89_WMMA_BEST_EXISTING"
    result = {
        "status": status,
        "identity_basis": "unprofiled output gate; profiled output digests are context",
        "shape_gate": {
            "status": "SHAPE_PASS" if shape_pass else "SHAPE_NON_GRADED",
            "band_ms": [SHAPE_MIN_MS, SHAPE_MAX_MS],
            "control_median_ms": default_median,
        },
        "profiler_gate_pass": profiler_pass,
        "digest_moved": digest_moved,
        "alternative_faster": alternative_faster,
        "design_swap_measured": status == "R89_DESIGN_SWAP_MEASURED",
        "alternative_accuracy_equivalent": not digest_moved,
        "wmma_best_existing_route": status == "R89_WMMA_BEST_EXISTING",
        "compact_kv_build_only_route": status == "R89_WMMA_BEST_EXISTING",
        "build_question": (
            "CHEAPEST_ROUTE_TO_ATTENTION_PRIZE"
            if status == "R89_DESIGN_SWAP_MEASURED"
            else (
                "OPEN"
                if status == "R89_DIGEST_MOVED"
                else (
                    "R90_COMPACT_KV_ONLY_ROUTE"
                    if status == "R89_WMMA_BEST_EXISTING"
                    else "OPEN"
                )
            )
        ),
        "speed_sentence": "NONE",
        "percentage": "NONE",
        "three_way_read": {
            "a": "faster AND all three identity legs match -> design swap is measured",
            "b": "faster but any digest moved -> different job, NO speed sentence, alternative path is not accuracy-equivalent",
            "c": "slower or neutral -> WMMA is the best existing route; compact-KV build is the only way forward",
        },
        "r90_contingent": {
            "ordered": False,
            "card_minutes": 4,
            "requirements": [
                "measured dynamic LDS <= 32768 B from the build print",
                "final VGPR <= 256 at 128 threads",
                "bit-exact outputs before any wall is quoted",
            ],
        },
        "session": session_metrics(root),
        "arms": stats,
        "errors": errors,
    }
    (root / "r89-results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R89 no-build WMMA A/B terminal",
        "",
        f"STATUS: {status}.",
        f"SESSION: {result['session']}",
        f"SHAPE_GATE: {result['shape_gate']}",
        f"PROFILER_GATE_PASS={profiler_pass} DIGEST_MOVED={digest_moved} ALTERNATIVE_FASTER={alternative_faster}",
        f"IDENTITY_BASIS={result['identity_basis']}",
    ]
    for name in RUNS:
        row = stats[name]
        call = row["call_time"] or {}
        lines.append(
            f"ARM run={name} flag_presence={call.get('sdpa_flag_presence')} flag_value={call.get('sdpa_flag_value')} installed_package_grep_count={call.get('installed_package_grep_count')} wheel_md5={call.get('so_md5')} wheel_version={call.get('wheel_version')} wall={row['wall']} identity={row['identity']} identity_matches_banked={row['identity_matches_banked']}"
        )
        if name.endswith("-profiled"):
            lines.append(
                f"PROFILER run={name} gate={row['profiler_gate']} attention={row['attention']}"
            )
    lines += [
        "",
        f"READ_A={result['three_way_read']['a']}",
        f"READ_B={result['three_way_read']['b']}",
        f"READ_C={result['three_way_read']['c']}",
        f"DESIGN_SWAP_MEASURED={result['design_swap_measured']} ALTERNATIVE_ACCURACY_EQUIVALENT={result['alternative_accuracy_equivalent']} WMMA_BEST_EXISTING_ROUTE={result['wmma_best_existing_route']}",
        f"R90_CONTINGENT={result['r90_contingent']}",
        f"ERRORS={errors}",
        "PERCENTAGE=NONE WALL_SENTENCE=NONE PR_CHANGE=NONE BUILD=NONE DECODE_FROZEN=true",
        "No build, PR, merge, answer-key, precision, anchor, or vLLM claim.",
    ]
    (root / "terminal.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"status": status, "errors": errors}, indent=2, sort_keys=True))
    return 0


def main():
    if len(sys.argv) != 3 or sys.argv[1] != "full":
        raise SystemExit("usage: r89_analyze.py full ROOT")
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
                sort_keys=True,
            )
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
