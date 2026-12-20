#!/usr/bin/env python3
"""R94 paired profiled analysis. Walls stay in JSON; the terminal has no speed sentence."""

import csv
import json
import statistics
import sys
import traceback
from collections import defaultdict
from pathlib import Path

RUNS = ("current-a", "candidate-a", "current-b", "candidate-b")
ARM = {
    "current-a": "current",
    "candidate-a": "candidate",
    "current-b": "current",
    "candidate-b": "candidate",
}
EXPECTED_MD5 = {
    "current": "6552c32444b5a7a4edced958511af1e9",
    "candidate": "23039c8fa8777db8ec83763fef442fc0",
}
EXPECTED_HEAD = {
    "current": "8f68671939cc51b19cc868ba5c9e446c1154cfc8",
    "candidate": "d4428f7d9473a36ad9015d6aa018ed0bcfb541ca",
}
PROFILER_MD5 = "132cb6a860aa84f0457251da97f6aa73"
PROFILER_SUFFIX = "radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3"
EXPECTED_TOKENS = [976, 88835, 540, 52186, 382, 261, 9800, 3675]
EXPECTED_ONE_STREAM = "3cb65cad26f0a517"
EXPECTED_FULL_STREAM = "adc48af7fc0a03dc"
EXPECTED_LOGITS = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
ATTENTION_TOKENS = ("sdpa", "attention", "flash", "logsumexp")


def load_run(root, name):
    result = root / "results" / f"{name}.json"
    rc_path = root / "results" / f"{name}.rc"
    log_path = root / "logs" / f"{name}.log"
    env_path = root / "results" / f"{name}.env"
    return {
        "name": name,
        "payload": json.loads(result.read_text()) if result.exists() else None,
        "rc": int(rc_path.read_text().strip()) if rc_path.exists() else None,
        "log": log_path.read_text(errors="replace") if log_path.exists() else "",
        "env": env_path.read_text(errors="replace") if env_path.exists() else "",
    }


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
                raw = json.loads(line.split("R89-CALL-TIME ", 1)[1])
            except Exception:
                return {"error": "unparseable"}
            keys = (
                "import_check",
                "installed_package_grep_count",
                "qmm_path_trace",
                "sdpa_flag_presence",
                "sdpa_flag_value",
                "so_md5",
                "wheel_version",
            )
            return {key: raw.get(key) for key in keys}
    return None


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


def trace_paths(root, name):
    directory = root / f"trace-{name}"
    return sorted(directory.rglob("*_kernel_trace.csv")) if directory.exists() else []


def trace_rows(path):
    with path.open(errors="replace", newline="") as handle:
        return [
            row
            for row in csv.DictReader(handle)
            if row.get("Kind") == "KERNEL_DISPATCH"
        ]


def relative_trace_path(root, path):
    parts = list(path.relative_to(root).parts)
    if len(parts) > 2 and parts[0].startswith("trace-"):
        parts[1] = "gpu"
    return "/".join(parts)


def profiler_gate(root, item):
    paths = trace_paths(root, item["name"])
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
        start = record.get("start_ns", 0)
        end = record.get("end_ns", 0)
        if not isinstance(wall, (int, float)) or not wall:
            continue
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
        "trace_csv": relative_trace_path(root, paths[0]),
        "errors": [] if all(checks.values()) else ["profiler_gate"],
    }


def attention_stats(root, item):
    paths = trace_paths(root, item["name"])
    if len(paths) != 1:
        return {"error": f"trace_csv_count={len(paths)}"}
    rows = trace_rows(paths[0])
    per_pass = []
    grouped = defaultdict(
        lambda: {"launches": 0, "gpu_ms_total": 0.0, "vgpr": set(), "lds": set()}
    )
    for record in steady_records(item):
        start = record.get("start_ns", 0)
        end = record.get("end_ns", 0)
        selected = [
            row
            for row in rows
            if start <= int(row["Start_Timestamp"]) <= end
            and any(
                token in (row.get("Kernel_Name") or "").lower()
                for token in ATTENTION_TOKENS
            )
        ]
        duration = sum(
            (int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6
            for row in selected
        )
        per_pass.append(
            {"rep": record.get("rep"), "gpu_ms": duration, "launches": len(selected)}
        )
        for row in selected:
            name = row.get("Kernel_Name") or "(unnamed)"
            entry = grouped[name]
            entry["launches"] += 1
            entry["gpu_ms_total"] += (
                int(row["End_Timestamp"]) - int(row["Start_Timestamp"])
            ) / 1e6
            entry["vgpr"].add(row.get("VGPR_Count", ""))
            entry["lds"].add(row.get("LDS_Block_Size", ""))
    passes = len(per_pass)
    total = sum(x["gpu_ms"] for x in per_pass)
    kernels = []
    for name, entry in sorted(grouped.items()):
        kernels.append(
            {
                "kernel_name": name,
                "launches": entry["launches"],
                "gpu_ms_total": entry["gpu_ms_total"],
                "gpu_ms_per_pass": entry["gpu_ms_total"] / passes if passes else None,
                "vgpr": sorted(entry["vgpr"]),
                "lds_block_size": sorted(entry["lds"]),
            }
        )
    family = {
        "launches": sum(x["launches"] for x in kernels),
        "gpu_ms_total": total,
        "passes": passes,
        "gpu_ms_per_pass": total / passes if passes else None,
        "median_gpu_ms_per_pass": (
            statistics.median(x["gpu_ms"] for x in per_pass) if per_pass else None
        ),
    }
    return {
        "attribution": "direct trace by kernel name; one identity_run replication is one pass; cold and output-gate work excluded",
        "per_pass": per_pass,
        "family": family,
        "kernels": kernels,
    }


def common_errors(item):
    arm = ARM[item["name"]]
    payload = item["payload"]
    errors = []
    if payload is None:
        return ["missing_result"]
    if item["rc"] != 0:
        errors.append(f"rc={item['rc']}")
    for key in ("complete", "valid", "stream_stable", "counter_layout_valid"):
        if payload.get(key) is not True:
            errors.append(f"{key}={payload.get(key)}")
    if payload.get("wheel_so_md5") != EXPECTED_MD5[arm]:
        errors.append("wheel_mismatch")
    if payload.get("repo_head") != EXPECTED_HEAD[arm]:
        errors.append("repo_head_mismatch")
    gate = payload.get("output_gate", {})
    if gate.get("count") != 8:
        errors.append(f"output_count={gate.get('count')}")
    got = identity(payload)
    if got["tokens"] != EXPECTED_TOKENS:
        errors.append("token_stream_mismatch")
    if got["full_stream"] != EXPECTED_FULL_STREAM:
        errors.append("full_stream_mismatch")
    reps = payload.get("reps", [])
    if len(reps) != 6:
        errors.append(f"rep_count={len(reps)}")
    if len(steady_records(item)) != 5:
        errors.append(f"steady_count={len(steady_records(item))}")
    for rep in reps:
        if rep.get("error"):
            errors.append(f"rep{rep.get('rep')}_error")
        elif rep.get("stream_sha") != EXPECTED_ONE_STREAM:
            errors.append(f"rep{rep.get('rep')}_stream_mismatch")
        if rep.get("sdpa_flag_presence") is not False:
            errors.append(f"rep{rep.get('rep')}_flag_presence")
        if rep.get("sdpa_flag_value") != "<absent>":
            errors.append(f"rep{rep.get('rep')}_flag_value")
        if not isinstance(rep.get("installed_package_grep_count"), int):
            errors.append(f"rep{rep.get('rep')}_grep_count_absent")
    call = call_time(item)
    if call is None:
        errors.append("call_time_absent")
    else:
        if call.get("so_md5") != EXPECTED_MD5[arm]:
            errors.append("call_time_wheel_mismatch")
        if not call.get("wheel_version"):
            errors.append("call_time_wheel_version_absent")
        if (
            call.get("sdpa_flag_presence") is not False
            or call.get("sdpa_flag_value") != "<absent>"
        ):
            errors.append("call_time_flag_mismatch")
        if not isinstance(call.get("installed_package_grep_count"), int):
            errors.append("call_time_grep_count_absent")
    return errors


def session_metrics(root):
    path = root / "session.env"
    if not path.exists():
        return {}
    return dict(
        line.split("=", 1) for line in path.read_text().splitlines() if "=" in line
    )


def occupancy_evidence(root, items):
    lines = (root / "session.log").read_text(errors="replace").splitlines()
    occupancy = []
    attributes = []
    layout = []
    for line in lines:
        if line.startswith("OCCUPANCY "):
            fields = dict(part.split("=", 1) for part in line.split() if "=" in part)
            occupancy.append(fields)
        elif line.startswith("KERNEL_ATTRIBUTES "):
            fields = dict(part.split("=", 1) for part in line.split() if "=" in part)
            attributes.append(fields)
    for item in items.values():
        layout.extend(
            line for line in item["log"].splitlines() if "[wmma-layout]" in line
        )
    return {
        "occupancy": occupancy,
        "kernel_attributes": attributes,
        "launcher_layout": sorted(set(layout)),
    }


def arm_total(root, items, arm):
    selected = [item for item in items.values() if ARM[item["name"]] == arm]
    walls = [
        row["wall_ms"]
        for item in selected
        for row in steady_records(item)
        if isinstance(row.get("wall_ms"), (int, float))
    ]
    attention_values = [
        row["gpu_ms"]
        for item in selected
        for row in (item.get("attention") or {}).get("per_pass", [])
        if isinstance(row.get("gpu_ms"), (int, float))
    ]
    return {
        "steady_n": len(walls),
        "wall_median_ms": statistics.median(walls) if walls else None,
        "wall_spread_ms": max(walls) - min(walls) if walls else None,
        "attention_steady_n": len(attention_values),
        "attention_median_gpu_ms_per_pass": (
            statistics.median(attention_values) if attention_values else None
        ),
        "attention_mean_gpu_ms_per_pass": (
            statistics.mean(attention_values) if attention_values else None
        ),
    }


def unprofiled_control(root):
    """Read the same-session unchanged-code gate, if the launcher recorded one."""
    item = load_run(root, "control-unprofiled")
    payload = item["payload"]
    if payload is None:
        return {"status": "ABSENT", "identity": None, "checks": {}}
    got = identity(payload)
    expected = {
        "tokens": EXPECTED_TOKENS,
        "full_stream": EXPECTED_FULL_STREAM,
        "logits": EXPECTED_LOGITS,
    }
    checks = {
        "rc_zero": item["rc"] == 0,
        "valid": payload.get("valid") is True,
        "unchanged_wheel": payload.get("wheel_so_md5") == EXPECTED_MD5["current"],
        "unchanged_head": payload.get("repo_head") == EXPECTED_HEAD["current"],
        "output_count": payload.get("output_gate", {}).get("count") == 8,
        "identity_matches_bank": got == expected,
    }
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "identity": got,
        "checks": checks,
        "wheel_md5": payload.get("wheel_so_md5"),
        "repo_head": payload.get("repo_head"),
    }


def build_stamp(root):
    """Return the rebuild record; an old bank without one has unknown duration."""
    path = root / "build.env"
    if not path.exists():
        return {
            "status": "UNKNOWN",
            "reason": "R94 bank has no BUILD START/DONE stamp; duration is unknown, not zero",
        }
    fields = dict(
        line.split("=", 1) for line in path.read_text().splitlines() if "=" in line
    )
    required = ("start_iso", "done_iso", "so_md5")
    complete = all(fields.get(key) for key in required)
    return {
        "status": "PASS" if complete else "INCOMPLETE",
        "fields": fields,
        "reason": None if complete else "build stamp is incomplete",
    }


def full(root):
    items = {name: load_run(root, name) for name in RUNS}
    control = unprofiled_control(root)
    build = build_stamp(root)
    errors = []
    stats = {}
    for name, item in items.items():
        arm_errors = common_errors(item)
        errors.extend(f"{name}:{error}" for error in arm_errors)
        row = {
            "wall": wall_stats(item),
            "identity": identity(item["payload"]),
            "call_time": call_time(item),
        }
        row["identity_matches_banked"] = row["identity"] == {
            "tokens": EXPECTED_TOKENS,
            "full_stream": EXPECTED_FULL_STREAM,
            "logits": EXPECTED_LOGITS,
        }
        row["profiler_gate"] = profiler_gate(root, item)
        row["attention"] = attention_stats(root, item)
        errors.extend(
            f"{name}:profiler:{error}"
            for error in row["profiler_gate"].get("errors", [])
        )
        if "error" in row["attention"]:
            errors.append(f"{name}:attention:{row['attention']['error']}")
        stats[name] = row
        item["attention"] = row["attention"]
    totals = {arm: arm_total(root, items, arm) for arm in ("current", "candidate")}
    control_pass = control["status"] == "PASS"
    digest_moved = (
        control["identity"]["logits"] != EXPECTED_LOGITS if control_pass else None
    )
    profiler_pass = all(
        row["profiler_gate"]["status"] == "PASS" for row in stats.values()
    )
    occupancy = occupancy_evidence(root, items)
    current_blocks = next(
        (
            int(x["blocks"])
            for x in occupancy["occupancy"]
            if x.get("config") == "current"
        ),
        None,
    )
    candidate_blocks = next(
        (
            int(x["blocks"])
            for x in occupancy["occupancy"]
            if x.get("config") == "new" and int(x.get("smem_bytes", -1)) == 32768
        ),
        None,
    )
    current_attention = totals["current"]["attention_median_gpu_ms_per_pass"]
    candidate_attention = totals["candidate"]["attention_median_gpu_ms_per_pass"]
    attention_ratio = (
        current_attention / candidate_attention
        if current_attention and candidate_attention
        else None
    )
    attention_change = (
        (candidate_attention - current_attention) / current_attention * 100
        if current_attention and candidate_attention
        else None
    )
    occupancy_premise = (
        current_blocks == 1 and candidate_blocks is not None and candidate_blocks >= 2
    )
    bit_exact = None if not control_pass else not digest_moved
    if not control_pass:
        read_one = "NOT_EVALUABLE_CONTROL_RULE"
        read_two = "NOT_EVALUABLE_CONTROL_RULE"
    elif digest_moved:
        read_one = "NOT_FIRED_SEMANTICS_FINDING"
        read_two = "NOT_EVALUABLE_SEMANTICS_FINDING"
    else:
        read_one = (
            "FIRED"
            if occupancy_premise
            and attention_ratio is not None
            and attention_ratio >= 1.7
            else "NOT_FIRED"
        )
        read_two = (
            "FIRED_OCCUPANCY_NOT_BINDING"
            if occupancy_premise
            and attention_change is not None
            and abs(attention_change) < 20
            else "NOT_FIRED"
        )
    read_three = (
        "FIRED" if current_blocks is not None and current_blocks >= 2 else "NOT_FIRED"
    )
    read_four = (
        "NOT_FIRED_CONTROL_RULE"
        if not control_pass
        else ("FIRED" if digest_moved else "NOT_FIRED")
    )
    hard_errors = [x for x in errors if not x.endswith(":logits_mismatch")]
    if hard_errors:
        status = "R94_PARTIAL"
    elif not profiler_pass:
        status = "R94_PROFILER_GATE_FAIL"
    elif not control_pass:
        status = "R94_CONTROL_GATE_ABSENT"
    elif digest_moved:
        status = "R94_SEMANTICS_FINDING"
    else:
        status = "R94_MEASURED"
    result = {
        "status": status,
        "identity_basis": "unprofiled control gate; profiled digests are context",
        "unprofiled_control": control,
        "control_rule": {
            "status": "PASS" if control_pass else "NOT_EVALUABLE_CONTROL_GATE_ABSENT",
            "unchanged_code_arm": "current",
            "same_session": True,
            "gate": "unprofiled",
            "profiled_digests": "context",
        },
        "build": build,
        "digest_verdict": (
            "NOT_FIRED_CONTROL_RULE"
            if not control_pass
            else ("FIRED" if digest_moved else "NOT_FIRED")
        ),
        "digest_moved": digest_moved,
        "bit_exact_logits": bit_exact,
        "profiler_gate_pass": profiler_pass,
        "speed_claim": "NONE",
        "percentage": "NONE",
        "wall_sentence": "NONE",
        "occupancy": occupancy,
        "occupancy_premise": occupancy_premise,
        "pre_registered_reads": {
            "occupancy_binding": read_one,
            "occupancy_not_binding_under_20_percent": read_two,
            "current_occupancy_already_at_least_two": read_three,
            "any_logits_digest_move": read_four,
        },
        "attention_ratio_context": attention_ratio,
        "attention_change_percent_context": attention_change,
        "semantics_question_for_operator": digest_moved is True,
        "profiled_digest_sharing": len(
            {row["identity"]["logits"] for row in stats.values()}
        )
        == 1,
        "session": session_metrics(root),
        "arms": stats,
        "arm_totals": totals,
        "errors": errors,
    }
    (root / "r94-results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R94 paired phi4-mini terminal",
        "",
        f"STATUS: {status}.",
        f"SESSION: {result['session']}",
        f"IDENTITY_BASIS={result['identity_basis']}",
        f"CONTROL_RULE={result['control_rule']}",
        f"BUILD={build}",
        f"PROFILER_GATE_PASS={profiler_pass} DIGEST_MOVED={digest_moved} BIT_EXACT_LOGITS={bit_exact}",
        f"OCCUPANCY={occupancy['occupancy']}",
        f"KERNEL_ATTRIBUTES={occupancy['kernel_attributes']}",
        f"LAUNCHER_LAYOUT={occupancy['launcher_layout']}",
        f"PROFILED_DIGEST_SHARING={result['profiled_digest_sharing']}",
    ]
    for name in RUNS:
        row = stats[name]
        call = row["call_time"] or {}
        lines.append(
            f"ARM run={name} wheel_md5={call.get('so_md5')} wheel_version={call.get('wheel_version')} flag_presence={call.get('sdpa_flag_presence')} flag_value={call.get('sdpa_flag_value')} identity={row['identity']} identity_matches_banked={row['identity_matches_banked']}"
        )
        lines.append(
            f"PROFILER run={name} gate={row['profiler_gate']} attention={row['attention']['family']}"
        )
    for arm in ("current", "candidate"):
        total = totals[arm]
        lines.append(
            f"ARM_TOTAL arm={arm} attention_steady_n={total['attention_steady_n']} attention_median_gpu_ms_per_pass={total['attention_median_gpu_ms_per_pass']} attention_mean_gpu_ms_per_pass={total['attention_mean_gpu_ms_per_pass']}"
        )
    lines += [
        "",
        f"READ_OCCUPANCY_BINDING={read_one}",
        f"READ_OCCUPANCY_NOT_BINDING={read_two}",
        f"READ_CURRENT_OCCUPANCY={read_three}",
        f"READ_ANY_LOGITS_DIGEST_MOVE={read_four}",
        f"SEMANTICS_QUESTION_FOR_OPERATOR={digest_moved is True} SPEED_CLAIM=NONE PERCENTAGE=NONE WALL_SENTENCE=NONE",
        f"ERRORS={errors}",
        "No PR merge, decode, answer-key, precision, anchor, or vLLM claim.",
    ]
    (root / "terminal.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"status": status, "errors": errors}, indent=2, sort_keys=True))
    return 0 if not hard_errors else 1


def main():
    if len(sys.argv) != 3 or sys.argv[1] != "full":
        raise SystemExit("usage: r94_analyze.py full ROOT")
    try:
        return full(Path(sys.argv[2]).resolve())
    except Exception as exc:
        traceback.print_exc()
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
