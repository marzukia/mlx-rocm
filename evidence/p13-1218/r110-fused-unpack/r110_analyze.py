#!/usr/bin/env python3
"""R110 gate analysis from the preserved Neon attempt5 artifacts."""

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
ARMS = ("control", "candidate")
CONTROL_HEAD = "d4428f7d9473a36ad9015d6aa018ed0bcfb541ca"
CANDIDATE_HEAD = "8e57f229685314bb1d90a7de94debbf3b873905a"
CONTROL_MD5 = "23039c8fa8777db8ec83763fef442fc0"
CANDIDATE_MD5 = "d702e028a047ee12a73c1e4a77d317ed"
EXPECTED_TOKENS = [976, 88835, 540, 52186, 382, 261, 9800, 3675]
EXPECTED_STREAM = "adc48af7fc0a03dc"


def load(path):
    return json.loads(path.read_text())


def trace_path(arm):
    paths = sorted((ROOT / f"trace-{arm}-profiled").rglob("*_kernel_trace.csv"))
    if len(paths) != 1:
        raise RuntimeError(f"{arm}: expected one kernel trace, found {len(paths)}")
    return paths[0]


def trace_rows(path):
    with path.open(errors="replace", newline="") as handle:
        return [
            row
            for row in csv.DictReader(handle)
            if row.get("Kind") == "KERNEL_DISPATCH"
        ]


def duration_ms(row):
    return max(0, int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6


def is_matrix(name):
    value = name.lower()
    return any(token in value for token in ("cijk_", "qmm_wmma_dense"))


def is_unpack(name):
    value = name.lower()
    return "affine_dequantize_packed" in value or "affine_dequantize_tiled_64" in value


def classify(name):
    value = name.lower()
    if is_matrix(name):
        return "matrix"
    if is_unpack(name):
        return "weight_unpack_dequant"
    if any(token in value for token in ("sdpa", "attention", "flash", "logsumexp")):
        return "attention_parked"
    if any(token in value for token in ("dequant", "quantize")):
        return "weight_unpack_dequant"
    if any(token in value for token in ("copy", "slice", "gather", "staging", "fillbuffer")):
        return "copies_staging"
    return "normalisation_rope_small"


def steady_records(payload):
    return [
        row
        for row in payload.get("reps", [])
        if not row.get("cold")
        and not row.get("error")
        and isinstance(row.get("start_ns"), int)
        and isinstance(row.get("end_ns"), int)
    ]


def select_passes(arm):
    payload = load(ROOT / "results" / f"{arm}-profiled.json")
    rows = trace_rows(trace_path(arm))
    passes = []
    for record in steady_records(payload):
        selected = [
            row
            for row in rows
            if record["start_ns"] <= int(row["Start_Timestamp"]) <= record["end_ns"]
        ]
        selected.sort(key=lambda row: int(row["Start_Timestamp"]))
        if not selected:
            raise RuntimeError(f"{arm}: empty trace window")
        gap, index = max(
            (
                int(second["Start_Timestamp"]) - int(first["End_Timestamp"]),
                index,
            )
            for index, (first, second) in enumerate(zip(selected, selected[1:]))
        )
        boundary = index + 1
        prefill = selected[:boundary]
        matrix_launches = sum(is_matrix(row.get("Kernel_Name") or "") for row in prefill)
        if len(prefill) != 666 or matrix_launches != 125:
            raise RuntimeError(
                f"{arm}: clean-boundary gate rows={len(prefill)} matrix={matrix_launches}"
            )
        classes = defaultdict(lambda: [0, 0.0])
        exact = defaultdict(lambda: [0, 0.0])
        for row in prefill:
            name = row.get("Kernel_Name") or "(unnamed)"
            cls = classify(name)
            classes[cls][0] += 1
            classes[cls][1] += duration_ms(row)
            exact[(cls, name)][0] += 1
            exact[(cls, name)][1] += duration_ms(row)
        passes.append(
            {
                "record_id": record.get("rep"),
                "boundary_method": "largest_inter_kernel_gap",
                "boundary_gap_ms": gap / 1e6,
                "prefill_rows": len(prefill),
                "decode_rows_excluded": len(selected) - len(prefill),
                "matrix_launches": matrix_launches,
                "classes": classes,
                "exact": exact,
            }
        )
    if len(passes) != 9:
        raise RuntimeError(f"{arm}: expected nine clean passes, got {len(passes)}")
    return passes


def aggregate(passes, exact=False):
    keys = set()
    for item in passes:
        keys.update(item["exact" if exact else "classes"])
    result = []
    for key in sorted(keys, key=str):
        values = [item["exact" if exact else "classes"].get(key, [0, 0.0]) for item in passes]
        launches = [value[0] for value in values]
        times = [value[1] for value in values]
        row = {
            "launches_total": sum(launches),
            "gpu_ms_total": sum(times),
            "launches_per_pass": sum(launches) / len(passes),
            "gpu_ms_per_pass": sum(times) / len(passes),
            "median_launches_per_pass": statistics.median(launches),
            "median_gpu_ms_per_pass": statistics.median(times),
        }
        if exact:
            row.update({"class": key[0], "kernel_name": key[1]})
        else:
            row["class"] = key
        result.append(row)
    return result


def mechanism(arm):
    payload = load(ROOT / "results" / f"{arm}-profiled.json")
    rows = trace_rows(trace_path(arm))
    counts = defaultdict(int)
    times = defaultdict(float)
    names = defaultdict(set)
    for row in rows:
        name = row.get("Kernel_Name") or "(unnamed)"
        if is_matrix(name):
            cls = "matrix"
        elif is_unpack(name):
            cls = "unpack"
        else:
            continue
        counts[cls] += 1
        times[cls] += duration_ms(row)
        names[cls].add(name)
    output_gate = payload.get("output_gate", {})
    output_gate_passes = 2 if output_gate.get("count") == 8 else 0
    pass_windows = len(payload.get("reps", [])) + output_gate_passes
    return {
        "trace_pass_windows": pass_windows,
        "pass_window_derivation": f"{len(payload.get('reps', []))} recorded reps + {output_gate_passes} output-gate prefill passes",
        "classes": {
            cls: {
                "kernel_names": sorted(names[cls]),
                "launches_total": counts[cls],
                "launches_per_pass": counts[cls] / pass_windows,
                "gpu_ms_total": times[cls],
                "gpu_ms_per_pass": times[cls] / pass_windows,
            }
            for cls in ("matrix", "unpack")
        },
    }


def identity(arm):
    payload = arm if isinstance(arm, dict) else load(ROOT / "results" / f"{arm}-unprofiled.json")
    gate = payload.get("output_gate", {})
    return {
        "repo_head": payload.get("repo_head"),
        "wheel_so_md5": payload.get("wheel_so_md5"),
        "complete": payload.get("complete"),
        "valid": payload.get("valid"),
        "stream_stable": payload.get("stream_stable"),
        "counter_layout_valid": payload.get("counter_layout_valid"),
        "generated_token_ids": gate.get("generated_token_ids"),
        "stream_sha": gate.get("stream_sha"),
        "logits_sha256": gate.get("logits_sha256"),
        "steady_route_counters": {
            "hits": [row.get("hits") for row in steady_records(payload)],
            "inserts": [row.get("inserts") for row in steady_records(payload)],
        },
    }


def route_log(arm):
    text = (ROOT / "logs" / f"{arm}-unprofiled.log").read_text(errors="replace")
    result = {}
    for key, marker in (
        ("fused_unpack_lines", "[qmm-path] FUSED_UNPACK"),
        ("wmma_lines", "[qmm-path] WMMA"),
        ("dequant_lines", "[qmm-path] DEQUANT-EMM"),
    ):
        result[key] = text.count(marker)
    for line in text.splitlines():
        if line.startswith("[qmm-dcache-stats]"):
            result["qmm_dcache_stats"] = line
    return result


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [json_safe(item) for item in value]
    return value


def main():
    analysis = {"root": "$R110_ROOT", "arms": {}}
    identities = {arm: identity(arm) for arm in ARMS}
    analysis["identity"] = identities
    analysis["identity_gate"] = {
        "token_stream_match": identities["control"]["generated_token_ids"] == identities["candidate"]["generated_token_ids"]
        and identities["control"]["stream_sha"] == identities["candidate"]["stream_sha"],
        "logits_digest_match": identities["control"]["logits_sha256"] == identities["candidate"]["logits_sha256"],
        "basis": "unprofiled control and candidate in the same session",
    }
    analysis["route_counters"] = {arm: route_log(arm) for arm in ARMS}
    analysis["all_trace_mechanism"] = {arm: mechanism(arm) for arm in ARMS}
    clean = {}
    for arm in ARMS:
        passes = select_passes(arm)
        clean[arm] = {
            "passes": passes,
            "classes": aggregate(passes),
            "exact": aggregate(passes, exact=True),
        }
    analysis["clean_basis"] = {
        "divisor": 9,
        "boundary": "largest_inter_kernel_gap",
        "prefill_rows_per_pass": 666,
        "matrix_launches_per_pass": 125,
        "arms": clean,
    }
    analysis["mechanism"] = {}
    for arm in ARMS:
        exact_rows = clean[arm]["exact"]
        classes = {}
        for source_class, output_class in (("matrix", "matrix"), ("weight_unpack_dequant", "unpack")):
            rows = [row for row in exact_rows if row["class"] == source_class]
            classes[output_class] = {
                "kernel_names": sorted({row["kernel_name"] for row in rows}),
                "launches_total": sum(row["launches_total"] for row in rows),
                "gpu_ms_total": sum(row["gpu_ms_total"] for row in rows),
                "launches_per_pass": sum(row["launches_per_pass"] for row in rows),
                "gpu_ms_per_pass": sum(row["gpu_ms_per_pass"] for row in rows),
            }
        analysis["mechanism"][arm] = {
            "basis": "clean_9_passes",
            "trace_pass_windows": 9,
            "pass_window_derivation": "nine steady prefill passes; cold and decode rows excluded",
            "classes": classes,
        }
    analysis["arms"] = {}
    for arm in ARMS:
        arm_record = {}
        for mode in ("unprofiled", "profiled"):
            payload = load(ROOT / "results" / f"{arm}-{mode}.json")
            arm_record[mode] = identity(payload)
            arm_record[mode]["wall_median_ms"] = payload.get("steady", {}).get("median_ms")
            arm_record[mode]["per_rep_walls_ms"] = [
                row.get("wall_ms") for row in payload.get("reps", [])
            ]
        arm_record["all_trace_mechanism"] = analysis["all_trace_mechanism"][arm]
        arm_record["mechanism"] = analysis["mechanism"][arm]
        analysis["arms"][arm] = arm_record
    class_values = {}
    for arm in ARMS:
        classes = {row["class"]: row for row in clean[arm]["classes"]}
        matrix = classes["matrix"]["gpu_ms_per_pass"]
        unpack = classes["weight_unpack_dequant"]["gpu_ms_per_pass"]
        class_values[arm] = {"matrix_ms_per_pass": matrix, "unpack_ms_per_pass": unpack, "combined_ms_per_pass": matrix + unpack}
    analysis["class_values"] = class_values
    analysis["class_gate"] = {
        "basis": "clean_9_passes",
        "fixed_bar_ms_per_pass": 66.00,
        "ordered_baseline_ms_per_pass": 70.98,
        "ordered_session_spread_ms_per_pass": "67.46-68.33",
        "reference_ceiling_ms_per_pass_fused": 60.68,
        "candidate_combined_ms_per_pass": class_values["candidate"]["combined_ms_per_pass"],
        "bar_met": class_values["candidate"]["combined_ms_per_pass"] <= 66.00,
    }
    analysis["status"] = (
        "R110_GATE_PASS"
        if analysis["identity_gate"]["token_stream_match"]
        and analysis["identity_gate"]["logits_digest_match"]
        and analysis["class_gate"]["bar_met"]
        else "R110_GATE_FAIL"
    )
    out = ROOT / "r110-analysis.json"
    out.write_text(json.dumps(json_safe(analysis), indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": analysis["status"], "identity_gate": analysis["identity_gate"], "class_values": class_values, "class_gate": analysis["class_gate"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
