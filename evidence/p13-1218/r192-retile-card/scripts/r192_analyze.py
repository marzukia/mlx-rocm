#!/usr/bin/env python3
"""Analyze R192 raw arms using Dispatch_Id attribution and the work-item unit rule."""

import csv
import json
import math
import re
import sys
from pathlib import Path

RUN = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
EXPECTED_MAIN_PER_REP = 31
PROFILER_MD5 = "132cb6a860aa84f0457251da97f6aa73"


def load(path):
    return json.loads(path.read_text())


def env(path):
    result = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key] = value
    return result


def trace_rows(label):
    paths = sorted((RUN / "traces" / label).rglob("*_kernel_trace.csv"))
    if len(paths) != 1:
        raise RuntimeError(f"expected one trace for {label}, got {paths}")
    with paths[0].open(errors="replace", newline="") as handle:
        return [
            row
            for row in csv.DictReader(handle)
            if row.get("Kind") == "KERNEL_DISPATCH"
        ]


def duration_ms(row):
    return max(0, int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6


def window_index(row, windows):
    timestamp = int(row["Start_Timestamp"])
    for index, (start, end) in enumerate(windows):
        if start <= timestamp <= end:
            return index
    return None


def geometry(row):
    fields = [
        "Workgroup_Size_X",
        "Workgroup_Size_Y",
        "Workgroup_Size_Z",
        "Grid_Size_X",
        "Grid_Size_Y",
        "Grid_Size_Z",
        "VGPR_Count",
        "LDS_Block_Size",
        "Scratch_Size",
    ]
    item = {field: int(row[field]) for field in fields}
    workgroups = 1
    for axis in "XYZ":
        grid = item[f"Grid_Size_{axis}"]
        block = item[f"Workgroup_Size_{axis}"]
        if grid % block:
            raise RuntimeError(f"grid/workgroup mismatch on {axis}")
        workgroups *= grid // block
    workgroup_threads = math.prod(item[f"Workgroup_Size_{axis}"] for axis in "XYZ")
    launched_threads = math.prod(item[f"Grid_Size_{axis}"] for axis in "XYZ")
    item.update(
        workgroups_per_launch=workgroups,
        workgroup_threads=workgroup_threads,
        launched_threads_per_launch=launched_threads,
        unit_rule="Grid_Size_* are work-item counts; divide each by Workgroup_Size_* to get workgroups.",
    )
    return item


def digest(payload):
    gate = payload.get("output_gate", {})
    return {
        "generated_token_ids": gate.get("generated_token_ids"),
        "stream_sha": gate.get("stream_sha"),
        "logits_sha256": gate.get("logits_sha256"),
    }


def numerical_delta(control_label, retile_label, pair):
    control_path = RUN / "results" / f"logits_{control_label}.npy"
    retile_path = RUN / "results" / f"logits_{retile_label}.npy"
    if not control_path.exists() or not retile_path.exists():
        return {"pair": pair, "status": "MISSING_LOGITS"}
    try:
        import numpy as np
    except ImportError:
        return {"pair": pair, "status": "NUMPY_UNAVAILABLE"}
    control = np.load(control_path)
    retile = np.load(retile_path)
    delta = np.abs(control.astype(np.float64) - retile.astype(np.float64))
    result = {
        "pair": pair,
        "status": "MEASURED",
        "shape": list(control.shape),
        "changed_elements": int(np.count_nonzero(delta)),
        "total_elements": int(delta.size),
        "max_abs_delta": float(delta.max()),
        "mean_abs_delta": float(delta.mean()),
        "control_logits_sha256": load(RUN / "results" / f"{control_label}.json")[
            "output_gate"
        ]["logits_sha256"],
        "retile_logits_sha256": load(RUN / "results" / f"{retile_label}.json")[
            "output_gate"
        ]["logits_sha256"],
    }
    (OUT / f"numerical-delta-{pair}.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    return result


def profile_arm(label, payload):
    reps = payload.get("reps", [])
    windows = [(rep["start_ns"], rep["end_ns"]) for rep in reps]
    steady = [
        index for index, rep in enumerate(reps) if index > 0 and not rep.get("error")
    ]
    rows = sorted(
        (
            row
            for row in trace_rows(label)
            if "kernel_sdpa_flash_wmma<" in row["Kernel_Name"]
        ),
        key=lambda row: int(row["Dispatch_Id"]),
    )
    inside_steady = []
    inside_all = []
    outside = []
    cold = []
    for row in rows:
        index = window_index(row, windows)
        if index is None:
            outside.append(row)
        else:
            inside_all.append(row)
            if index in steady:
                inside_steady.append(row)
            else:
                cold.append(row)
    geometries = {tuple(sorted(geometry(row).items())) for row in rows}
    geometry_item = geometry(rows[0]) if rows and len(geometries) == 1 else None
    expected = EXPECTED_MAIN_PER_REP * len(steady)
    coverage = 100.0 * len(inside_steady) / expected if expected else 0.0
    kernel_sum = (
        sum(duration_ms(row) for row in inside_steady) / len(steady) if steady else None
    )
    layout_lines = list(dict.fromkeys(payload.get("route_layout_lines", [])))
    layout_grid = []
    dynamic_smem = []
    blocks_per_cu = []
    for line in layout_lines:
        layout_grid.extend(
            int(value) for value in re.findall(r"grid_workgroups=(\d+)", line)
        )
        dynamic_smem.extend(
            int(value) for value in re.findall(r"dynamic_smem=(\d+)", line)
        )
        blocks_per_cu.extend(re.findall(r"blocks_per_CU=(\d+|unavailable)", line))
    return {
        "label": label,
        "complete": bool(payload.get("complete")),
        "output_gate_status": payload.get("output_gate", {}).get("status"),
        "output_digest": digest(payload),
        "steady_reps": steady,
        "expected_main_rows": expected,
        "inside_steady_main_rows": len(inside_steady),
        "coverage_percent": coverage,
        "coverage_gate": "PASS" if 85 <= coverage <= 100 else "FAIL",
        "remainder_row_count": len(rows) - len(inside_steady),
        "total_main_rows": len(rows),
        "outside_window_main_rows": len(outside),
        "cold_excluded_main_rows": len(cold),
        "attention_kernel_sum_ms_per_pass": kernel_sum,
        "geometry": geometry_item,
        "geometry_count": len(geometries),
        "layout_grid_workgroups": layout_grid,
        "layout_dynamic_smem": dynamic_smem,
        "layout_blocks_per_cu": blocks_per_cu,
        "layout_lines": layout_lines,
        "median_ms": payload.get("median_ms"),
        "cold_excluded_median_ms": payload.get("cold_excluded_median_ms"),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    labels = [
        "01-control-profiled",
        "02-retile-profiled",
        "03-retile-unprofiled",
        "04-control-unprofiled",
    ]
    payloads = {label: load(RUN / "results" / f"{label}.json") for label in labels}
    numerical = {
        "profiled": numerical_delta(labels[0], labels[1], "profiled"),
        "unprofiled": numerical_delta(labels[3], labels[2], "unprofiled"),
    }
    session = env(RUN / "results/session.env")
    profiled = {label: profile_arm(label, payloads[label]) for label in labels[:2]}
    control = profiled[labels[0]]
    retile = profiled[labels[1]]
    control_workgroups = (
        control["geometry"]["workgroups_per_launch"] if control["geometry"] else None
    )
    retile_workgroups = (
        retile["geometry"]["workgroups_per_launch"] if retile["geometry"] else None
    )
    route_status = "ROUTE_TAKEN" if retile_workgroups == 768 else "ROUTE_NOT_TAKEN"
    control_status = (
        "CONTROL_GEOMETRY_EXPECTED"
        if control_workgroups == 384
        else "CONTROL_GEOMETRY_UNEXPECTED"
    )
    profiled_digest_match = digest(payloads[labels[0]]) == digest(payloads[labels[1]])
    unprofiled_digest_match = digest(payloads[labels[3]]) == digest(payloads[labels[2]])
    digest_match = profiled_digest_match and unprofiled_digest_match
    environment_text = (RUN / "logs/00-environment.log").read_text(errors="replace")
    profiler_provenance = (
        "PROFILER_MD5=" + PROFILER_MD5 in environment_text
        and "version:" in environment_text
        and "PROFILER_VERSION_RC=0" in environment_text
        and "DF_RC=0" in environment_text
    )
    tmp_df = all(
        "TMPDIR=/var/tmp" in (RUN / "logs" / f"{label}.log").read_text(errors="replace")
        and "Filesystem" in (RUN / "logs" / f"{label}.log").read_text(errors="replace")
        for label in labels
    )
    coverage_pass = all(item["coverage_gate"] == "PASS" for item in profiled.values())
    runs_completed = sum(bool(payload.get("complete")) for payload in payloads.values())
    gates_pass = (
        runs_completed == 4
        and digest_match
        and profiler_provenance
        and tmp_df
        and coverage_pass
    )
    control_sum = control["attention_kernel_sum_ms_per_pass"]
    retile_sum = retile["attention_kernel_sum_ms_per_pass"]
    movement_ratio = (
        control_sum / retile_sum if control_sum is not None and retile_sum else None
    )
    if route_status == "ROUTE_NOT_TAKEN":
        read_a = read_b = "NOT_EVALUATED_ROUTE_NOT_TAKEN"
    else:
        read_a = (
            "FIRED_TILE_GRANULARITY"
            if retile_sum is not None and retile_sum <= 20
            else "NOT_FIRED"
        )
        read_b = (
            "FIRED_WORKGROUP_STORY_DEMOTED"
            if movement_ratio is not None and movement_ratio < 2
            else "NOT_FIRED"
        )
    read_c = (
        "FIRED_INSTRUMENT_FINDING" if route_status == "ROUTE_NOT_TAKEN" else "NOT_FIRED"
    )
    read_d = "NOT_FIRED" if digest_match else "FIRED_NUMERICAL_DEFECT"
    if not gates_pass:
        status = "NUMERICAL_DEFECT" if not digest_match else "GATE_FAIL"
    elif route_status == "ROUTE_NOT_TAKEN":
        status = "COMPLETE_ROUTE_NOT_TAKEN"
    else:
        status = "COMPLETE_GATES_PASS"
    primary_route = (
        "K8192_CONFIGURATION"
        if read_b.startswith("FIRED")
        else (
            "REFERENCE_STYLE_16X4_SLOT_CANDIDATE"
            if read_a.startswith("FIRED")
            else "PENDING_CLOUDY"
        )
    )
    analysis = {
        "status": status,
        "controls": {
            "build": "NOT_RUN",
            "decode": "FROZEN",
            "card": "R192",
            "pr": "NOT_RUN",
            "merge": "NOT_RUN",
            "vllm": "UNTOUCHED",
        },
        "wheel_md5": payloads[labels[0]].get("wheel_md5"),
        "record_head": payloads[labels[0]].get("record_head"),
        "lane_head": payloads[labels[0]].get("lane_head"),
        "machine_time": {
            "start_iso": session.get("start_iso"),
            "done_iso": session.get("done_iso"),
            "elapsed_s": float(session.get("elapsed_s", "nan")),
            "runs_completed": runs_completed,
            "runs_requested": 4,
            "runs_completed_named": [
                label for label in labels if payloads[label].get("complete")
            ],
        },
        "gates": {
            "runs_completed": runs_completed == 4,
            "output_digest_match": digest_match,
            "profiler_provenance": profiler_provenance,
            "tmp_df_inside_every_arm": tmp_df,
            "coverage_85_100": coverage_pass,
            "all_pass": gates_pass,
        },
        "route": {
            "status": route_status,
            "control_status": control_status,
            "control_workgroups": control_workgroups,
            "retile_workgroups": retile_workgroups,
            "expected_retile_workgroups": 768,
            "control_layout_grid_workgroups": control["layout_grid_workgroups"],
            "retile_layout_grid_workgroups": retile["layout_grid_workgroups"],
            "retile_layout_dynamic_smem": retile["layout_dynamic_smem"],
            "retile_layout_blocks_per_cu": retile["layout_blocks_per_cu"],
        },
        "profiled_arms": profiled,
        "unprofiled_arms": {
            label: {
                "complete": bool(payloads[label].get("complete")),
                "output_gate_status": payloads[label]
                .get("output_gate", {})
                .get("status"),
                "output_digest": digest(payloads[label]),
                "median_ms": payloads[label].get("median_ms"),
                "cold_excluded_median_ms": payloads[label].get(
                    "cold_excluded_median_ms"
                ),
            }
            for label in labels[2:]
        },
        "digest_comparison": {
            "profiled_control_vs_retile": profiled_digest_match,
            "unprofiled_control_vs_retile": unprofiled_digest_match,
            "all_match": digest_match,
        },
        "numerical_delta": numerical,
        "reads": {
            "a": read_a,
            "b": read_b,
            "c": read_c,
            "d": read_d,
            "movement_ratio_control_over_retile": movement_ratio,
            "primary_route": primary_route,
        },
        "coverage_definition": "inside-steady main WMMA rows divided by 31 expected rows per steady rep; remainder is all other selected main rows, including cold and outside-window rows",
        "attribution": "rows sorted by integer Dispatch_Id before window selection and aggregation; no trace file-order pairing",
        "fresh_clone_digest_proof": "SEE_FRESH-CLONE.md",
        "no_speed_sentence": True,
    }
    (OUT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    route_proof = {
        "route": analysis["route"],
        "retile_layout_lines": retile["layout_lines"],
        "retile_geometry": retile["geometry"],
        "control_geometry": control["geometry"],
        "coverage": {
            label: {
                key: item[key]
                for key in (
                    "expected_main_rows",
                    "inside_steady_main_rows",
                    "coverage_percent",
                    "coverage_gate",
                    "remainder_row_count",
                )
            }
            for label, item in profiled.items()
        },
    }
    (OUT / "route-proof.json").write_text(
        json.dumps(route_proof, indent=2, sort_keys=True) + "\n"
    )
    with (OUT / "arm-summary.csv").open("w", newline="") as handle:
        fields = [
            "label",
            "complete",
            "output_gate",
            "median_ms",
            "cold_excluded_median_ms",
            "workgroups",
            "attention_kernel_sum_ms_per_pass",
            "coverage_percent",
            "row_count",
            "remainder",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for label in labels:
            payload = payloads[label]
            item = profiled.get(label, {})
            writer.writerow(
                {
                    "label": label,
                    "complete": bool(payload.get("complete")),
                    "output_gate": payload.get("output_gate", {}).get("status"),
                    "median_ms": payload.get("median_ms"),
                    "cold_excluded_median_ms": payload.get("cold_excluded_median_ms"),
                    "workgroups": (
                        item.get("geometry", {}).get("workgroups_per_launch")
                        if item.get("geometry")
                        else ""
                    ),
                    "attention_kernel_sum_ms_per_pass": item.get(
                        "attention_kernel_sum_ms_per_pass", ""
                    ),
                    "coverage_percent": item.get("coverage_percent", ""),
                    "row_count": item.get("inside_steady_main_rows", ""),
                    "remainder": item.get("remainder_row_count", ""),
                }
            )
    terminal = [
        "# R192 terminal",
        "",
        f"STATUS={status}; BUILD=NOT_RUN; DECODE=FROZEN; PR=NOT_RUN; MERGE=NOT_RUN; VLLM=UNTOUCHED.",
        f"WHEEL={analysis['wheel_md5']}; RECORD_HEAD={analysis['record_head']}; LANE_HEAD={analysis['lane_head']}.",
        f"MACHINE_TIME=elapsed_s={analysis['machine_time']['elapsed_s']}; runs_completed={runs_completed}/4; runs_completed_named={','.join(analysis['machine_time']['runs_completed_named'])}.",
        f"ROUTE={route_status}; control_workgroups={control_workgroups}; retile_workgroups={retile_workgroups}; expected_retile=768.",
        f"RETILE_LAYOUT=grid_workgroups={retile['layout_grid_workgroups']}; dynamic_smem={retile['layout_dynamic_smem']}; blocks_per_CU={retile['layout_blocks_per_cu']}.",
        f"CONTROL_KERNEL_SUM_MS_PER_PASS={control_sum}; RETILE_KERNEL_SUM_MS_PER_PASS={retile_sum}; movement_ratio={movement_ratio}.",
        f"COVERAGE=control={control['coverage_percent']}% ({control['inside_steady_main_rows']}/{control['expected_main_rows']}, remainder={control['remainder_row_count']}); retile={retile['coverage_percent']}% ({retile['inside_steady_main_rows']}/{retile['expected_main_rows']}, remainder={retile['remainder_row_count']}).",
        f"DIGEST=profiled_match={profiled_digest_match}; unprofiled_match={unprofiled_digest_match}; read_d={read_d}.",
        f"NUMERICAL_DELTA=profiled_changed={numerical['profiled'].get('changed_elements')}; profiled_max_abs={numerical['profiled'].get('max_abs_delta')}; unprofiled_changed={numerical['unprofiled'].get('changed_elements')}; unprofiled_max_abs={numerical['unprofiled'].get('max_abs_delta')}.",
        f"READS=a={read_a}; b={read_b}; c={read_c}; d={read_d}; primary_route={primary_route}.",
        "NO_SPEED_SENTENCE; Cloudy computes any speed statement. Fresh-clone proof is recorded separately.",
    ]
    (OUT / "terminal.md").write_text("\n".join(terminal) + "\n")
    print(
        json.dumps(
            {
                "status": status,
                "route": route_status,
                "control_workgroups": control_workgroups,
                "retile_workgroups": retile_workgroups,
                "control_kernel_sum_ms_per_pass": control_sum,
                "retile_kernel_sum_ms_per_pass": retile_sum,
                "coverage": {
                    label: item["coverage_percent"] for label, item in profiled.items()
                },
                "digest_match": digest_match,
                "runs_completed": runs_completed,
            },
            sort_keys=True,
        )
    )
    return 0 if gates_pass else 1


if __name__ == "__main__":
    sys.exit(main())
