#!/usr/bin/env python3
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
REPO = (
    Path(sys.argv[2]).resolve()
    if len(sys.argv) > 2
    else Path(__file__).resolve().parents[4]
)
PROMPT = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
WHEEL = "a88cdbbfe172c16a45470531e94c22ef"
PROFILER_MD5 = "132cb6a860aa84f0457251da97f6aa73"
EXPECTED_TOK_S = 9609.1
TOLERANCE = 0.05


def load(name):
    return json.loads((ROOT / "results" / name).read_text())


def trace_rows(arm):
    paths = sorted((ROOT / "traces" / arm).rglob("*_kernel_trace.csv"))
    if len(paths) != 1:
        raise RuntimeError(f"{arm}: expected one kernel trace, got {len(paths)}")
    with paths[0].open(errors="replace", newline="") as handle:
        return [
            row
            for row in csv.DictReader(handle)
            if row.get("Kind") == "KERNEL_DISPATCH"
        ]


def selected(rows, record):
    return sorted(
        (
            row
            for row in rows
            if record["start_ns"] <= int(row["Start_Timestamp"]) <= record["end_ns"]
        ),
        key=lambda row: int(row["Dispatch_Id"]),
    )


def duration_ms(row):
    return max(0, int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6


def grid(row):
    return "x".join(row["Grid_Size_" + axis] for axis in "XYZ")


def reference_shape(rows, index):
    row = rows[index]
    previous = next(
        (
            rows[j]
            for j in range(index - 1, -1, -1)
            if "quantize_mmq_q8_1" in rows[j]["Kernel_Name"]
        ),
        None,
    )
    if previous is None:
        raise RuntimeError("reference matrix row has no quantize predecessor")
    k = 8192 if previous["Grid_Size_Y"] == "16" else 3072
    n = {320: 5120, 1024: 16384, 192: 3072}.get(int(row["Grid_Size_Y"]))
    if n is None:
        raise RuntimeError(f"unmapped reference grid {grid(row)}")
    return n, 978, k


def ours_shape(line):
    match = re.search(r"M=(\d+) N=(\d+) K=(\d+)", line)
    if not match:
        raise RuntimeError(f"bad gemm-decide line: {line}")
    return tuple(map(int, match.groups()))


def ours_grid(shape):
    m, n, _ = shape
    return f"{((m + 63) // 64) * ((n + 63) // 64) * 128}x1x1"


def arm_rows(arm, records, reference):
    rows = trace_rows(arm)
    result = []
    for record in records:
        chosen = selected(rows, record)
        indexed_matrix = [
            (index, row)
            for index, row in enumerate(chosen)
            if "mul_mat_q" in row["Kernel_Name"]
            or row["Kernel_Name"].startswith("Cijk_")
        ]
        if reference:
            assigned = [
                (row, reference_shape(chosen, index)) for index, row in indexed_matrix
            ]
        else:
            lines = record.get("gemm_decide", [])
            if len(lines) != len(indexed_matrix):
                raise RuntimeError(
                    f"{arm} rep {record.get('rep')}: {len(indexed_matrix)} matrix rows vs {len(lines)} shape lines"
                )
            remaining = indexed_matrix.copy()
            assigned = []
            for line in lines:
                shape = ours_shape(line)
                match = next(
                    (item for item in remaining if grid(item[1]) == ours_grid(shape)),
                    None,
                )
                if match is None:
                    raise RuntimeError(
                        f"no trace row for shape {shape} grid {ours_grid(shape)}"
                    )
                remaining.remove(match)
                assigned.append((match[1], shape))
        for row, shape in assigned:
            result.append(
                {
                    "rep": record.get("index", record.get("rep")),
                    "shape": shape,
                    "grid": grid(row),
                    "lds": int(row["LDS_Block_Size"]),
                    "vgpr": int(row["VGPR_Count"]),
                    "duration_ms": duration_ms(row),
                    "gflop": 2 * shape[0] * shape[1] * shape[2] / 1e9,
                    "kernel_name": row["Kernel_Name"],
                }
            )
    return result


def main():
    gate = load("00-vehicle-gate.json")
    reference_result = load("01-reference-profiled.json")
    ours_result = load("02-ours-profiled.json")
    unprofiled = [load("03-ours-unprofiled-a.json"), load("04-ours-unprofiled-b.json")]
    errors = []
    if gate.get("status") != "PASS" or gate.get("prompt_n") != 978:
        errors.append("VEHICLE_GATE")
    if abs(gate.get("tok_s", 0) / EXPECTED_TOK_S - 1) > TOLERANCE:
        errors.append("ANCHOR_TOLERANCE")
    if (
        reference_result.get("prompt_sha256") != PROMPT
        or len(reference_result.get("records", [])) != 10
    ):
        errors.append("REFERENCE_RESULT")
    if ours_result.get("prompt_sha256") != PROMPT or not ours_result.get("complete"):
        errors.append("OURS_PROFILED_RESULT")
    for payload in [ours_result] + unprofiled:
        if (
            payload.get("wheel_so_md5") != WHEEL
            or payload.get("gguf_sha256")
            != "26188c6050d525376a88b04514c236c5e28a36730f1e936f2a00314212b7ba42"
        ):
            errors.append("STAMP")
        if payload.get("output_gate", {}).get("status") != "PASS":
            errors.append("OUTPUT_GATE")
    reference_records_available = [
        r
        for r in reference_result["records"]
        if not r.get("warmup") and r.get("prompt_n") == 978
    ]
    ours_records = [
        r for r in ours_result["reps"] if r.get("rep") != 0 and not r.get("error")
    ]
    if len(reference_records_available) != 9 or len(ours_records) != 4:
        errors.append("STEADY_COUNT")
    reference_records = reference_records_available[:4]
    reference_rows = arm_rows("01-reference-profiled", reference_records, True)
    ours_rows = arm_rows("02-ours-profiled", ours_records, False)
    by_arm_shape = {"reference": defaultdict(list), "ours": defaultdict(list)}
    for arm, rows in (("reference", reference_rows), ("ours", ours_rows)):
        for row in rows:
            by_arm_shape[arm][row["shape"]].append(row)
    shapes = sorted(set(by_arm_shape["reference"]) | set(by_arm_shape["ours"]))
    per_shape = []
    per_rep_output = []
    unmatched = []
    for shape in shapes:
        ref = by_arm_shape["reference"].get(shape, [])
        ours = by_arm_shape["ours"].get(shape, [])
        ref_reps = sorted({row["rep"] for row in ref})
        ours_reps = sorted({row["rep"] for row in ours})
        matched_ref = []
        matched_ours = []
        for rep in ref_reps:
            rows = [row for row in ref if row["rep"] == rep]
            count = (
                min(len(rows), len([row for row in ours if row["rep"] == rep]))
                if ours_reps
                else 0
            )
            matched_ref.extend(rows[:count])
            if len(rows) > count:
                unmatched.append(
                    {
                        "arm": "reference",
                        "rep": rep,
                        "shape": shape,
                        "excluded": len(rows) - count,
                    }
                )
        for rep in ours_reps:
            rows = [row for row in ours if row["rep"] == rep]
            count = (
                min(len(rows), len([row for row in ref if row["rep"] == rep]))
                if ref_reps
                else 0
            )
            matched_ours.extend(rows[:count])
            if len(rows) > count:
                unmatched.append(
                    {
                        "arm": "ours",
                        "rep": rep,
                        "shape": shape,
                        "excluded": len(rows) - count,
                    }
                )
        for arm, rows in (("reference", matched_ref), ("ours", matched_ours)):
            for row in rows:
                per_rep_output.append({"arm": arm, **row})
        if not matched_ref or not matched_ours:
            errors.append(f"UNMATCHED_SHAPE_{shape}")
            continue
        ref_ms = sum(row["duration_ms"] for row in matched_ref)
        our_ms = sum(row["duration_ms"] for row in matched_ours)
        ref_n = len(matched_ref) / len(ref_reps)
        our_n = len(matched_ours) / len(ours_reps)
        gflop = ref_n * shape[0] * shape[1] * shape[2] * 2 / 1e9
        ref_ms_pass = ref_ms / len(ref_reps)
        our_ms_pass = our_ms / len(ours_reps)
        ref_rate = gflop / ref_ms_pass
        our_rate = gflop / our_ms_pass
        per_shape.append(
            {
                "shape_M_N_K": shape,
                "reference_launches_per_pass": ref_n,
                "ours_launches_per_pass": our_n,
                "reference_grid": sorted({row["grid"] for row in matched_ref}),
                "ours_grid": sorted({row["grid"] for row in matched_ours}),
                "reference_lds": sorted({row["lds"] for row in matched_ref}),
                "ours_lds": sorted({row["lds"] for row in matched_ours}),
                "reference_vgpr": sorted({row["vgpr"] for row in matched_ref}),
                "ours_vgpr": sorted({row["vgpr"] for row in matched_ours}),
                "reference_duration_ms_pooled": ref_ms,
                "ours_duration_ms_pooled": our_ms,
                "reference_duration_ms_per_pass": ref_ms_pass,
                "ours_duration_ms_per_pass": our_ms_pass,
                "gflop_per_pass_from_shape": gflop,
                "reference_rate_tflops": ref_rate,
                "ours_rate_tflops": our_rate,
                "reference_over_ours_rate": ref_rate / our_rate,
            }
        )
    if not per_shape:
        raise RuntimeError("no matched shapes")
    total_gflop = sum(row["gflop_per_pass_from_shape"] for row in per_shape)
    ref_ms = sum(row["reference_duration_ms_per_pass"] for row in per_shape)
    our_ms = sum(row["ours_duration_ms_per_pass"] for row in per_shape)
    ref_rate = total_gflop / ref_ms
    our_rate = total_gflop / our_ms
    ratio = ref_rate / our_rate
    read = "a" if ratio >= 1.5 else "b" if ratio <= 1.2 else "c"
    traffic = {
        "packed_model_file_bytes": 4075960320,
        "banked_insert_bytes": 12715032576,
        "full_width_read_bytes_per_pass_formula": "banked_insert_bytes / 2",
        "full_width_read_bytes_per_pass": 12715032576 / 2,
        "full_width_weight_write_bytes_estimate": 8151920640,
        "write_formula": "2 * packed_model_file_bytes",
        "source": "evidence/p13-1218/r183-20261222/RULING-4260.md and analysis.json; values copied, not re-anchored",
    }
    analysis = {
        "status": "VALID" if not errors else "INSTRUMENT_FINDING",
        "errors": errors,
        "vehicle_gate": gate,
        "anchor": {
            "expected_tok_s": EXPECTED_TOK_S,
            "tolerance": TOLERANCE,
            "source": "evidence/p13-1218/r146-reference/attempt2/raw/anchor-form/result.json; copied, not re-stamped",
        },
        "method": "summed KERNEL_DISPATCH durations over steady windows; per-shape GFLOP=2*M*N*K; reference extra launches excluded by matched-prefix rule",
        "class_rate_basis": "sum of matched per-shape GFLOP divided by sum of matched per-shape durations; no average of per-shape rates",
        "reference_steady_windows_available": len(reference_records_available),
        "paired_steady_windows": len(reference_records),
        "ours_steady_windows": len(ours_records),
        "matched_class": {
            "gflop_per_pass": total_gflop,
            "reference_ms_per_pass": ref_ms,
            "ours_ms_per_pass": our_ms,
            "reference_rate_tflops": ref_rate,
            "ours_rate_tflops": our_rate,
            "reference_over_ours_rate": ratio,
        },
        "per_shape": per_shape,
        "unmatched_launches": unmatched,
        "pre_registered_read": {
            "read": read,
            "reference_over_ours": ratio,
            "target": {
                "a": "algorithm/tile choice inside the matrix call; priced in ms/pass",
                "b": "resident full-width copy traffic; byte arithmetic per pass",
                "c": "both priced; neither called; repeat ordered",
            }[read],
        },
        "traffic_arithmetic": traffic,
        "controls": {
            "single_pass_absolutes_used": False,
            "pooled_windows": True,
            "swiglu_class_claim": "NOT_MADE",
            "decode": "FROZEN",
            "build": "NOT_RUN",
        },
        "scope": {
            "candidate_build": "NOT_RUN",
            "pr_move": "NOT_RUN",
            "board_relabel": "NOT_RUN",
            "vllm": "UNTOUCHED",
        },
    }
    (ROOT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    (ROOT / "TRAFFIC-ARITHMETIC.json").write_text(
        json.dumps(traffic, indent=2, sort_keys=True) + "\n"
    )
    fields = [
        "arm",
        "rep",
        "shape_M_N_K",
        "grid",
        "lds",
        "vgpr",
        "duration_ms",
        "gflop",
    ]
    with (ROOT / "PER-REP-SHAPE.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in per_rep_output:
            writer.writerow(
                {
                    "arm": row["arm"],
                    "rep": row["rep"],
                    "shape_M_N_K": "x".join(map(str, row["shape"])),
                    "grid": row["grid"],
                    "lds": row["lds"],
                    "vgpr": row["vgpr"],
                    "duration_ms": row["duration_ms"],
                    "gflop": row["gflop"],
                }
            )
    fields = [
        "shape_M_N_K",
        "reference_grid",
        "ours_grid",
        "reference_lds",
        "ours_lds",
        "reference_vgpr",
        "ours_vgpr",
        "reference_launches_per_pass",
        "ours_launches_per_pass",
        "reference_duration_ms_per_pass",
        "ours_duration_ms_per_pass",
        "gflop_per_pass_from_shape",
        "reference_rate_tflops",
        "ours_rate_tflops",
        "reference_over_ours_rate",
    ]
    with (ROOT / "PER-SHAPE.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in per_shape:
            writer.writerow(
                {
                    key: (
                        json.dumps(row[key]) if isinstance(row[key], list) else row[key]
                    )
                    for key in fields
                }
            )
    lines = [
        f"STATUS={analysis['status']} READ={read.upper()} REFERENCE_OVER_OURS={ratio}",
        f"VEHICLE_GATE status={gate['status']} tok_s={gate['tok_s']} expected_tok_s={EXPECTED_TOK_S} tolerance={TOLERANCE}",
        f"ANCHOR source=evidence/p13-1218/r146-reference/attempt2/raw/anchor-form/result.json value={EXPECTED_TOK_S} tolerance={TOLERANCE} copied=true",
        f"PROFILER path=<MODELS>/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3 md5={PROFILER_MD5}",
        f"WHEEL md5={WHEEL} GGUF_SHA256=26188c6050d525376a88b04514c236c5e28a36730f1e936f2a00314212b7ba42 PROMPT_SHA256={PROMPT}",
        f"MATCHED_CLASS gflop_per_pass={total_gflop} reference_ms_per_pass={ref_ms} ours_ms_per_pass={our_ms} reference_rate_tflops={ref_rate} ours_rate_tflops={our_rate}",
    ]
    for row in per_shape:
        lines.append(
            "SHAPE M_N_K="
            + "x".join(map(str, row["shape_M_N_K"]))
            + f" reference_grid={row['reference_grid']} ours_grid={row['ours_grid']} reference_lds={row['reference_lds']} ours_lds={row['ours_lds']} reference_vgpr={row['reference_vgpr']} ours_vgpr={row['ours_vgpr']} reference_ms_per_pass={row['reference_duration_ms_per_pass']} ours_ms_per_pass={row['ours_duration_ms_per_pass']} gflop_per_pass={row['gflop_per_pass_from_shape']} reference_rate_tflops={row['reference_rate_tflops']} ours_rate_tflops={row['ours_rate_tflops']} ratio={row['reference_over_ours_rate']}"
        )
    lines += [
        f"UNMATCHED reference_extra_launches={sum(x['excluded'] for x in unmatched if x['arm'] == 'reference')} rule=matched-prefix-per-shape",
        f"TRAFFIC full_width_read_bytes_per_pass={traffic['full_width_read_bytes_per_pass']} formula=banked_insert_bytes/2 full_width_weight_write_bytes_estimate={traffic['full_width_weight_write_bytes_estimate']} formula=2*packed_model_file_bytes",
        f"READS a={'FIRED' if read == 'a' else 'NOT_FIRED'} b={'FIRED' if read == 'b' else 'NOT_FIRED'} c={'FIRED' if read == 'c' else 'NOT_FIRED'}",
        "NO SPEED SENTENCE; Cloudy computes. decode=FROZEN build=NOT_RUN PR=NOT_RUN BOARD_RELABEL=NOT_RUN",
    ]
    (ROOT / "terminal.md").write_text("\n".join(lines) + "\n")
    html = [
        '<!doctype html><html><head><meta charset="utf-8"><title>R184a same-instrument reference pricing</title></head><body>',
        "<h1>R184a same-instrument reference pricing</h1>",
        f"<p>Status: {analysis['status']}. Pre-registered read: {read.upper()}. Decode: FROZEN. Build: NOT_RUN.</p>",
        f"<p>Vehicle gate: {gate['status']}; actual {gate['tok_s']} tok/s against copied anchor {EXPECTED_TOK_S} tok/s at tolerance {TOLERANCE}.</p>",
        f"<p>Matched class: reference {ref_rate} TFLOP/s, ours {our_rate} TFLOP/s, ratio {ratio}. Durations are summed kernel durations over pooled steady windows.</p>",
        "<table><tr><th>Shape M/N/K</th><th>Reference grid</th><th>Ours grid</th><th>Reference LDS/VGPR</th><th>Ours LDS/VGPR</th><th>Reference ms/pass</th><th>Ours ms/pass</th><th>GFLOP/pass</th><th>Rate ratio</th></tr>",
    ]
    for row in per_shape:
        html.append(
            "<tr>"
            + "".join(
                f"<td>{value}</td>"
                for value in [
                    row["shape_M_N_K"],
                    row["reference_grid"],
                    row["ours_grid"],
                    f"{row['reference_lds']}/{row['reference_vgpr']}",
                    f"{row['ours_lds']}/{row['ours_vgpr']}",
                    row["reference_duration_ms_per_pass"],
                    row["ours_duration_ms_per_pass"],
                    row["gflop_per_pass_from_shape"],
                    row["reference_over_ours_rate"],
                ]
            )
            + "</tr>"
        )
    html += [
        "</table>",
        f"<p>Traffic arithmetic: full-width read {traffic['full_width_read_bytes_per_pass']} B/pass = banked insert bytes / 2; estimated full-width write {traffic['full_width_weight_write_bytes_estimate']} B = 2 * packed model bytes.</p>",
        "<p>No speed sentence; Cloudy computes.</p></body></html>",
    ]
    (ROOT / "report.html").write_text("".join(html) + "\n")
    return 0 if not errors else 2


if __name__ == "__main__":
    sys.exit(main())
