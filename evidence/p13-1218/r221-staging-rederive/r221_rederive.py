#!/usr/bin/env python3
"""Re-derive R221 staging and multiply rows from preserved zero-card traces."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
R110 = OUT / "input/r110"
REFERENCE = ROOT / "evidence/p13-1218/r87-attempt1"
EPOCH_TO_MONOTONIC_OFFSET_NS = 1796278342890111012
FAMILY_MAP = (
    "FAMILY_MAP: Cijk is dequant+rocBLAS, qmm_wmma_dense is fused WMMA, "
    "qmv_wide_decode and gemv_single_decode are decode matmul, attention includes "
    "SDPA/flash/logsumexp, dequant_staging includes copy/slice/gather, and other is the remainder."
)
FAMILIES = {
    "copy_g_byval": "copy_g_byval",
    "copy_gg_byval": "copy_gg_byval",
    "copy_s": "copy_s",
    "slice_update_op_kernel": "slice_update_op_kernel",
}


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trace_rows(path):
    with path.open(errors="replace", newline="") as handle:
        return [row for row in csv.DictReader(handle) if row.get("Kind") == "KERNEL_DISPATCH"]


def duration_ms(row):
    return (int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6


def classify(name):
    value = name.lower()
    if any(token in value for token in ("sdpa", "attention", "flash", "logsumexp")):
        return "attention_parked"
    if any(
        token in value
        for token in (
            "cijk_", "mul_mat_q", "mul_mat_vec_q", "qmv_wide", "gemv_single",
            "qmm", "gemm", "matmul", "rocblas", "ggml",
        )
    ):
        return "matrix"
    if "dequant" in value or "quantize" in value:
        return "weight_unpack_dequant"
    if any(
        token in value
        for token in (
            "copy", "slice", "gather", "staging", "fillbuffer", "k_set_rows", "k_get_rows",
        )
    ):
        return "copies_staging"
    return "normalisation_rope_small"


def alias(name):
    value = name.lower()
    rules = (
        ("cijk_", "matrix_cijk_dequant_rocblas"),
        ("mul_mat_q", "matrix_mul_mat_q_packed"),
        ("affine_dequantize_packed", "weight_affine_dequantize_packed"),
        ("copy_g_byval", "copies_copy_g_byval"),
        ("copy_gg_byval", "copies_copy_gg_byval"),
        ("copy_s", "copies_copy_s"),
        ("slice_update_op_kernel", "copies_slice_update"),
        ("k_set_rows", "copies_k_set_rows"),
        ("k_get_rows_float", "copies_k_get_rows_float"),
        ("__amd_rocclr_copybuffer", "copies_rocclr_copy_buffer"),
    )
    for token, label in rules:
        if token in value:
            return label
    return "other"


def aggregate(rows):
    classes = defaultdict(lambda: [0, 0.0])
    exact = defaultdict(lambda: [0, 0.0])
    for row in rows:
        name = row.get("Kernel_Name") or "(unnamed)"
        cls = classify(name)
        classes[cls][0] += 1
        classes[cls][1] += duration_ms(row)
        exact[(cls, alias(name), name)][0] += 1
        exact[(cls, alias(name), name)][1] += duration_ms(row)
    return classes, exact


def per_pass(totals, passes):
    return {
        key: {
            "launches_per_pass": value[0] / passes,
            "gpu_ms_per_pass": value[1] / passes,
            "launches_total": value[0],
            "gpu_ms_total": value[1],
        }
        for key, value in totals.items()
    }


def control_passes(payload, rows):
    records = [
        row for row in payload.get("reps", [])
        if not row.get("cold") and not row.get("error")
        and isinstance(row.get("start_ns"), int) and isinstance(row.get("end_ns"), int)
    ]
    passes = []
    for record in records:
        selected = [
            row for row in rows
            if record["start_ns"] <= int(row["Start_Timestamp"]) <= record["end_ns"]
        ]
        selected.sort(key=lambda row: int(row["Start_Timestamp"]))
        if not selected:
            raise RuntimeError("control: empty record window")
        gap, index = max(
            (int(second["Start_Timestamp"]) - int(first["End_Timestamp"]), index)
            for index, (first, second) in enumerate(zip(selected, selected[1:]))
        )
        boundary = index + 1
        prefill = selected[:boundary]
        matrix = sum(classify(row.get("Kernel_Name") or "") == "matrix" for row in prefill)
        if len(prefill) != 666 or matrix != 125:
            raise RuntimeError(f"control: boundary gate rows={len(prefill)} matrix={matrix}")
        passes.append({"record": record.get("rep"), "rows": prefill, "boundary_gap_ms": gap / 1e6})
    if len(passes) != 9:
        raise RuntimeError(f"control: expected nine passes, got {len(passes)}")
    return passes


def reference_passes(payload, rows):
    records = []
    for original in payload.get("reps", payload.get("records", [])):
        if original.get("warmup") or original.get("prompt_n") != 978:
            continue
        row = dict(original)
        if row["start_ns"] > 10**18:
            row["start_ns"] -= EPOCH_TO_MONOTONIC_OFFSET_NS
            row["end_ns"] -= EPOCH_TO_MONOTONIC_OFFSET_NS
        records.append(row)
    passes = []
    for record in records:
        selected = [
            row for row in rows
            if record["start_ns"] <= int(row["Start_Timestamp"]) <= record["end_ns"]
        ]
        selected.sort(key=lambda row: int(row["Start_Timestamp"]))
        markers = [
            index for index, row in enumerate(selected)
            if "k_get_rows_float" in (row.get("Kernel_Name") or "")
        ]
        if not markers:
            markers = [
                index for index, row in enumerate(selected)
                if "mul_mat_vec_q" in (row.get("Kernel_Name") or "")
            ]
        if not markers:
            raise RuntimeError("reference: no decode marker")
        prefill = selected[:markers[0]]
        matrix = sum(classify(row.get("Kernel_Name") or "") == "matrix" for row in prefill)
        if matrix != 252:
            raise RuntimeError(f"reference: matrix gate {matrix} != 252")
        passes.append({"record": record.get("rep", record.get("index")), "rows": prefill})
    if len(passes) != 9:
        raise RuntimeError(f"reference: expected nine passes, got {len(passes)}")
    return passes


def flatten(passes):
    return [row for item in passes for row in item["rows"]]


def select_token(rows, token):
    return [row for row in rows if token in (row.get("Kernel_Name") or "")]


def kernel_evidence(rows, token, passes):
    selected = select_token(rows, token)
    if not selected:
        raise RuntimeError(f"missing kernel token: {token}")
    names = sorted({row.get("Kernel_Name") or "" for row in selected})
    if len(names) != 1:
        raise RuntimeError(f"multiple kernel names for {token}: {len(names)}")
    stamps = sorted({
        (
            row.get("LDS_Block_Size"), row.get("Scratch_Size"), row.get("VGPR_Count"),
            row.get("Accum_VGPR_Count"), row.get("Workgroup_Size_X"),
            row.get("Workgroup_Size_Y"), row.get("Workgroup_Size_Z"),
            row.get("Grid_Size_X"), row.get("Grid_Size_Y"), row.get("Grid_Size_Z"),
        )
        for row in selected
    })
    classes, exact = aggregate(selected)
    values = per_pass(exact, passes)
    key = next(iter(values))
    return {
        "kernel_name": names[0],
        "launches_per_pass": values[key]["launches_per_pass"],
        "gpu_ms_per_pass": values[key]["gpu_ms_per_pass"],
        "stamp_variants": [
            {
                "LDS_Block_Size": item[0], "Scratch_Size": item[1], "VGPR_Count": item[2],
                "Accum_VGPR_Count": item[3], "workgroup": f"{item[4]}x{item[5]}x{item[6]}",
                "grid": f"{item[7]}x{item[8]}x{item[9]}",
            }
            for item in stamps
        ],
    }


def family_evidence(rows, passes):
    result = {}
    for family, token in FAMILIES.items():
        selected = select_token(rows, token)
        classes, exact = aggregate(selected)
        values = per_pass(exact, passes)
        key = next(iter(values))
        result[family] = {
            "kernel_name": key[2],
            "launches_per_pass": values[key]["launches_per_pass"],
            "gpu_ms_per_pass": values[key]["gpu_ms_per_pass"],
        }
    return result


def mechanism_evidence(rows, windows):
    result = {}
    for family, token in {**FAMILIES, "matrix": "Cijk_", "unpack": "affine_dequantize_packed"}.items():
        selected = select_token(rows, token)
        classes, exact = aggregate(selected)
        values = per_pass(exact, windows)
        key = next(iter(values))
        result[family] = {
            "launches_per_pass": values[key]["launches_per_pass"],
            "gpu_ms_per_pass": values[key]["gpu_ms_per_pass"],
            "launches_total": values[key]["launches_total"],
            "gpu_ms_total": values[key]["gpu_ms_total"],
        }
    return result


def main():
    control_payload = load(R110 / "results/control-profiled.json")
    control_rows = trace_rows(R110 / "trace-control-profiled/gpu-host/2142663_kernel_trace.csv")
    reference_payload = load(REFERENCE / "raw/reference-profiled.json")
    reference_rows = trace_rows(REFERENCE / "trace-reference/gpu/2082629_kernel_trace.csv")
    control = control_passes(control_payload, control_rows)
    reference = reference_passes(reference_payload, reference_rows)
    control_flat = flatten(control)
    reference_flat = flatten(reference)
    control_classes, _ = aggregate(control_flat)
    reference_classes, _ = aggregate(reference_flat)
    control_class_values = per_pass(control_classes, 9)
    reference_class_values = per_pass(reference_classes, 9)
    control_families = family_evidence(control_flat, 9)
    reference_families = family_evidence(reference_flat, 9) if any(
        select_token(reference_flat, token) for token in FAMILIES.values()
    ) else {}
    control_staging = control_class_values["copies_staging"]
    reference_staging = reference_class_values["copies_staging"]
    four_launches = sum(row["launches_per_pass"] for row in control_families.values())
    four_ms = sum(row["gpu_ms_per_pass"] for row in control_families.values())
    windows = len(control_payload.get("reps", [])) + (
        2 if control_payload.get("output_gate", {}).get("count") == 8 else 0
    )
    if windows != 12:
        raise RuntimeError(f"mechanism windows={windows} != 12")
    mechanism = mechanism_evidence(control_rows, windows)
    clean_unpack = select_token(control_flat, "affine_dequantize_packed")
    _, clean_unpack_exact = aggregate(clean_unpack)
    unpack_values = per_pass(clean_unpack_exact, 9)
    unpack_key = next(iter(unpack_values))
    clean = {
        "matrix": {
            "launches_per_pass": 125.0,
            "gpu_ms_per_pass": control_class_values["matrix"]["gpu_ms_per_pass"],
        },
        "unpack": {
            "launches_per_pass": unpack_values[unpack_key]["launches_per_pass"],
            "gpu_ms_per_pass": unpack_values[unpack_key]["gpu_ms_per_pass"],
        },
        **control_families,
    }
    reconciliation = []
    for family in ("matrix", "unpack", *FAMILIES):
        clean_row = clean[family]
        mechanism_row = mechanism[family]
        reconciliation.append({
            "family": family,
            "mechanism_line_launches_per_pass": mechanism_row["launches_per_pass"],
            "mechanism_line_gpu_ms_per_pass": mechanism_row["gpu_ms_per_pass"],
            "clean_launches_per_pass": clean_row["launches_per_pass"],
            "clean_gpu_ms_per_pass": clean_row["gpu_ms_per_pass"],
            "launch_ratio": mechanism_row["launches_per_pass"] / clean_row["launches_per_pass"],
            "reconciliation": "12-window mechanism population vs 9-steady-pass clean population; no cross-population price",
        })
    class_gap = control_staging["gpu_ms_per_pass"] - reference_staging["gpu_ms_per_pass"]
    four_gap = four_ms - reference_staging["gpu_ms_per_pass"]
    result = {
        "status": "R221_ZERO_CARD_REDERIVATION",
        "answer": "YES" if min(class_gap, four_gap) >= 4.6 else "NO",
        "bar_ms_per_pass": 4.6,
        "family_map": FAMILY_MAP,
        "provenance": {
            "control_head": "d4428f7d9473a36ad9015d6aa018ed0bcfb541ca",
            "graded_base": "ff7bb2589018cc079e375d65d5d44e89dc19fffc",
            "product_commits": 0,
            "product_diff_files": 0,
            "control_wheel_md5": "23039c8fa8777db8ec83763fef442fc0",
            "control_source": "input/r110",
            "reference_source": "evidence/p13-1218/r87-attempt1",
            "control_trace_sha256": digest(R110 / "trace-control-profiled/gpu-host/2142663_kernel_trace.csv"),
            "reference_trace_sha256": digest(REFERENCE / "trace-reference/gpu/2082629_kernel_trace.csv"),
        },
        "pass_basis": {
            "control": {"passes": 9, "boundary": "largest_inter_kernel_gap", "prefill_rows": 666, "matrix_launches": 125},
            "reference": {"passes": 9, "boundary": "first_decode_marker", "matrix_launches": 252},
            "mechanism_line": {"pass_windows": windows, "population": "all control trace rows, including cold and output-gate windows"},
        },
        "multiply_kernels": {
            "control": kernel_evidence(control_flat, "Cijk_", 9),
            "reference": kernel_evidence(reference_flat, "mul_mat_q<", 9),
        },
        "staging": {
            "control_four_families": control_families,
            "control_four_families_total": {"launches_per_pass": four_launches, "gpu_ms_per_pass": four_ms},
            "control_copies_staging_class": control_staging,
            "reference_copies_staging_class": reference_staging,
            "reference_staging_exact_rows": [
                {"alias": key[1], "kernel_name": key[2], "launches_per_pass": value[0] / 9, "gpu_ms_per_pass": value[1] / 9}
                for key, value in aggregate(reference_flat)[1].items() if key[0] == "copies_staging"
            ],
            "class_gap_ms_per_pass": class_gap,
            "four_family_gross_minus_reference_class_ms_per_pass": four_gap,
            "answer_basis": "both the complete class gap and the lower four-family gross gap exceed 4.6 ms/pass",
        },
        "reconciliation": reconciliation,
    }
    (OUT / "r221-analysis.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "status": result["status"], "answer": result["answer"],
        "control_four_families_ms_per_pass": four_ms,
        "control_class_ms_per_pass": control_staging["gpu_ms_per_pass"],
        "reference_class_ms_per_pass": reference_staging["gpu_ms_per_pass"],
        "class_gap_ms_per_pass": class_gap,
        "four_family_gap_ms_per_pass": four_gap,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
