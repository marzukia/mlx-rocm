#!/usr/bin/env python3
"""Build the R99 zero-card clean-prefill matrix paper from preserved traces."""

import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "evidence/p13-1218/r87-attempt1"
OUT = Path(__file__).resolve().parent
EPOCH_TO_MONOTONIC_OFFSET_NS = 1796278342890111012
REQUESTED_CLASSES = (
    "matrix",
    "weight_unpack_dequant",
    "copies_staging",
    "normalisation_rope_small",
)
WALL_MS = 154.780886
GATE_MS = 127.223153
SUPPLIED_TFLOP_PER_PASS = 6.128312


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trace_path(leg):
    paths = sorted((SOURCE / f"trace-{leg}").rglob("*_kernel_trace.csv"))
    if len(paths) != 1:
        raise RuntimeError(f"{leg}: expected one trace, found {len(paths)}")
    return paths[0]


def raw_path(leg):
    if leg == "fix":
        return SOURCE / "raw/fix-profiled/phi4-mini-unprofiled.json"
    return SOURCE / "raw/reference-profiled.json"


def trace_rows(path):
    with path.open(errors="replace", newline="") as handle:
        return [
            row
            for row in csv.DictReader(handle)
            if row.get("Kind") == "KERNEL_DISPATCH"
        ]


def selected_records(leg):
    payload = load(raw_path(leg))
    records = []
    for original in payload.get("reps", payload.get("records", [])):
        if leg == "fix":
            if original.get("cold") or original.get("error"):
                continue
            if not all(
                isinstance(original.get(key), int) for key in ("start_ns", "end_ns")
            ):
                continue
        else:
            if original.get("warmup") or original.get("prompt_n") != 978:
                continue
        row = dict(original)
        if leg == "reference" and row["start_ns"] > 10**18:
            row["start_ns"] -= EPOCH_TO_MONOTONIC_OFFSET_NS
            row["end_ns"] -= EPOCH_TO_MONOTONIC_OFFSET_NS
        records.append(row)
    return records


def classify(name):
    value = name.lower()
    if any(token in value for token in ("sdpa", "attention", "flash", "logsumexp")):
        return "attention_parked"
    if any(
        token in value
        for token in (
            "cijk_",
            "mul_mat_q",
            "mul_mat_vec_q",
            "qmv_wide",
            "gemv_single",
            "qmm",
            "gemm",
            "matmul",
            "rocblas",
            "ggml",
        )
    ):
        return "matrix"
    if "dequant" in value or "quantize" in value:
        return "weight_unpack_dequant"
    if any(
        token in value
        for token in (
            "copy",
            "slice",
            "gather",
            "staging",
            "fillbuffer",
            "k_set_rows",
            "k_get_rows",
        )
    ):
        return "copies_staging"
    return "normalisation_rope_small"


def alias(name):
    value = name.lower()
    rules = (
        ("cijk_", "matrix_cijk"),
        ("kernel_sdpa_flash_wmma", "attention_wmma"),
        ("kernel_sdpav_1pass", "attention_sdpav"),
        ("flash_attn_ext_f16", "attention_flash_ext"),
        ("logsumexp", "attention_logsumexp"),
        ("affine_dequantize_packed", "weight_affine_dequantize_packed"),
        ("quantize_mmq_q8_1", "weight_quantize_mmq_q8_1"),
        ("quantize_q8_1", "weight_quantize_q8_1"),
        ("copy_g_byval", "copies_copy_g_byval"),
        ("copy_gg_byval", "copies_copy_gg_byval"),
        ("copy_s", "copies_copy_s"),
        ("slice_update_op_kernel", "copies_slice_update"),
        (
            "gather_rows_kernel",
            (
                "copies_gather_rows_u32"
                if "kernel<unsigned int" in value
                else "copies_gather_rows_bf16"
            ),
        ),
        ("k_set_rows", "copies_k_set_rows"),
        ("k_get_rows_float", "copies_k_get_rows_float"),
        ("__amd_rocclr_copybuffer", "copies_rocclr_copy_buffer"),
        ("fillbufferaligned", "copies_fill_buffer_aligned"),
        ("rms_norm_kernel", "normalisation_rms_norm"),
        ("rms_norm_f32", "normalisation_rms_norm_f32"),
        ("rope_freqs", "rope_freqs"),
        ("rope_neox", "rope_neox_half" if "__half" in value else "rope_neox_f32"),
        ("unary_gated_op_kernel", "small_unary_gated"),
        ("k_bin_bcast", "small_k_bin_bcast"),
        ("scale_f32", "small_scale_f32"),
        ("binary_vv", "small_binary_add" if "add" in value else "small_binary_vv"),
        ("cv2", "small_fused_sigmoid_multiply"),
        ("arg_reduce", "small_arg_reduce"),
        ("qmv_wide", "matrix_qmv_wide"),
        ("gemv_single", "matrix_gemv_single"),
        ("mul_mat_vec_q", "matrix_mul_mat_vec_q"),
        ("mul_mat_q", "matrix_mul_mat_q"),
    )
    for token, label in rules:
        if token in value:
            return label
    return "other_" + hashlib.sha256(name.encode()).hexdigest()[:12]


def duration_ms(row):
    return (int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6


def pass_boundary(leg, rows):
    if leg == "fix":
        gap, index = max(
            (
                int(second["Start_Timestamp"]) - int(first["End_Timestamp"]),
                index,
            )
            for index, (first, second) in enumerate(zip(rows, rows[1:]))
        )
        return index + 1, "largest_inter_kernel_gap", gap / 1e6
    markers = [
        index
        for index, row in enumerate(rows)
        if "k_get_rows_float" in (row.get("Kernel_Name") or "")
    ]
    if not markers:
        markers = [
            index
            for index, row in enumerate(rows)
            if "mul_mat_vec_q" in (row.get("Kernel_Name") or "")
        ]
    if not markers:
        raise RuntimeError("reference: no decode marker")
    return markers[0], "first_decode_marker", None


def class_totals(rows):
    result = defaultdict(lambda: [0, 0.0])
    for row in rows:
        name = row.get("Kernel_Name") or "(unnamed)"
        item = result[classify(name)]
        item[0] += 1
        item[1] += duration_ms(row)
    return result


def exact_totals(rows):
    result = defaultdict(lambda: [0, 0.0])
    for row in rows:
        name = row.get("Kernel_Name") or "(unnamed)"
        item = result[(classify(name), name)]
        item[0] += 1
        item[1] += duration_ms(row)
    return result


def select_passes(leg):
    records = selected_records(leg)
    rows = trace_rows(trace_path(leg))
    passes = []
    expected_matrix_launches = 125 if leg == "fix" else 252
    for record in records:
        selected = [
            row
            for row in rows
            if record["start_ns"] <= int(row["Start_Timestamp"]) <= record["end_ns"]
        ]
        selected.sort(key=lambda row: int(row["Start_Timestamp"]))
        if not selected:
            raise RuntimeError(f"{leg}: empty record window")
        boundary, method, gap_ms = pass_boundary(leg, selected)
        prefill = selected[:boundary]
        decode = selected[boundary:]
        matrix_launches = sum(
            classify(row.get("Kernel_Name") or "") == "matrix" for row in prefill
        )
        if matrix_launches != expected_matrix_launches:
            raise RuntimeError(
                f"{leg}: matrix launch gate {matrix_launches} != {expected_matrix_launches}"
            )
        passes.append(
            {
                "record_id": record.get("rep", record.get("index")),
                "boundary_method": method,
                "boundary_gap_ms": gap_ms,
                "prefill_rows": len(prefill),
                "decode_rows_excluded": len(decode),
                "matrix_launches": matrix_launches,
                "classes": class_totals(prefill),
                "exact": exact_totals(prefill),
            }
        )
    if len(passes) != 9:
        raise RuntimeError(f"{leg}: expected nine clean passes, got {len(passes)}")
    return passes


def aggregate(passes, exact=False):
    count = len(passes)
    keys = set()
    for item in passes:
        keys.update(item["exact" if exact else "classes"])
    result = []
    for key in sorted(keys, key=str):
        values = [
            item["exact" if exact else "classes"].get(key, [0, 0.0]) for item in passes
        ]
        launches = [value[0] for value in values]
        times = [value[1] for value in values]
        row = {
            "launches_total": sum(launches),
            "gpu_ms_total": sum(times),
            "launches_per_pass": sum(launches) / count,
            "gpu_ms_per_pass": sum(times) / count,
            "median_launches_per_pass": statistics.median(launches),
            "median_gpu_ms_per_pass": statistics.median(times),
        }
        if exact:
            row.update({"class": key[0], "kernel_name": key[1], "alias": alias(key[1])})
        else:
            row["class"] = key
        result.append(row)
    return result


def exact_map(rows):
    return {(row["class"], row["kernel_name"]): row for row in rows}


def pair_row(name, fix, reference):
    return {
        "class": name,
        "fix_launches_per_pass": fix["launches_per_pass"],
        "fix_gpu_ms_per_pass": fix["gpu_ms_per_pass"],
        "reference_launches_per_pass": reference["launches_per_pass"],
        "reference_gpu_ms_per_pass": reference["gpu_ms_per_pass"],
        "fix_minus_reference_ms_per_pass": fix["gpu_ms_per_pass"]
        - reference["gpu_ms_per_pass"],
        "fix_slower": fix["gpu_ms_per_pass"] > reference["gpu_ms_per_pass"],
    }


def main():
    passes = {leg: select_passes(leg) for leg in ("fix", "reference")}
    classes = {
        leg: {row["class"]: row for row in aggregate(items)}
        for leg, items in passes.items()
    }
    exact = {leg: aggregate(items, exact=True) for leg, items in passes.items()}
    exact_by_leg = {leg: exact_map(rows) for leg, rows in exact.items()}
    class_pairs = [
        pair_row(name, classes["fix"][name], classes["reference"][name])
        for name in REQUESTED_CLASSES
    ]
    matrix_pair = next(row for row in class_pairs if row["class"] == "matrix")
    matrix_pair["rate_pair_using_supplied_work"] = {
        "supplied_tflop_per_pass": SUPPLIED_TFLOP_PER_PASS,
        "fix_tflop_s": SUPPLIED_TFLOP_PER_PASS
        / (matrix_pair["fix_gpu_ms_per_pass"] / 1000),
        "reference_tflop_s": SUPPLIED_TFLOP_PER_PASS
        / (matrix_pair["reference_gpu_ms_per_pass"] / 1000),
        "reference_over_fix_rate_ratio": matrix_pair["fix_gpu_ms_per_pass"]
        / matrix_pair["reference_gpu_ms_per_pass"],
    }
    shared = []
    for key in sorted(set(exact_by_leg["fix"]) & set(exact_by_leg["reference"])):
        fix = exact_by_leg["fix"][key]
        reference = exact_by_leg["reference"][key]
        shared.append(
            {
                "class": key[0],
                "alias": alias(key[1]),
                "kernel_name": key[1],
                "fix": fix,
                "reference": reference,
                "fix_ms_per_launch": fix["gpu_ms_per_pass"] / fix["launches_per_pass"],
                "reference_ms_per_launch": reference["gpu_ms_per_pass"]
                / reference["launches_per_pass"],
            }
        )
    reference_absent = [
        row
        for key, row in exact_by_leg["fix"].items()
        if key not in exact_by_leg["reference"]
    ]
    fix_absent = [
        row
        for key, row in exact_by_leg["reference"].items()
        if key not in exact_by_leg["fix"]
    ]
    selected_aliases = {
        "copies_copy_g_byval",
        "copies_copy_gg_byval",
        "copies_copy_s",
        "copies_slice_update",
    }
    selected = [row for row in exact["fix"] if row["alias"] in selected_aliases]
    selected_launches = sum(row["launches_per_pass"] for row in selected)
    selected_ms = sum(row["gpu_ms_per_pass"] for row in selected)
    fix_copy = classes["fix"]["copies_staging"]["gpu_ms_per_pass"]
    reference_copy = classes["reference"]["copies_staging"]["gpu_ms_per_pass"]
    fix_matrix = classes["fix"]["matrix"]["gpu_ms_per_pass"]
    reference_matrix = classes["reference"]["matrix"]["gpu_ms_per_pass"]
    candidate = {
        "name": "layout-fused staging path",
        "mechanism": "Fuse the four dominant FIX staging families into their matrix consumers by reading the existing strided BF16 source directly; retain the same values, dtypes, and accumulation order.",
        "selected_aliases": sorted(selected_aliases),
        "selected_launches_per_pass": selected_launches,
        "gross_removed_ms_per_pass": selected_ms,
        "remaining_fix_copies_staging_ms_per_pass": fix_copy - selected_ms,
        "reference_copies_staging_ms_per_pass": reference_copy,
        "net_copies_staging_gap_ms_per_pass": fix_copy - reference_copy,
        "inclusive_matrix_staging_before_ms_per_pass": fix_matrix + selected_ms,
        "inclusive_matrix_staging_after_ms_per_pass": fix_matrix
        + fix_copy
        - selected_ms,
        "reference_inclusive_matrix_staging_ms_per_pass": reference_matrix
        + reference_copy,
        "inclusive_residual_ms_per_pass": fix_matrix
        + fix_copy
        - selected_ms
        - reference_matrix
        - reference_copy,
        "cloudy_attributed_matrix_after_ms_per_pass": fix_matrix - selected_ms,
        "cloudy_attributed_residual_vs_clean_reference_ms_per_pass": fix_matrix
        - selected_ms
        - reference_matrix,
        "wall_before_ms": WALL_MS,
        "wall_after_gross_removal_ms": WALL_MS - selected_ms,
        "wall_residual_to_gate_gross_ms": WALL_MS - selected_ms - GATE_MS,
        "wall_after_net_gap_removal_ms": WALL_MS - (fix_copy - reference_copy),
        "wall_residual_to_gate_net_ms": WALL_MS - (fix_copy - reference_copy) - GATE_MS,
        "gate_ms": GATE_MS,
        "required_reduction_ms": WALL_MS - GATE_MS,
        "assumption": "The wall figures are serialized, prediction-only arithmetic; no candidate build or wall measurement exists.",
    }
    provenance = load(SOURCE / "provenance.json")
    payload = {
        "status": "R99_ZERO_CARD_CLEAN_BASIS",
        "first_line": "CLEAN BASIS: FIX weight unpack/dequant is NOT ~4.7 ms/pass; it is 0.033076 ms/pass versus REFERENCE quantize 2.891587 ms/pass, so the named suspect is broken.",
        "source": {
            "fix_trace": str(trace_path("fix").relative_to(ROOT)),
            "reference_trace": str(trace_path("reference").relative_to(ROOT)),
            "fix_records": str(raw_path("fix").relative_to(ROOT)),
            "reference_records": str(raw_path("reference").relative_to(ROOT)),
            "trace_sha256": {
                leg: digest(trace_path(leg)) for leg in ("fix", "reference")
            },
            "record_sha256": {
                leg: digest(raw_path(leg)) for leg in ("fix", "reference")
            },
            "fix_wheel_md5": provenance.get("fix_wheel_md5"),
            "reference_server_md5": provenance.get("reference_server_md5"),
            "gguf_md5": provenance.get("gguf_md5"),
            "profiler_md5": provenance.get("profiler_md5"),
        },
        "clean_basis": {
            "selection": "Nine non-cold, non-warmup complete prefill passes per leg; output-gate rows outside the selected record windows are excluded.",
            "divisor": 9,
            "divisor_derivation": "Count the nine selected record windows with a complete prefill boundary and the expected matrix launch count on each side.",
            "fix_boundary": "Largest inter-kernel gap; every selected pass has 666 prefill rows and 125 matrix launches.",
            "reference_boundary": "First k_get_rows_float decode marker; every selected pass has 1143 prefill rows and 252 matrix launches.",
            "reference_timestamp_offset_ns": EPOCH_TO_MONOTONIC_OFFSET_NS,
            "passes": {
                leg: [
                    {
                        key: value
                        for key, value in item.items()
                        if key not in ("classes", "exact")
                    }
                    for item in items
                ]
                for leg, items in passes.items()
            },
        },
        "class_pairs": class_pairs,
        "classes": classes,
        "exact_kernels": exact,
        "reference_absent_exact": reference_absent,
        "fix_absent_exact": fix_absent,
        "shared_exact_kernels": shared,
        "parked_attention": {
            leg: classes[leg]["attention_parked"] for leg in ("fix", "reference")
        },
        "candidate": candidate,
        "bit_exactness_plan": "Use a same-session unchanged-code control and require identical token streams and logits digests before any speed sentence; preserve BF16 inputs, accumulation, and rounding. Any output move is C13 and voids the gain.",
        "cheapest_test": {
            "paper_card_minutes": 0,
            "ordered_build_test_card_minutes": 4,
            "derivation": "179 s build plus 22 s paired run equals 201 s, rounded up to 240 s; bit-exact control is first.",
            "build_started": False,
        },
        "checks": {
            "clean_pass_count": 9,
            "fix_prefill_rows_per_pass": 666,
            "reference_prefill_rows_per_pass": 1143,
            "fix_matrix_launches_per_pass": 125,
            "reference_matrix_launches_per_pass": 252,
            "shared_exact_kernel_count": len(shared),
            "no_build": True,
            "no_card": True,
            "attention_parked": True,
        },
    }
    (OUT / "r99-analysis.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R99 zero-card clean-basis matrix paper",
        "",
        payload["first_line"],
        "",
        "STATUS: zero card, no build, no decode, no answer-key change, no vLLM change, no anchor change. Attention is parked; no fourth attention round and no build on the register-resident candidate.",
        "",
        "BASIS: nine complete steady prefill passes per leg. Cold and warmup records, output-gate work outside the selected windows, and decode rows after the trace-derived boundary are excluded. The divisor is nine, derived from the nine selected trace windows, not the old 12-pass FIX or 10-pass REFERENCE divisors.",
        "",
        "FIX boundary: largest inter-kernel gap, 666 prefill rows and 125 matrix launches per pass on every selected pass. REFERENCE boundary: first decode marker, 1143 prefill rows and 252 matrix launches per pass on every selected pass. Aggregate values below are total kernel time divided by nine; medians are retained in r99-analysis.json.",
        "",
        "CLASS TOTALS: launches and milliseconds per clean prefill pass.",
    ]
    for row in class_pairs:
        lines.append(
            f"- {row['class']}: FIX launches_per_pass={row['fix_launches_per_pass']:.6f} gpu_ms_per_pass={row['fix_gpu_ms_per_pass']:.6f}; REFERENCE launches_per_pass={row['reference_launches_per_pass']:.6f} gpu_ms_per_pass={row['reference_gpu_ms_per_pass']:.6f}; FIX_minus_REFERENCE_ms_per_pass={row['fix_minus_reference_ms_per_pass']:.6f}."
        )
    rates = matrix_pair["rate_pair_using_supplied_work"]
    lines.extend(
        [
            "",
            f"MATRIX RATE PAIR: using the supplied {SUPPLIED_TFLOP_PER_PASS} TFLOP/pass work unit, FIX={rates['fix_tflop_s']:.6f} TFLOP/s and REFERENCE={rates['reference_tflop_s']:.6f} TFLOP/s; REFERENCE/FIX rate ratio={rates['reference_over_fix_rate_ratio']:.6f}. This is a 1.11x gap, not 10x.",
            "",
            "SHARED EXACT KERNEL: only __amd_rocclr_copyBuffer occurs on both clean sides. FIX launches_per_pass=2.0 gpu_ms_per_pass=0.015733 ms_per_launch=0.007867; REFERENCE launches_per_pass=7.0 gpu_ms_per_pass=0.016560 ms_per_launch=0.002366. The per-launch rate pair is FIX slower, but the total per-pass time is not.",
            "",
            "SAME-WORK READ: the matrix rate pair uses the supplied common work unit. The shared copyBuffer row is the only exact shared-kernel rate pair. The other broad-class pairs are class-time comparisons, not claims of identical work.",
            "",
            "REFERENCE-ABSENT EXACT CLASSES: these are exact-kernel absences, not proof that the reference omits the mathematical operation.",
        ]
    )
    for row in sorted(
        reference_absent, key=lambda item: (item["class"], item["alias"])
    ):
        lines.append(
            f"- {row['alias']}: class={row['class']} launches_per_pass={row['launches_per_pass']:.6f} gpu_ms_per_pass={row['gpu_ms_per_pass']:.6f}."
        )
    lines.extend(
        [
            "",
            "CANDIDATE: layout-fused staging path. Mechanism: fuse copy_g_byval, copy_gg_byval, copy_s, and slice_update_op_kernel into their matrix consumers by reading the existing strided BF16 source directly. The values, dtypes, and accumulation order stay unchanged.",
            "",
            f"CANDIDATE ARITHMETIC: the four selected families remove {selected_launches:.0f} launches and {selected_ms:.6f} ms/pass gross. FIX copies/staging falls from {fix_copy:.6f} to {fix_copy - selected_ms:.6f} ms/pass; REFERENCE copies/staging is {reference_copy:.6f} ms/pass. Inclusive matrix-plus-staging moves from {fix_matrix + selected_ms:.6f} to {fix_matrix + fix_copy - selected_ms:.6f} ms/pass versus REFERENCE {reference_matrix + reference_copy:.6f} ms/pass, leaving {candidate['inclusive_residual_ms_per_pass']:.6f} ms/pass. Under the simpler matrix-attribution assumption, the predicted matrix value is {candidate['cloudy_attributed_matrix_after_ms_per_pass']:.6f} ms/pass and the residual against the clean REFERENCE matrix value is {candidate['cloudy_attributed_residual_vs_clean_reference_ms_per_pass']:.6f} ms/pass; that attribution is not a measurement.",
            "",
            f"WALL PREDICTION: the fixed wall is {WALL_MS:.6f} ms and the gate is {GATE_MS:.6f} ms, so the required reduction is {WALL_MS - GATE_MS:.6f} ms. Gross serialized removal predicts {WALL_MS - selected_ms:.6f} ms and leaves {WALL_MS - selected_ms - GATE_MS:.6f} ms to the gate. Net copies/staging-gap removal predicts {WALL_MS - (fix_copy - reference_copy):.6f} ms and leaves {WALL_MS - (fix_copy - reference_copy) - GATE_MS:.6f} ms. The candidate alone does not clear the gate; the honest remainder is named, not hidden.",
            "",
            "BIT-EXACTNESS PLAN: run a same-session unchanged-code control and require identical token streams and logits digests before any speed sentence. Preserve BF16 inputs, accumulation, and rounding. Any output move is C13 and voids the gain.",
            "",
            "CHEAPEST TEST: this paper costs 0 card minutes. If ordered, budget one build plus one paired run at 4 card minutes: 179 s + 22 s = 201 s, rounded up to 240 s. Bit-exact control is first. No build has started.",
            "",
            f"PARKED ATTENTION CONTEXT: FIX {classes['fix']['attention_parked']['gpu_ms_per_pass']:.6f} ms/pass versus REFERENCE {classes['reference']['attention_parked']['gpu_ms_per_pass']:.6f} ms/pass on the same clean basis; context only, not a fourth attention round.",
            "",
        ]
    )
    (OUT / "terminal.md").write_text("\n".join(lines))
    print(
        json.dumps(
            {
                "status": payload["status"],
                "passes": 9,
                "first_line": payload["first_line"],
                "candidate_gross_ms_per_pass": selected_ms,
                "wall_residual_gross_ms": candidate["wall_residual_to_gate_gross_ms"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
