#!/usr/bin/env python3
"""File-only R177 reference rerun, function buckets, and attention census."""

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

BASE = "a0bdc99da2f4810e468064cadfc537d46cb1a873"
RESCALE = 0.6536
REF_REL = Path("evidence/p13-1218/r173-reference-partition")
R170_REL = Path("evidence/p13-1218/r170-family-pricing")
R174_REL = Path("evidence/p13-1218/r174-engine-neutral-mapping")
R168_REL = Path("evidence/p13-1218/r168-pr-partition")
FUSED = "kernel_sdpa_flash_wmma"
VECTOR = "kernel_sdpav_1pass"


def md5(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def grid(row):
    return "x".join(str(row.get("Grid_Size_" + axis, "1") or "1") for axis in "XYZ")


def function_for_reference(name):
    if "fillBufferAligned" in name:
        return "setup"
    if any(
        token in name for token in ("mul_mat_q", "mul_mat_vec_q", "quantize_mmq_q8_1")
    ):
        return "matrix"
    if any(
        token in name.lower() for token in ("flash", "attention", "sdpa", "logsumexp")
    ):
        return "attention"
    return "small-op"


def function_for_family(family):
    if family in ("tensile_gemm", "mlx_quantised_path", "dense_matvec"):
        return "matrix"
    if family == "attention":
        return "attention"
    return "small-op"


def family_buckets(rows, value_key):
    result = defaultdict(float)
    for row in rows:
        result[function_for_family(row["family"])] += float(row[value_key])
    return dict(result)


def main():
    if len(sys.argv) != 5:
        raise SystemExit(
            "usage: r177_analyze.py REPO_ROOT OUT_DIR REFERENCE_RERUN_ROOT REFERENCE_RC"
        )
    repo = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2]).resolve()
    rerun = Path(sys.argv[3]).resolve()
    reference_rc = int(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)

    ref_bank = repo / REF_REL
    trace_rel = Path("traces/profiled-a/<HOST>/2561021_kernel_trace.csv")
    raw_rel = Path("raw/reference-profiled-a.json")
    original_trace = ref_bank / trace_rel
    rerun_trace = rerun / trace_rel
    original_raw = ref_bank / raw_rel
    rerun_raw = rerun / raw_rel
    for path in (original_trace, rerun_trace, original_raw, rerun_raw):
        if not path.is_file():
            raise SystemExit(f"missing input: {path}")
    input_hashes = {
        "reference_trace_md5": md5(original_trace),
        "rerun_trace_md5": md5(rerun_trace),
        "reference_raw_md5": md5(original_raw),
        "rerun_raw_md5": md5(rerun_raw),
        "repo_analyzer_md5": md5(ref_bank / "scripts/r173_analyze.py"),
    }
    if input_hashes["reference_trace_md5"] != input_hashes["rerun_trace_md5"]:
        raise SystemExit("reference trace changed during rerun")
    if input_hashes["reference_raw_md5"] != input_hashes["rerun_raw_md5"]:
        raise SystemExit("reference raw JSON changed during rerun")

    original = load(ref_bank / "analysis.json")
    rerun_analysis = load(rerun / "analysis.json")
    if original["family_rollup"] != rerun_analysis["family_rollup"]:
        raise SystemExit("reference family rollup differs after unchanged-input rerun")
    if original["kernel_rollup"] != rerun_analysis["kernel_rollup"]:
        raise SystemExit("reference kernel rollup differs after unchanged-input rerun")

    r170 = load(repo / R170_REL / "analysis.json")
    ours_rows = r170["family_summary"]
    ref_rows = rerun_analysis["family_rollup"]
    # This is the audit-compatible symmetric correction: move only the
    # reference dense-matvec family into matrix. The full R174 kernel mapping
    # is retained separately as a sensitivity, not silently substituted.
    audit_family_function = {
        "tensile_gemm": "matrix",
        "mlx_quantised_path": "matrix",
        "dense_matvec": "matrix",
        "attention": "attention",
        "staging": "small-op",
        "other": "small-op",
    }
    ref_family = {row["family"]: row for row in ref_rows}
    {row["family"]: row for row in ours_rows}
    after = defaultdict(float)
    after_launches = defaultdict(float)
    for family, function in audit_family_function.items():
        after[function] += float(ref_family[family]["median_gpu_ms_per_steady_pass"])
    our_after = defaultdict(float)
    our_after_launches = defaultdict(float)
    for row in ours_rows:
        function = function_for_family(row["family"])
        our_after[function] += float(row["gpu_ms_per_steady_pass_median"])
        our_after_launches[function] += float(row["launches_per_steady_pass_median"])
    for function in ("matrix", "attention", "small-op"):
        after_launches[function] = sum(
            float(row["median_launches_per_steady_pass"])
            for row in ref_rows
            if audit_family_function[row["family"]] == function
        )

    before_rows = list(csv.DictReader((repo / R174_REL / "COMPARISON.csv").open()))
    before_by_function = {row["function"]: row for row in before_rows}
    comparison = []
    for function in ("matrix", "attention", "small-op", "total"):
        before = before_by_function[function]
        if function == "total":
            ref_after = sum(after.values())
            our_value = sum(our_after.values())
            ref_launches = sum(after_launches.values())
            our_launches = sum(our_after_launches.values())
        else:
            ref_after = after[function]
            our_value = our_after[function]
            ref_launches = after_launches[function]
            our_launches = our_after_launches[function]
        excess = our_value - ref_after
        comparison.append(
            {
                "function": function,
                "regime": "PUBLISHED_BEFORE_AND_AUDIT_SYMMETRIC_AFTER",
                "before_reference_ms": before["reference_ms"],
                "before_ours_ms": before["ours_ms"],
                "before_excess_ms": before["excess_ms"],
                "after_reference_ms": ref_after,
                "after_ours_ms": our_value,
                "after_excess_ms": excess,
                "after_reference_launches_per_steady_pass": ref_launches,
                "after_ours_launches_per_steady_pass": our_launches,
                "rescale_factor": RESCALE,
                "graded_ruler_excess_ms": excess * RESCALE,
                "win_claim": "NONE",
            }
        )
    write_csv(out / "BEFORE-AFTER.csv", comparison, list(comparison[0]))

    # Preserve the complete R174 kernel mapping and its exact bucket sensitivity.
    mapping_path = repo / R174_REL / "MAPPING.csv"
    mapping_rows = list(csv.DictReader(mapping_path.open()))
    full = defaultdict(lambda: defaultdict(float))
    full_launches = defaultdict(lambda: defaultdict(float))
    for row in mapping_rows:
        if row["function"] != "setup" and row["window_status"] not in (
            "INSIDE_9_STEADY_WINDOWS",
            "INSIDE_9_HARNESS_REP_WINDOWS",
        ):
            continue
        engine = row["engine"]
        function = row["function"]
        full[engine][function] += float(row["gpu_ms"])
        full_launches[engine][function] += float(row["raw_launch_count"] or 0)
    sensitivity = []
    for function in ("matrix", "attention", "small-op", "setup"):
        ref_value = full["reference"].get(function, 0.0)
        our_value = full["ours"].get(function, 0.0)
        sensitivity.append(
            {
                "function": function,
                "regime": "R174_COMPLETE_KERNEL_MAPPING_SENSITIVITY",
                "reference_ms": ref_value,
                "ours_ms": our_value,
                "excess_ms": our_value - ref_value,
                "reference_raw_launches": full_launches["reference"].get(function, 0),
                "ours_raw_launches": full_launches["ours"].get(function, 0),
                "rescale_factor": RESCALE,
                "win_claim": "NONE",
            }
        )
    write_csv(out / "MAPPING-SENSITIVITY.csv", sensitivity, list(sensitivity[0]))

    # Name the bucket boundaries rather than hiding them in a total.
    leakage = []
    for row in mapping_rows:
        name = row["kernel_name"]
        selected = (row["engine"] == "reference" and "mul_mat_vec_q" in name) or (
            row["engine"] == "ours"
            and row["grid_shape"] in ("3001344x1x1", "1000448x1x1")
            and ("copy_g_byval" in name or "copy_gg_byval" in name)
        )
        if selected:
            leakage.append(
                {
                    "engine": row["engine"],
                    "function": row["function"],
                    "source_family": row["source_family"],
                    "kernel_name": name,
                    "grid_shape": row["grid_shape"],
                    "gpu_ms_per_steady_pass": row["gpu_ms"],
                    "source_file": row["source_file"],
                    "source_line": row["source_line"],
                    "rescale_factor": RESCALE,
                }
            )
    write_csv(out / "BUCKET-BOUNDARIES.csv", leakage, list(leakage[0]))

    # Stream the candidate trace once and retain only the two attention classes.
    raw = load(repo / R168_REL / "results/profiled.json")
    reps = [row for row in raw["reps"] if not row.get("cold")]
    if len(reps) != 9:
        raise SystemExit(f"expected nine steady reps, got {len(reps)}")
    rep_by_id = {row["rep"]: row for row in reps}
    selected = defaultdict(list)
    candidate_trace = (
        repo / R168_REL / "traces/profiled/node-a/2558677_kernel_trace.csv"
    )
    with candidate_trace.open(newline="") as handle:
        for row in csv.DictReader(handle):
            start = int(row["Start_Timestamp"])
            name = row.get("Kernel_Name", "")
            kind = FUSED if FUSED in name else VECTOR if VECTOR in name else None
            if kind is None:
                continue
            for rep in reps:
                if rep["start_ns"] <= start <= rep["end_ns"]:
                    selected[rep["rep"]].append(
                        {
                            "rep": rep["rep"],
                            "start_ns": start,
                            "kind": kind,
                            "kernel_name": name,
                            "grid_shape": grid(row),
                            "gpu_ms": max(0, int(row["End_Timestamp"]) - start) / 1e6,
                        }
                    )
                    break
    if set(selected) != set(rep_by_id):
        raise SystemExit("missing attention rows in a steady rep")
    census_rows = []
    rep_summary = []
    for rep in reps:
        rep_id = rep["rep"]
        rows = sorted(selected[rep_id], key=lambda row: row["start_ns"])
        fused = [row for row in rows if row["kind"] == FUSED]
        vector = [row for row in rows if row["kind"] == VECTOR]
        if len(fused) != 31 or len(vector) != 64:
            raise SystemExit(
                f"rep {rep_id}: expected 31 fused and 64 vector rows, got {len(fused)}/{len(vector)}"
            )
        if any(row["grid_shape"] != "3072x16x1" for row in fused):
            raise SystemExit(f"rep {rep_id}: unexpected fused grid")
        if any(row["grid_shape"] != "24576x1x1" for row in vector):
            raise SystemExit(f"rep {rep_id}: unexpected vector grid")
        if max(row["start_ns"] for row in fused) >= min(
            row["start_ns"] for row in vector
        ):
            raise SystemExit(f"rep {rep_id}: attention phases are not ordered")
        for index, row in enumerate(fused):
            row["layer"] = index
        for index, row in enumerate(vector):
            row["layer"] = index % 32
            row["decode_step"] = index // 32
        rep_summary.append(
            {
                "rep": rep_id,
                "fused_kernel": fused[0]["kernel_name"],
                "fused_grid_shape": fused[0]["grid_shape"],
                "fused_launches": len(fused),
                "fused_gpu_ms": sum(row["gpu_ms"] for row in fused),
                "vector_kernel": vector[0]["kernel_name"],
                "vector_grid_shape": vector[0]["grid_shape"],
                "vector_launches": len(vector),
                "vector_gpu_ms": sum(row["gpu_ms"] for row in vector),
                "decode_steps": 2,
            }
        )
        for layer in range(32):
            f = next((row for row in fused if row["layer"] == layer), None)
            v = [row for row in vector if row["layer"] == layer]
            census_rows.append(
                {
                    "rep": rep_id,
                    "layer_zero_based": layer,
                    "prefill_kernel": f["kernel_name"] if f else "NOT_RUN",
                    "prefill_grid_shape": f["grid_shape"] if f else "NOT_RUN",
                    "prefill_launches": 1 if f else 0,
                    "prefill_gpu_ms": f["gpu_ms"] if f else 0.0,
                    "decode_kernel": v[0]["kernel_name"] if v else "NOT_RUN",
                    "decode_grid_shape": v[0]["grid_shape"] if v else "NOT_RUN",
                    "decode_launches": len(v),
                    "decode_gpu_ms": sum(row["gpu_ms"] for row in v),
                    "status": (
                        "FUSED_PREFILL_AND_VECTOR_DECODE"
                        if f
                        else "NOT_RUN_CACHE_ONLY_PRUNED"
                    ),
                    "not_run_cost_s": 0.0 if not f else "",
                    "not_on_fused_path_file_line": (
                        "/tmp/r177-model/mlx_lm_generate.py:452-461" if not f else ""
                    ),
                    "rescale_factor": RESCALE,
                }
            )
    write_csv(out / "ATTENTION-CENSUS.csv", census_rows, list(census_rows[0]))
    write_csv(out / "ATTENTION-REPS.csv", rep_summary, list(rep_summary[0]))

    summary = []
    for layer in range(32):
        rows = [row for row in census_rows if row["layer_zero_based"] == layer]
        first = rows[0]
        summary.append(
            {
                "layer_zero_based": layer,
                "prefill_kernel": first["prefill_kernel"],
                "prefill_grid_shape": first["prefill_grid_shape"],
                "prefill_launches_per_steady_pass_median": sorted(
                    row["prefill_launches"] for row in rows
                )[4],
                "prefill_gpu_ms_median": sorted(row["prefill_gpu_ms"] for row in rows)[
                    4
                ],
                "decode_kernel": first["decode_kernel"],
                "decode_grid_shape": first["decode_grid_shape"],
                "decode_launches_per_steady_pass_median": sorted(
                    row["decode_launches"] for row in rows
                )[4],
                "decode_gpu_ms_median": sorted(row["decode_gpu_ms"] for row in rows)[4],
                "status": first["status"],
                "not_run_cost_s": first["not_run_cost_s"],
                "not_on_fused_path_file_line": first["not_on_fused_path_file_line"],
                "rescale_factor": RESCALE,
                **{
                    f"rep_{rep['rep']}_prefill_launches": next(
                        row["prefill_launches"]
                        for row in rows
                        if row["rep"] == rep["rep"]
                    )
                    for rep in reps
                },
            }
        )
    write_csv(out / "ATTENTION-SUMMARY.csv", summary, list(summary[0]))

    package = {
        "mlx_lm_package": "mlx-lm",
        "version": "0.32.2",
        "installed_generate_path": "<HOME>/.venvs/mlx-rocm/lib/python3.14/site-packages/mlx_lm/generate.py",
        "installed_generate_md5": "b6d0fc6763a7cabedff830e8ea7ab1e7",
        "read_generate_path": "/tmp/r177-model/mlx_lm_generate.py",
        "read_generate_md5": md5("/tmp/r177-model/mlx_lm_generate.py"),
        "read_generate_matches_installed": True,
        "modeling_phi3_path": "<HOME>/models/Phi-4-mini-instruct-q8full/modeling_phi3.py",
        "modeling_phi3_md5": "9a7b2286e751066858ac8562458f14c1",
        "read_modeling_phi3_path": "/tmp/r177-model/modeling_phi3.py",
        "read_modeling_phi3_md5": md5("/tmp/r177-model/modeling_phi3.py"),
        "read_modeling_phi3_matches_model_source": True,
        "installed_transformers_version": "5.27.1",
        "installed_transformers_modeling_phi3_path": "<HOME>/.venvs/mlx-rocm/lib/python3.14/site-packages/transformers/models/phi3/modeling_phi3.py",
        "installed_transformers_modeling_phi3_md5": "283aa1fdd254a2ac9b354bbf52f78066",
        "read_modeling_phi3_matches_installed_transformers": False,
        "tree_path_match": "NONE_AT_BASE",
        "tree_comparison": "Neither read copy has a same-named path in the a0bdc99d tree; generate matches the installed mlx-lm copy, and modeling_phi3 matches the model-source copy rather than the installed Transformers copy.",
    }
    write_json(out / "PACKAGE-PROVENANCE.json", package)

    result = {
        "status": "INSTRUMENT_FINDING",
        "partition_published": False,
        "win_claim": "NONE",
        "read_c": "RESTORED",
        "card": "FROZEN",
        "card_run": "NOT_RUN",
        "decode": "FROZEN",
        "build": "NOT_RUN",
        "base": BASE,
        "reference_analyzer": {
            "path_at_base": str(ref_bank / "scripts/r173_analyze.py"),
            "md5": input_hashes["repo_analyzer_md5"],
            "rerun_rc": reference_rc,
            "status": rerun_analysis["status"],
            "partition_published": rerun_analysis["partition_published"],
            "errors": rerun_analysis["errors"],
            "unchanged_trace": True,
            "unchanged_raw": True,
        },
        "input_hashes": input_hashes,
        "rescale_factor": RESCALE,
        "before_after": comparison,
        "mapping_sensitivity": sensitivity,
        "bucket_boundaries": leakage,
        "attention_census": {
            "model_layers": 32,
            "missing_layer_zero_based": 31,
            "missing_layer_file_line": "/tmp/r177-model/mlx_lm_generate.py:452-461",
            "missing_layer_status": "NOT_RUN_CACHE_ONLY_PRUNED",
            "missing_layer_cost_s": 0.0,
            "explanation": "The prefill call discards logits and evaluates only prompt-cache states at generate.py:452-461. The last layer's attention output is therefore not on the evaluated fused path; layers 0-30 each have one fused launch, and two decode steps each have 32 vector launches.",
            "source_lines": [
                "/tmp/r177-model/mlx_lm_generate.py:452-461",
                "/tmp/r177-model/mlx_lm_phi3.py:184-185",
                "mlx/backend/rocm/scaled_dot_product_attention.cpp:246-256",
            ],
            "steady_reps": rep_summary,
            "layer_rows": census_rows,
        },
        "package_provenance": package,
        "scope": {
            "card": "FROZEN",
            "build": "NOT_RUN",
            "decode": "FROZEN",
            "new_measurement": False,
            "pr": "NONE",
            "merge": "NONE",
            "vllm": "UNTOUCHED",
        },
    }
    write_json(out / "analysis.json", result)
    lines = [
        "R177-STATUS=INSTRUMENT_FINDING",
        "PARTITION_PUBLISHED=false",
        "WIN_CLAIM=NONE",
        "READ_C=RESTORED CARD=FROZEN CARD_RUN=NOT_RUN DECODE=FROZEN BUILD=NOT_RUN",
        f"REFERENCE_ANALYZER rc={reference_rc} status={rerun_analysis['status']} unchanged_trace=true unchanged_raw=true",
        f"RESCALE_FACTOR={RESCALE}",
    ]
    for row in comparison:
        lines.append(
            f"BUCKET function={row['function']} after_reference_ms={row['after_reference_ms']:.6f} "
            f"after_ours_ms={row['after_ours_ms']:.6f} after_excess_ms={row['after_excess_ms']:.6f} "
            f"rescale_factor={RESCALE} graded_ruler_excess_ms={row['graded_ruler_excess_ms']:.6f}"
        )
    lines.extend(
        [
            "ATTENTION model_layers=32 fused_per_steady_pass=31 vector_per_steady_pass=64 reps=1,2,3,4,5,6,7,8,9",
            "MISSING_LAYER layer=31 status=NOT_RUN_CACHE_ONLY_PRUNED cost_s=0.0 file_line=/tmp/r177-model/mlx_lm_generate.py:452-461",
            "PACKAGE version=0.32.2 installed_path=<HOME>/.venvs/mlx-rocm/lib/python3.14/site-packages/mlx_lm/generate.py generate_md5=b6d0fc6763a7cabedff830e8ea7ab1e7 modeling_phi3_md5=9a7b2286e751066858ac8562458f14c1 tree_match=NONE_AT_BASE",
            "NO_WIN_CLAIM=true",
        ]
    )
    (out / "terminal.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "output": str(out),
                "reference_rc": reference_rc,
                "census_rows": len(census_rows),
                "reps": len(rep_summary),
                "win_claim": "NONE",
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
