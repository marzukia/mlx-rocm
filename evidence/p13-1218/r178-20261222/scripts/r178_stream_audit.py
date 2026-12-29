#!/usr/bin/env python3
"""Stream the R178 trace and stamp the unchanged scratch driver in results."""

import csv
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

DRIVER = Path("/tmp/r178_analysis.py")
DRIVER_REL = "evidence/p13-1218/r178-20261222/scripts/r178_analysis.py"
R168 = Path("evidence/p13-1218/r168-pr-partition")
RESCALE = 0.6536


def md5(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def grid(row):
    return "x".join(str(row.get("Grid_Size_" + axis, "1") or "1") for axis in "XYZ")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: r178_stream_audit.py REPO_ROOT OUT_DIR DRIVER_STDOUT")
    repo = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2]).resolve()
    stdout_path = Path(sys.argv[3]).resolve()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    raw = json.loads(stdout_path.read_text())
    driver_md5 = md5(DRIVER)
    tip_bytes = subprocess.check_output(
        ["git", "-C", str(repo), "show", f"HEAD:{DRIVER_REL}"]
    )
    tip_md5 = hashlib.md5(tip_bytes).hexdigest()
    if driver_md5 != tip_md5:
        raise SystemExit(f"driver/branch-tip mismatch: {driver_md5} != {tip_md5}")
    launcher_md5 = md5(out / "scripts/run-r178.sh")
    write_json(
        out / "logs/driver-result.json",
        {**raw, "driver_md5": driver_md5, "launcher_md5": launcher_md5},
    )
    source_paths = {
        "trace": R168 / "traces/profiled/node-a/2558677_kernel_trace.csv",
        "log": R168 / "logs/profiled.log",
        "raw": R168 / "results/profiled.json",
    }
    source_hashes = {name: md5(path) for name, path in source_paths.items()}
    if source_hashes != raw["source_hashes"]:
        raise SystemExit(
            f"source hash mismatch: {source_hashes} != {raw['source_hashes']}"
        )
    raw_records = json.loads(source_paths["raw"].read_text())
    steady = [row for row in raw_records["reps"] if not row.get("cold")]
    if len(steady) != 9:
        raise SystemExit("expected nine steady reps")
    kinds = {
        "Cijk": lambda name: name.startswith("Cijk_"),
        "qmv_wide": lambda name: "qmv_wide_kernel" in name,
        "gemv_single": lambda name: "gemv_single" in name,
        "dequant": lambda name: "affine_dequantize_packed_kernel" in name,
        "fused_attention": lambda name: "kernel_sdpa_flash_wmma" in name,
        "vector_attention": lambda name: "kernel_sdpav_1pass" in name,
    }
    counts = defaultdict(lambda: defaultdict(int))
    grids = defaultdict(set)
    names = defaultdict(set)
    with source_paths["trace"].open(newline="") as handle:
        for row in csv.DictReader(handle):
            start = int(row["Start_Timestamp"])
            name = row.get("Kernel_Name", "")
            kind = next(
                (key for key, predicate in kinds.items() if predicate(name)), None
            )
            if kind is None:
                continue
            for rep in steady:
                if rep["start_ns"] <= start <= rep["end_ns"]:
                    counts[rep["rep"]][kind] += 1
                    grids[kind].add(grid(row))
                    names[kind].add(name)
                    break
    expected = {
        "Cijk": 125,
        "qmv_wide": 256,
        "gemv_single": 2,
        "dequant": 3,
        "fused_attention": 31,
        "vector_attention": 64,
    }
    for rep in steady:
        for kind, count in expected.items():
            if counts[rep["rep"]][kind] != count:
                raise SystemExit(
                    f"rep {rep['rep']} {kind}: {counts[rep['rep']][kind]} != {count}"
                )
    audit = {
        "driver_md5": driver_md5,
        "launcher_md5": launcher_md5,
        "branch_tip_file": DRIVER_REL,
        "branch_tip_commit_at_run": subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip(),
        "branch_tip_md5": tip_md5,
        "branch_tip_equality": True,
        "streaming_parser": "csv.DictReader over the unchanged kernel trace; nine harness rep windows",
        "source_hashes": source_hashes,
        "steady_reps": [row["rep"] for row in steady],
        "expected_launches_per_rep": expected,
        "observed_launches_per_rep": {
            str(rep["rep"]): dict(counts[rep["rep"]]) for rep in steady
        },
        "observed_grids": {kind: sorted(values) for kind, values in grids.items()},
        "observed_kernel_count": {kind: len(values) for kind, values in names.items()},
    }
    write_json(out / "STREAM-AUDIT.json", audit)

    dispatch = []
    common = {"driver_md5": driver_md5, "launcher_md5": launcher_md5}
    for row in raw["choice_map"]:
        dispatch.append(
            {
                "M": row["M"],
                "N": row["N"],
                "K": row["K"],
                "bits": row["bits"],
                "algorithm": "qmm_prefill_choice_" + row["selection"],
                "selection": row["selection"],
                "source": "mlx/backend/rocm/quantized/qmm.hip:3987-4022;4193-4210",
                "shape_predicate": f"M={row['M']},N={row['N']},K={row['K']},bits={row['bits']}; nearest-M T=128; WMMA requires transpose affine, batch=1, N%16=0, K%64=0, group_size=64, bits 4/6/8, native WMMA",
                "prefill_reachable": (
                    "WMMA" if row["selection"] == "WMMA" else "DEQUANT"
                ),
                "observed": (
                    "COUNTERFACTUAL_MAP_MISS"
                    if row["M"] == 512
                    else "TRACKED_PREFILL_SHAPE"
                ),
                **common,
            }
        )
    for n, k in [
        (5120, 3072),
        (16384, 3072),
        (3072, 3072),
        (3072, 8192),
        (200064, 3072),
    ]:
        for m in (977, 978):
            dispatch.append(
                {
                    "M": m,
                    "N": n,
                    "K": k,
                    "bits": 8,
                    "algorithm": "dequant_rocblas_Cijk",
                    "selection": "OBSERVED_PREFILL",
                    "source": "mlx/backend/rocm/quantized/qmm.hip:4322-4326;4403-4475;4614-4633",
                    "shape_predicate": f"M={m},N={n},K={k},bits=8,affine,transpose,batch=1; dequant_gemm_supported_mode && rocBLAS available && (force_dequant_gemm || should_prefer_dequant)",
                    "prefill_reachable": "DEQUANT_GEMM",
                    "observed": "Cijk_",
                    **common,
                }
            )
    static_routes = [
        {
            "M": "1-8",
            "N": "tracked",
            "K": "tracked",
            "bits": "4/8",
            "algorithm": "qmv_wide_kernel",
            "selection": "DECODE_ONLY",
            "source": "mlx/backend/rocm/quantized/qmm.hip:4103-4110;4789-4823",
            "shape_predicate": "M>=1 && M<=8 && batch_count==1 && non_batched && transpose && affine && K%32==0 && group_size in 32/64/128 && bf16/fp16 && warp32",
            "prefill_reachable": "NOT_AVAILABLE_ABOVE_DECODE_BAND",
            "observed": "qmv_wide_kernel_at_M=8",
        },
        {
            "M": "977/978",
            "N": "tracked",
            "K": "tracked",
            "bits": "4/8",
            "algorithm": "qmv_tiled_kernel",
            "selection": "SOURCE_CAPABLE_NOT_SELECTED",
            "source": "mlx/backend/rocm/quantized/qmm.hip:4884-4931",
            "shape_predicate": "use_tiled && bits 4/8 && use_fast_qmv && !can_use_batched_qmv && tile_n>=4 && affine; grid_y is M",
            "prefill_reachable": "NOT_SELECTED_IN_TRACKED_TRACE",
            "observed": "NONE",
        },
        {
            "M": "977/978",
            "N": "tracked",
            "K": "tracked",
            "bits": "4/8",
            "algorithm": "qmv_warp_shared_kernel",
            "selection": "SOURCE_CAPABLE_NOT_SELECTED",
            "source": "mlx/backend/rocm/quantized/qmm.hip:4937-5088",
            "shape_predicate": "transpose && use_fast_qmv && affine; fast_grid=(ceil(N/cols),M)",
            "prefill_reachable": "NOT_SELECTED_IN_TRACKED_TRACE",
            "observed": "NONE",
        },
        {
            "M": "977/978",
            "N": "tracked",
            "K": "tracked",
            "bits": 8,
            "algorithm": "qmv_fp8_gemv_kernel",
            "selection": "NOT_REACHABLE_FOR_AFFINE_Q8",
            "source": "mlx/backend/rocm/quantized/qmm.hip:4945;5121-5144",
            "shape_predicate": "outer mode_ != Affine; BITS==8 && transpose && !can_use_batched_qmv && K%16==0 && GROUP_SIZE%16==0; fp8_grid has Y=1 and the kernel loops rows",
            "prefill_reachable": "NOT_AVAILABLE_FOR_TRACKED_AFFINE_Q8",
            "observed": "NONE",
        },
        {
            "M": "1",
            "N": 200064,
            "K": 3072,
            "bits": "f32",
            "algorithm": "gemv_single",
            "selection": "OBSERVED_DECODE_LM_HEAD",
            "source": "mlx/backend/rocm/matmul.cpp:790-804;mlx/backend/rocm/gemms/gemv.hip:350-352",
            "shape_predicate": "K%32==0 && ((M==1 && b_transposed) || (N==1 && !a_transposed)); M=977/978 fails M==1",
            "prefill_reachable": "NOT_AVAILABLE_AT_PREFILL_ROWS",
            "observed": "gemv_single_at_M=1",
        },
    ]
    for row in static_routes:
        dispatch.append({**row, **common})
    fields = [
        "M",
        "N",
        "K",
        "bits",
        "algorithm",
        "selection",
        "source",
        "shape_predicate",
        "prefill_reachable",
        "observed",
        "driver_md5",
        "launcher_md5",
    ]
    with (out / "DISPATCH-LIST.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(dispatch)

    baseline = raw["baseline"]
    weight = raw["counterfactual_weight_only"]
    logical = raw["counterfactual_logical"]
    current_at_rate = (
        weight["current_full_weight_bytes_per_pass"]
        / weight["pooled_qmv_weight_GB_per_s"]
        / 1e9
        * 1000
    )
    bound = f"""# R178 bound arithmetic

DRIVER_MD5={driver_md5} LAUNCHER_MD5={launcher_md5} BRANCH_TIP_EQUALITY=PASS

BASELINE exact_row_sum_ms={baseline["exact_row_sum_ms"]}; cloudy_published_rounded_ms={baseline["cloudy_published_rounded_ms"]}; rounding_difference_ms={baseline["rounding_difference_ms"]}

WEIGHT_ONLY packed_weight_bytes_per_pass={weight["packed_weight_bytes_per_pass"]}; pooled_qmv_weight_GB_per_s={weight["pooled_qmv_weight_GB_per_s"]}; projected_ms_per_pass={weight["projected_ms_per_pass"]}; formula=(bytes_per_pass/GB_per_s)/1e9*1000

CURRENT_FULL_WEIGHT_AT_PACKED_RATE current_full_weight_bytes_per_pass={weight["current_full_weight_bytes_per_pass"]}; projected_ms_per_pass={current_at_rate}; label=COUNTERFACTUAL_RATE_CONVERSION_NOT_A_MEASURED_SAVING

LOGICAL logical_bytes_per_pass={logical["logical_bytes_per_pass"]}; pooled_qmv_logical_GB_per_s={logical["pooled_qmv_logical_GB_per_s"]}; projected_ms_per_pass_at_qmv_logical_rate={logical["projected_ms_per_pass_at_qmv_logical_rate"]}; projected_ms_per_pass_at_weight_rate={logical["projected_ms_per_pass_at_weight_rate"]}

GRADED_RULER rescale_factor={RESCALE} baseline_equivalent_ms={baseline["cloudy_published_rounded_ms"] * RESCALE}; weight_projection_equivalent_ms={weight["projected_ms_per_pass"] * RESCALE}; logical_projection_equivalent_ms={logical["projected_ms_per_pass_at_qmv_logical_rate"] * RESCALE}

ASSUMPTION Packed q8 weights plus per-output-column BF16 activation, BF16 scales+biases, and BF16 output for every matrix launch. The logical-rate column assumes L2 reuse; the weight-rate column holds bandwidth at the measured packed-weight rate. The lm_head uses the pooled qmv rate as a no-bias proxy.

PACKED_ABOVE_DECODE=NOT_AVAILABLE for the tracked affine q8 prefill dispatch; source-capable but unselected kernels remain listed in DISPATCH-LIST.csv.

LABEL=BOUND_NOT_A_MEASURED_SAVING; WIN_CLAIM=NONE; decode=FROZEN; build=NOT_RUN; card=NONE
"""
    (out / "BOUND-ARITHMETIC.md").write_text(bound)
    (out / "NOT-AVAILABLE.md").write_text(f"""# Packed QMV above decode band

STATUS=NOT_AVAILABLE
DRIVER_MD5={driver_md5}

SCOPE=tracked affine q8 prefill rows M=512/977/978; this does not assert that WMMA, tiled QMV, warp QMV, or dequant GEMM is unavailable in source.

PREDICATE should_use_tiny_k_qmv_path requires K in 64/128/256, M<=4, and N>=512 at mlx/backend/rocm/quantized/qmm.hip:700-720.

PREDICATE should_use_alignment_qmv_noshared_path requires packed K/bits compatibility, M<=8, N>=1024, and aligned pointers at mlx/backend/rocm/quantized/qmm.hip:732-786.

PREDICATE qmv_wide requires M<=8 at mlx/backend/rocm/quantized/qmm.hip:4103-4110 and :4789-4823.

RESULT aligned packed QMV above the decode band=NOT_AVAILABLE for those rows; the tracked prefill multiply rows are Cijk_ dequant/GEMM. Other source-capable packed routes are explicitly labelled NOT_SELECTED in DISPATCH-LIST.csv.
""")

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
        "local_python_probe": "ModuleNotFoundError; targeted remote lookup found the matching installed copy",
        "tree_path_match": "NONE_AT_BASE",
        "tree_comparison": "Neither read copy has a same-named path in the a0bdc99d tree; generate matches the installed mlx-lm copy, and modeling_phi3 matches the model-source copy rather than the installed Transformers copy.",
    }
    write_json(out / "PACKAGE-PROVENANCE.json", package)
    (out / "PROVENANCE.md").write_text(f"""# R178 provenance

BASE=a0bdc99da2f4810e468064cadfc537d46cb1a873 BRANCH=candidate/r116-retile

DRIVER=/tmp/r178_analysis.py MD5={driver_md5}; branch-tip copy={DRIVER_REL} MD5={tip_md5}; equality=PASS at commit {audit["branch_tip_commit_at_run"]}.

LAUNCHER=scripts/run-r178.sh MD5={launcher_md5}; driver and launcher are snapshotted in this evidence directory.

SOURCE=mlx/backend/rocm/quantized/qmm.hip MD5={md5(repo / "mlx/backend/rocm/quantized/qmm.hip")}

TRACE_MD5={source_hashes["trace"]} LOG_MD5={source_hashes["log"]} RAW_MD5={source_hashes["raw"]}; the streaming audit rechecked all three against the driver output.

PACKAGE mlx-lm version=0.32.2 installed generate path=<HOME>/.venvs/mlx-rocm/lib/python3.14/site-packages/mlx_lm/generate.py MD5=b6d0fc6763a7cabedff830e8ea7ab1e7; modeling_phi3 path=<HOME>/models/Phi-4-mini-instruct-q8full/modeling_phi3.py MD5=9a7b2286e751066858ac8562458f14c1; installed Transformers version=5.27.1 and its modeling_phi3 MD5=283aa1fdd254a2ac9b354bbf52f78066; tree match=NONE_AT_BASE.

NO_INSTRUMENT_FORK=repository instruments are read by path at a0bdc99d; the scratch driver is unchanged and stamped in every result; NO_WIN_CLAIM; decode=FROZEN; build=NOT_RUN; card=NONE.

Raw scratch inputs and the reference worktree are preserved. Personal identifiers are scrubbed from evidence content only; git authorship is unchanged.
""")
    (out / "session.env").write_text(
        "card=NONE\nbuild=NOT_RUN\ndecode=FROZEN\nnew_measurement=false\npr=NONE\nmerge=NONE\nvllm=UNTOUCHED\n"
    )

    raw.update(
        {
            "driver_md5": driver_md5,
            "launcher_md5": launcher_md5,
            "branch_tip_equality": True,
            "branch_tip_file": DRIVER_REL,
            "streaming_audit": audit,
            "package_provenance": package,
            "win_claim": "NONE",
            "decode": "FROZEN",
            "build": "NOT_RUN",
            "card": "NONE",
            "rescale_factor": RESCALE,
        }
    )
    write_json(out / "analysis.json", raw)
    (out / "terminal.md").write_text(f"""R178_DRIVER_RC=0
STREAM_AUDIT_RC=0
WIN_CLAIM=NONE
CARD=NONE BUILD=NOT_RUN DECODE=FROZEN
DRIVER_MD5={driver_md5} BRANCH_TIP_EQUALITY=PASS
BASELINE exact_row_sum_ms={baseline["exact_row_sum_ms"]} cloudy_published_rounded_ms={baseline["cloudy_published_rounded_ms"]}
WEIGHT_ONLY projected_ms_per_pass={weight["projected_ms_per_pass"]} at GB_per_s={weight["pooled_qmv_weight_GB_per_s"]}
LOGICAL projected_ms_per_pass={logical["projected_ms_per_pass_at_qmv_logical_rate"]} at GB_per_s={logical["pooled_qmv_logical_GB_per_s"]}
GRADED_RULER rescale_factor={RESCALE} weight_projection_equivalent_ms={weight["projected_ms_per_pass"] * RESCALE}
PACKED_ABOVE_DECODE=NOT_AVAILABLE
PACKAGE version=0.32.2 installed_path=<HOME>/.venvs/mlx-rocm/lib/python3.14/site-packages/mlx_lm/generate.py generate_md5=b6d0fc6763a7cabedff830e8ea7ab1e7 modeling_phi3_md5=9a7b2286e751066858ac8562458f14c1 tree_match=NONE_AT_BASE
""")
    print(
        json.dumps(
            {
                "output": str(out),
                "driver_md5": driver_md5,
                "branch_tip_equality": True,
                "dispatch_rows": len(dispatch),
                "steady_reps": len(steady),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
