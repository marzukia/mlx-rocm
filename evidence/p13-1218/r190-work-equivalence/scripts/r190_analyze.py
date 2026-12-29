#!/usr/bin/env python3
"""Reproduce the R190 file-only attention equivalence and launch census."""

import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
R184A = ROOT / "evidence/p13-1218/r184a-20261222"
LOCAL = ROOT / "evidence/p13-1218/r190-work-equivalence"


def load(path):
    return json.loads(path.read_text())


def trace_rows(trace_dir):
    paths = sorted(trace_dir.rglob("*_kernel_trace.csv"))
    if len(paths) != 1:
        raise RuntimeError(f"expected one trace in {trace_dir}, got {paths}")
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
            raise RuntimeError(f"grid/workgroup mismatch on {axis}: {grid}/{block}")
        workgroups *= grid // block
    workgroup_threads = math.prod(item[f"Workgroup_Size_{axis}"] for axis in "XYZ")
    launched_threads = math.prod(item[f"Grid_Size_{axis}"] for axis in "XYZ")
    if launched_threads != workgroups * workgroup_threads:
        raise RuntimeError("rocprof grid fields are not work-item counts")
    item.update(
        {
            "workgroup_threads": workgroup_threads,
            "workgroups_per_launch": workgroups,
            "launched_threads_per_launch": launched_threads,
            "grid_workitems": launched_threads,
            "unit_rule": "Grid_Size_* are work-item counts; divide each by Workgroup_Size_* to get workgroups.",
        }
    )
    return item


def logical_shape(
    rows, heads, kv_heads, head_dim, element_bytes, reference_geometry, our_geometry
):
    gqa_factor = heads // kv_heads
    reference_ncols1 = 16
    reference_ncols2 = 4
    reference_ntiles_x = math.ceil(rows / reference_ncols1)
    reference_ntiles_z_gqa = math.ceil(gqa_factor / reference_ncols2)
    reference_output_tiles = reference_ntiles_x * reference_ntiles_z_gqa * kv_heads
    reference_allocated_slots = (
        reference_output_tiles * reference_ncols1 * reference_ncols2
    )
    our_query_tiles = math.ceil(rows / 64)
    our_allocated_rows = our_query_tiles * 64 * heads
    tensor_bytes = rows * heads * head_dim * element_bytes
    causal_pairs = rows * (rows + 1) // 2 * heads
    return {
        "query_rows": rows,
        "query_heads": heads,
        "kv_heads": kv_heads,
        "gqa_factor": gqa_factor,
        "head_dim": head_dim,
        "valid_output_rows": rows * heads,
        "bytes_per_q_k_v_or_o_tensor": tensor_bytes,
        "qkv_bytes": 3 * tensor_bytes,
        "qkv_o_bytes": 4 * tensor_bytes,
        "causal_score_pairs": causal_pairs,
        "causal_score_plus_pv_flops": 4 * causal_pairs * head_dim,
        "full_square_score_plus_pv_flops_upper_bound": 4
        * rows
        * rows
        * heads
        * head_dim,
        "reference": {
            "ncols1_query_rows": reference_ncols1,
            "ncols2_head_slots": reference_ncols2,
            "query_tiles": reference_ntiles_x,
            "gqa_tiles": reference_ntiles_z_gqa,
            "output_tiles": reference_output_tiles,
            "output_slots_per_workgroup_capacity": reference_ncols1 * reference_ncols2,
            "allocated_output_slots": reference_allocated_slots,
            "allocated_slots_minus_valid_rows": reference_allocated_slots
            - rows * heads,
            "allocated_output_bytes": reference_allocated_slots
            * head_dim
            * element_bytes,
            "observed_workgroups_per_launch": reference_geometry[
                "workgroups_per_launch"
            ],
            "k_tile_length": 64,
            "full_k_blocks": math.ceil(rows / 64),
            "max_kv_length": rows,
            "causal_visible_kv_length_range": [1, rows],
        },
        "ours": {
            "block_m": 64,
            "block_n": 64,
            "query_tiles": our_query_tiles,
            "output_rows_per_workgroup": 64,
            "allocated_output_rows": our_allocated_rows,
            "allocated_rows_minus_valid_rows": our_allocated_rows - rows * heads,
            "allocated_output_bytes": our_allocated_rows * head_dim * element_bytes,
            "observed_workgroups_per_launch": our_geometry["workgroups_per_launch"],
            "k_tile_length": 64,
            "full_k_blocks": math.ceil(rows / 64),
            "max_kv_length": rows,
            "causal_visible_kv_length_range": [1, rows],
            "split_count": 1,
        },
    }


def source_evidence():
    entries = [
        {
            "side": "ours",
            "path": "mlx/backend/rocm/flash_attention_wmma.hip",
            "lines": "960-970",
            "fact": "Host shapes come from q/k/v; gqa_factor=H/k.shape(1).",
            "required": "p.gqa_factor = H / k.shape(1);",
        },
        {
            "side": "ours",
            "path": "mlx/backend/rocm/flash_attention_wmma.hip",
            "lines": "983-1014",
            "fact": "Default BM=64, BN=64; grid is (H, ceil(qL/BM), B*split), block is (chunk_bm/16)*warp_size.",
            "required": "dim3 grid(H, (qL + grid_bm - 1) / grid_bm, B * grid_split);",
        },
        {
            "side": "ours",
            "path": "mlx/backend/rocm/flash_attention_wmma.hip",
            "lines": "180-181",
            "fact": "The Q head is mapped to its KV head by integer division by gqa_factor.",
            "required": "const int bid_kv_h = bid_h / params.gqa_factor;",
        },
        {
            "side": "ours",
            "path": "mlx/backend/rocm/flash_attention_wmma.hip",
            "lines": "443-457",
            "fact": "The default no-split path walks 64-row K blocks and applies the causal skip.",
            "required": "int k_valid = min(BLOCK_N, params.kL - k_start);",
        },
        {
            "side": "ours",
            "path": "mlx/backend/rocm/flash_attention_wmma.hip",
            "lines": "555-562",
            "fact": "The causal mask is evaluated as key <= (kL-qL+query).",
            "required": "use = use && ((chunk_start + lane + k * 32) <= (params.kL - params.qL + q_idx));",
        },
        {
            "side": "reference",
            "path": "evidence/p13-1218/reference-source/fattn-mma-f16.cuh",
            "lines": "1935-1941",
            "fact": "Reference derives GQA ratio and query/KV/GQA tile counts from tensor dimensions.",
            "required": "const int gqa_ratio = ne02 / ne12;",
        },
        {
            "side": "reference",
            "path": "evidence/p13-1218/reference-source/fattn-mma-f16.cuh",
            "lines": "1978-2006",
            "fact": "Reference maps z_KV and zt_gqa to global Q heads and passes the mask and KV bound to the tile kernel.",
            "required": "const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2;",
        },
        {
            "side": "reference",
            "path": "evidence/p13-1218/reference-source/fattn-mma-f16.cuh",
            "lines": "143-177",
            "fact": "The vendored RDNA config case for ncols=64 has 128 threads and nbatch_fa=64; the trace has 128 threads.",
            "required": "GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128, 64, 128, 2,  64,  64,  64,  64, 1, true);",
        },
        {
            "side": "reference",
            "path": "evidence/p13-1218/reference-source/fattn-common.cuh",
            "lines": "1475-1494",
            "fact": "The reference can scan the supplied mask to derive KV_max and skip fully masked K/V blocks.",
            "required": "ggml_cuda_flash_attn_ext_compact_mask",
        },
        {
            "side": "reference",
            "path": "evidence/p13-1218/reference-source/fattn-common.cuh",
            "lines": "1510-1539",
            "fact": "The reference launch has a stream-K branch; ntiles_dst is the output-tile count.",
            "required": "blocks_num.x = ntiles_dst;",
        },
        {
            "side": "reference",
            "path": "evidence/p13-1218/reference-source/fattn-common.cuh",
            "lines": "1586-1592",
            "fact": "The non-stream-K branch instead uses ntiles_x, parallel_blocks, and GQA/KV-head tiles.",
            "required": "blocks_num.z = ntiles_z_gqa*K->ne[2]*Q->ne[3];",
        },
        {
            "side": "reference",
            "path": "evidence/p13-1218/reference-source/fattn-common.cuh",
            "lines": "1683-1690",
            "fact": "Parallel partial attention results are combined by flash_attn_combine_results.",
            "required": "ggml_cuda_kernel_launch(flash_attn_combine_results<DV>",
        },
    ]
    verified = []
    for entry in entries:
        path = ROOT / entry["path"]
        text = path.read_text(errors="replace")
        if entry["required"] not in text:
            raise RuntimeError(
                f"missing required source text in {entry['path']}: {entry['required']}"
            )
        item = dict(entry)
        item["verified"] = True
        verified.append(item)
    return verified


def main():
    config = load(LOCAL / "reference/model-config.json")
    heads = int(config["num_attention_heads"])
    kv_heads = int(config["num_key_value_heads"])
    head_dim = int(config["hidden_size"]) // heads
    if (heads, kv_heads, head_dim) != (24, 8, 128):
        raise RuntimeError("unexpected model attention config")
    arms = {
        "reference": {
            "trace": R184A / "traces/01-reference-profiled",
            "result": R184A / "results/01-reference-profiled.json",
            "patterns": {
                "tile": "flash_attn_tile<",
                "combine": "flash_attn_combine_results<",
                "main": "flash_attn_ext_f16<",
            },
        },
        "ours": {
            "trace": R184A / "traces/02-ours-profiled",
            "result": R184A / "results/02-ours-profiled.json",
            "patterns": {
                "vector": "kernel_sdpav_1pass<",
                "logsumexp": "logsumexp_kernel<",
                "main": "kernel_sdpa_flash_wmma<",
            },
        },
    }
    census = {}
    csv_rows = []
    outside_attention_like = {}
    for arm, info in arms.items():
        result = load(info["result"])
        records = result["records"] if arm == "reference" else result["reps"]
        windows = [(record["start_ns"], record["end_ns"]) for record in records]
        rows = trace_rows(info["trace"])
        selected_rows = set()
        arm_census = {"records": len(records), "trace_rows": len(rows), "kernels": {}}
        for label, needle in info["patterns"].items():
            selected = [row for row in rows if needle in row["Kernel_Name"]]
            selected_rows.update(id(row) for row in selected)
            per_record = defaultdict(int)
            pooled = 0.0
            outside_pooled = 0.0
            inside = 0
            outside_rows = []
            for row in selected:
                index = window_index(row, windows)
                duration = duration_ms(row)
                pooled += duration
                if index is None:
                    per_record["outside"] += 1
                    outside_pooled += duration
                    outside_rows.append(row)
                else:
                    per_record[str(index)] += 1
                    inside += 1
            item = {
                "kernel_needle": needle,
                "total_launches": len(selected),
                "inside_window_launches": inside,
                "outside_window_launches": len(selected) - inside,
                "pooled_duration_ms": pooled,
                "outside_window_duration_ms": outside_pooled,
                "per_record_counts": dict(sorted(per_record.items())),
            }
            if outside_rows:
                groups = []
                for row in sorted(
                    outside_rows,
                    key=lambda item: (
                        int(item["Start_Timestamp"]),
                        int(item["Dispatch_Id"]),
                    ),
                ):
                    if (
                        not groups
                        or int(row["Start_Timestamp"])
                        - int(groups[-1][-1]["Start_Timestamp"])
                        > 10_000_000
                    ):
                        groups.append([row])
                    else:
                        groups[-1].append(row)
                item["outside_groups"] = [
                    {
                        "launches": len(group),
                        "start_ns": int(group[0]["Start_Timestamp"]),
                        "end_ns": int(group[-1]["End_Timestamp"]),
                        "dispatch_min": min(int(row["Dispatch_Id"]) for row in group),
                        "dispatch_max": max(int(row["Dispatch_Id"]) for row in group),
                        "pooled_duration_ms": sum(duration_ms(row) for row in group),
                    }
                    for group in groups
                ]
            if label == "main" and selected:
                geometries = {tuple(sorted(geometry(row).items())) for row in selected}
                if len(geometries) != 1:
                    raise RuntimeError(f"{arm} main geometry changed")
                item["geometry"] = geometry(selected[0])
                item["kernel_name"] = selected[0]["Kernel_Name"]
            arm_census["kernels"][label] = item
            csv_rows.append(
                {
                    "arm": arm,
                    "kernel": label,
                    "total": len(selected),
                    "inside": inside,
                    "outside": len(selected) - inside,
                    "pooled_ms": pooled,
                    "outside_ms": outside_pooled,
                    "per_record_counts": json.dumps(
                        item["per_record_counts"], sort_keys=True
                    ),
                }
            )
        attention_re = re.compile(r"attn|flash|logsumexp|softmax|sdpa", re.IGNORECASE)
        outside_attention = []
        unclassified = []
        for row in rows:
            if window_index(row, windows) is not None or not attention_re.search(
                row["Kernel_Name"]
            ):
                continue
            if id(row) not in selected_rows:
                unclassified.append(row)
            outside_attention.append(row)
        if unclassified:
            raise RuntimeError(
                f"unclassified attention-like outside rows for {arm}: {len(unclassified)}"
            )
        outside_attention_like[arm] = {
            "total": len(outside_attention),
            "selected_total": sum(
                item["outside_window_launches"]
                for item in arm_census["kernels"].values()
            ),
            "unclassified": 0,
        }
        if (
            outside_attention_like[arm]["total"]
            != outside_attention_like[arm]["selected_total"]
        ):
            raise RuntimeError(f"outside census does not close for {arm}")
        arm_census["session_totals"] = outside_attention_like[arm]
        census[arm] = arm_census
    expected = {
        "reference": {"tile": 64, "combine": 64, "main": 0},
        "ours": {"vector": 288, "logsumexp": 9, "main": 63},
    }
    for arm, labels in expected.items():
        for label, count in labels.items():
            actual = census[arm]["kernels"][label]["outside_window_launches"]
            if actual != count:
                raise RuntimeError(
                    f"ordered census mismatch {arm}/{label}: {actual} != {count}"
                )
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "launch-census.csv").open("w", newline="") as handle:
        fields = [
            "arm",
            "kernel",
            "total",
            "inside",
            "outside",
            "pooled_ms",
            "outside_ms",
            "per_record_counts",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)
    (OUT / "launch-census.json").write_text(
        json.dumps(census, indent=2, sort_keys=True) + "\n"
    )
    reference_main = census["reference"]["kernels"]["main"]
    ours_main = census["ours"]["kernels"]["main"]
    reference_geometry = reference_main["geometry"]
    ours_geometry = ours_main["geometry"]
    shapes = {
        str(rows): logical_shape(
            rows, heads, kv_heads, head_dim, 2, reference_geometry, ours_geometry
        )
        for rows in (977, 978)
    }
    geometry_comparison = {
        "reference_workgroup_threads": reference_geometry["workgroup_threads"],
        "ours_workgroup_threads": ours_geometry["workgroup_threads"],
        "workgroup_threads_equal": reference_geometry["workgroup_threads"]
        == ours_geometry["workgroup_threads"],
        "reference_workgroups_per_launch": reference_geometry["workgroups_per_launch"],
        "ours_workgroups_per_launch": ours_geometry["workgroups_per_launch"],
        "workgroup_ratio": reference_geometry["workgroups_per_launch"]
        / ours_geometry["workgroups_per_launch"],
        "reference_launched_threads_per_launch": reference_geometry[
            "launched_threads_per_launch"
        ],
        "ours_launched_threads_per_launch": ours_geometry[
            "launched_threads_per_launch"
        ],
        "launched_thread_ratio": reference_geometry["launched_threads_per_launch"]
        / ours_geometry["launched_threads_per_launch"],
        "unit_rule": reference_geometry["unit_rule"],
        "reference_workgroups_calculation": "(15872/32)*(4/4)*(1/1)=496",
        "ours_workgroups_calculation": "(3072/128)*(16/1)*(1/1)=384",
        "reference_launched_threads_calculation": "15872*4*1=63488",
        "ours_launched_threads_calculation": "3072*16*1=49152",
        "draft_correction": "The unbanked draft counted 1,984 reference workgroups by dividing only Grid_Size_X and treating Grid_Size_Y as another grid axis. Dividing both axes by their workgroup sizes gives 496 reference workgroups; ours remains 384.",
    }
    evidence = source_evidence()
    (OUT / "source-evidence.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n"
    )
    equivalence = {
        "status": "FILE_ONLY_WORK_EQUIVALENCE_ANALYSIS",
        "controls": {
            "build": "NOT_RUN",
            "gpu_run": "NOT_RUN",
            "decode": "FROZEN",
            "card": "NONE",
            "pr": "NOT_RUN",
            "merge": "NOT_RUN",
            "vllm": "UNTOUCHED",
        },
        "model": {
            "source": "evidence/p13-1218/r190-work-equivalence/reference/model-config.json",
            "attention_heads": heads,
            "kv_heads": kv_heads,
            "gqa_factor": heads // kv_heads,
            "head_dim": head_dim,
            "layers": int(config["num_hidden_layers"]),
        },
        "shape_provenance": {
            "ordered_rows": 977,
            "ordered_source": "Cloudy RULING-4265 section 5; ours log contains PREFILL-SELECT M=977",
            "banked_probe_rows": 978,
            "banked_probe_source": "evidence/p13-1218/r184a-20261222/results/01-reference-profiled.json prompt_tokens",
            "note": "Both shapes are evaluated. The trace grid cannot distinguish them because both have the same tile counts.",
        },
        "ordered_shape": shapes["977"],
        "banked_probe_shape": shapes["978"],
        "logical_job_match": True,
        "logical_job_match_scope": "Same logical causal Q/K/V/O attention shape, head count, GQA mapping, head dimension, and causal visibility; not the same executed instruction or launch decomposition.",
        "implementation_work_equivalent": False,
        "duration_ratio_work_normalized": False,
        "named_difference": "Both compute causal GQA attention with the same logical Q/K/V/O shapes. The reference uses 16 query rows by 4 head slots per output tile, stream-K/parallel K/V decomposition and a combine path; ours uses 64 query rows by one head per workgroup with no split and global scratch/rescale work.",
        "reference_observed_main": reference_main,
        "ours_observed_main": ours_main,
        "geometry_comparison": geometry_comparison,
        "launch_count_caveat": "The reference has 32 main launches per prompt record. Ours has 31 WMMA launches per timed prompt rep; two additional outside-window WMMA groups contain 31 and 32 launches. No 32nd timed launch is invented.",
        "window_rule": "Before quoting a work-normalized ratio, charge reference flash_attn_tile and flash_attn_combine_results launches to the reference window or exclude them symmetrically. Charge ours kernel_sdpav_1pass, logsumexp_kernel, and the two outside-window WMMA groups (31 and 32 launches) to our window or exclude them symmetrically. Use the same logical rows, heads, GQA mapping, causal mask, and window boundaries on both sides.",
        "source_sites": evidence,
        "outside_window_session_totals": outside_attention_like,
        "caveats": [
            "Logical bytes and FLOPs are shape arithmetic, not measured executed traffic or instructions.",
            "The reference source bank is provenance; runtime kernel identity and geometry come from the banked traces.",
            "Outside-window launches are reported, not silently charged to the measured duration ratio.",
            "The traced grid is consistent with both 977 and 978 rows at tile granularity; the ordered 977-row shape and the banked 978-row probe shape are kept separate.",
        ],
    }
    (OUT / "work-equivalence.json").write_text(
        json.dumps(equivalence, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "status": equivalence["status"],
                "logical_job_match": equivalence["logical_job_match"],
                "implementation_work_equivalent": equivalence[
                    "implementation_work_equivalent"
                ],
                "duration_ratio_work_normalized": equivalence[
                    "duration_ratio_work_normalized"
                ],
                "reference_outside": {
                    key: value["outside_window_launches"]
                    for key, value in census["reference"]["kernels"].items()
                },
                "ours_outside": {
                    key: value["outside_window_launches"]
                    for key, value in census["ours"]["kernels"].items()
                },
                "workgroups": {
                    "reference": reference_geometry["workgroups_per_launch"],
                    "ours": ours_geometry["workgroups_per_launch"],
                },
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
