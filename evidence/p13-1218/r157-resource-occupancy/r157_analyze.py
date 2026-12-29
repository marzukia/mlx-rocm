#!/usr/bin/env python3
"""Reproduce the R157 read-only resource and occupancy page."""

import csv
import json
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
R156 = ROOT / "evidence/p13-1218/r156-clean-session"
R154 = ROOT / "evidence/p13-1218/r154-attention-launch-structure"
FACES = {
    "phi4": {"face": "phi4-mini", "layers": 32, "wmma_launches": 31},
    "llama32": {"face": "llama32-3b", "layers": 28, "wmma_launches": 27},
}
# These are the banked device/budget values, not a new GPU query.
REPORTED_CUS = 32
REPORTED_WARP = 32
LDS_CAPACITY = 65536
REGISTER_CAPACITY = 65536


def load_json(path):
    return json.loads(Path(path).read_text())


def trace_rows(path):
    with Path(path).open(errors="replace", newline="") as handle:
        return [
            row
            for row in csv.DictReader(handle)
            if row.get("Kind") == "KERNEL_DISPATCH"
        ]


def selected(rows, record, needle):
    return sorted(
        [
            row
            for row in rows
            if record["start_ns"] <= int(row["Start_Timestamp"]) <= record["end_ns"]
            and needle in row.get("Kernel_Name", "")
        ],
        key=lambda row: int(row["Start_Timestamp"]),
    )


def duration_ms(row):
    return max(0, int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6


def grid_values(row):
    return {axis: int(row["Grid_Size_" + axis]) for axis in "XYZ"}


def workgroup_values(row):
    return {axis: int(row["Workgroup_Size_" + axis]) for axis in "XYZ"}


def occupancy_inputs():
    text = (HERE / "occupancy-source.txt").read_text()
    dynamic = [int(value) for value in re.findall(r"dynamic_smem=(\d+)", text)]
    blocks = [int(value) for value in re.findall(r"blocks_per_CU=(\d+)", text)]
    if len(dynamic) != 2 or len(blocks) != 2:
        raise RuntimeError("expected two R156 occupancy records")
    return {
        face: {
            "requested_dynamic_lds_bytes": dynamic[index],
            "direct_blocks_per_cu": blocks[index],
        }
        for index, face in enumerate(FACES)
    }


def kernel_record(face, kind, rows, record, resources, occupancy):
    needle = "kernel_sdpa_flash_wmma" if kind == "wmma" else "kernel_sdpav_1pass"
    matching = selected(rows, record, needle)
    if not matching:
        raise RuntimeError(f"no {face} {kind} rows")
    row = matching[0]
    grid = grid_values(row)
    group = workgroup_values(row)
    workgroup_size = group["X"] * group["Y"] * group["Z"]
    actual_blocks = (grid["X"] // group["X"]) * grid["Y"] * grid["Z"]
    resource = resources["kernels"][face][kind]
    wavefront = resource["wavefront_size"]
    waves_per_block = workgroup_size // wavefront
    trace_lds = int(row["LDS_Block_Size"])
    if kind == "wmma":
        dynamic_lds = occupancy["requested_dynamic_lds_bytes"]
    else:
        dynamic_lds = trace_lds - resource["group_segment_fixed_size"]
    total_lds = resource["group_segment_fixed_size"] + dynamic_lds
    registers_per_workgroup = resource["vgpr_count"] * workgroup_size
    lds_blocks = LDS_CAPACITY // total_lds if total_lds else None
    register_blocks = REGISTER_CAPACITY // registers_per_workgroup
    trace_register_blocks = REGISTER_CAPACITY // (
        int(row["VGPR_Count"]) * workgroup_size
    )
    predicted_blocks = min(lds_blocks, register_blocks)
    direct_blocks = occupancy["direct_blocks_per_cu"] if kind == "wmma" else None
    if direct_blocks is not None and direct_blocks != predicted_blocks:
        raise RuntimeError(
            f"occupancy model mismatch for {face} {kind}: {direct_blocks} != {predicted_blocks}"
        )
    return {
        "kernel": needle,
        "mangled_name": resource["mangled_name"],
        "compiler": {
            "vgpr_count": resource["vgpr_count"],
            "sgpr_count": resource["sgpr_count"],
            "group_segment_fixed_size": resource["group_segment_fixed_size"],
            "private_segment_fixed_size": resource["private_segment_fixed_size"],
            "max_flat_workgroup_size": resource["max_flat_workgroup_size"],
            "wavefront_size": wavefront,
        },
        "trace": {
            "vgpr_count": int(row["VGPR_Count"]),
            "lds_block_size": trace_lds,
            "workgroup_size": workgroup_size,
            "grid": grid,
            "actual_blocks_per_launch": actual_blocks,
            "waves_per_block": waves_per_block,
            "actual_waves_per_launch": actual_blocks * waves_per_block,
        },
        "local_memory": {
            "requested_dynamic_lds_bytes": dynamic_lds,
            "total_per_workgroup_bytes": total_lds,
            "trace_lds_block_size": trace_lds,
            "note": "The WMMA trace zero is not the runtime footprint; the request comes from the existing launcher log.",
        },
        "occupancy_model": {
            "lds_capacity_bytes": LDS_CAPACITY,
            "register_capacity": REGISTER_CAPACITY,
            "reported_cus": REPORTED_CUS,
            "reported_warp": REPORTED_WARP,
            "capacity_status": "BANKED_DEVICE_LINE_PLUS_LABELLED_REGISTER_BUDGET; NO NEW GPU QUERY",
            "lds_limited_blocks_per_cu": lds_blocks,
            "register_limited_blocks_per_cu_compiler": register_blocks,
            "register_limited_blocks_per_cu_trace": trace_register_blocks,
            "predicted_blocks_per_cu": predicted_blocks,
            "direct_blocks_per_cu": direct_blocks,
            "resident_waves_per_reported_cu": predicted_blocks * waves_per_block,
            "grid_blocks_per_reported_cu": actual_blocks / REPORTED_CUS,
            "grid_waves_per_reported_cu": actual_blocks
            * waves_per_block
            / REPORTED_CUS,
        },
    }


def main():
    resources = load_json(HERE / "compiler-resources.json")
    occupancy = occupancy_inputs()
    r154 = load_json(R154 / "r154-analysis.json")
    analysis = {
        "status": "READ_ONLY_NO_CARD_ANALYSIS",
        "source_wheel_md5": resources["wheel"]["md5"],
        "source_head": resources["wheel"]["source_head"],
        "build": False,
        "product_change": "NONE",
        "gpu_run": False,
        "capacity_model": {
            "reported_cus": REPORTED_CUS,
            "reported_warp": REPORTED_WARP,
            "lds_capacity_bytes": LDS_CAPACITY,
            "register_capacity": REGISTER_CAPACITY,
            "register_capacity_status": "LABELLED_BUDGET_MODEL; DIRECT_OCCUPANCY_IS_FROM_EXISTING_HIP_QUERY",
        },
        "faces": {},
    }
    enumeration = []
    for short, info in FACES.items():
        face = info["face"]
        raw = load_json(R156 / f"results/r156-{short}-profiled.json")
        rows = trace_rows(R156 / f"traces/{short}_kernel_trace.csv")
        steady = [record for record in raw["reps"] if not record.get("cold")]
        if len(steady) != 9:
            raise RuntimeError(f"expected nine steady records for {face}")
        record = next(record for record in raw["reps"] if record.get("rep") == 1)
        face_result = {"layers": info["layers"], "kernels": {}}
        for kind in ("wmma", "vector"):
            needle = (
                "kernel_sdpa_flash_wmma" if kind == "wmma" else "kernel_sdpav_1pass"
            )
            per_rep = []
            for item in steady:
                matching = selected(rows, item, needle)
                per_rep.append(
                    {
                        "index": item.get("index"),
                        "launches": len(matching),
                        "gpu_ms": sum(duration_ms(row) for row in matching),
                    }
                )
            median_ms = statistics.median(item["gpu_ms"] for item in per_rep)
            median_launches = statistics.median(item["launches"] for item in per_rep)
            face_result["kernels"][kind] = kernel_record(
                face, kind, rows, record, resources, occupancy[short]
            )
            face_result["kernels"][kind]["steady_trace"] = {
                "records": len(per_rep),
                "median_launches_per_pass": median_launches,
                "median_gpu_ms_per_pass": median_ms,
                "median_ms_per_launch": median_ms / median_launches,
            }
            if kind == "wmma":
                if median_launches != info["wmma_launches"]:
                    raise RuntimeError(
                        f"unexpected WMMA launch count for {face}: {median_launches}"
                    )
                matching = selected(rows, record, needle)
                for sequence, row in enumerate(matching, 1):
                    enumeration.append(
                        {
                            "face": face,
                            "rep": 1,
                            "sequence": sequence,
                            "dispatch_id": row["Dispatch_Id"],
                            "grid_x": row["Grid_Size_X"],
                            "grid_y": row["Grid_Size_Y"],
                            "grid_z": row["Grid_Size_Z"],
                            "workgroup_x": row["Workgroup_Size_X"],
                            "start_ns": row["Start_Timestamp"],
                            "end_ns": row["End_Timestamp"],
                            "kernel": row["Kernel_Name"],
                        }
                    )
        wmma = face_result["kernels"]["wmma"]
        reference_ms_per_launch = r154["faces"][face]["reference_ms_per_launch"]
        current_ms = wmma["steady_trace"]["median_ms_per_launch"]
        direct_blocks = wmma["occupancy_model"]["direct_blocks_per_cu"]
        register_blocks = wmma["occupancy_model"][
            "register_limited_blocks_per_cu_compiler"
        ]
        lds_blocks = wmma["occupancy_model"]["lds_limited_blocks_per_cu"]
        target_blocks = 4
        target_ms = current_ms * direct_blocks / target_blocks
        local_only_blocks = min(LDS_CAPACITY // 16384, register_blocks)
        local_only_ms = current_ms * direct_blocks / local_only_blocks
        face_result["pricing"] = {
            "current_wmma_ms_per_launch": current_ms,
            "reference_ms_per_launch": reference_ms_per_launch,
            "current_to_reference_ratio": current_ms / reference_ms_per_launch,
            "reference_blocks_per_cu": 2 if face == "phi4-mini" else None,
            "occupancy_alone_explains_ratio": (
                False if face == "phi4-mini" else "UNKNOWN"
            ),
            "local_memory_binding": direct_blocks == lds_blocks
            and lds_blocks <= register_blocks,
            "register_co_limit": register_blocks == lds_blocks,
            "doubling_prediction": {
                "model": "INVERSE_ACTIVE_BLOCKS; NOT_A_MEASURED_WALL",
                "from_blocks_per_cu": direct_blocks,
                "to_blocks_per_cu": target_blocks,
                "required_local_memory_bytes_at_most": LDS_CAPACITY // target_blocks,
                "required_vgpr_at_most": REGISTER_CAPACITY
                // (target_blocks * wmma["trace"]["workgroup_size"]),
                "predicted_ms_per_launch": target_ms,
                "signed_ms_per_layer_move": target_ms - current_ms,
                "ms_per_layer_reduction": current_ms - target_ms,
                "ms_per_pass_reduction_at_observed_launches": (current_ms - target_ms)
                * info["wmma_launches"],
                "remaining_ratio_to_reference": target_ms / reference_ms_per_launch,
            },
            "local_memory_only_prediction": {
                "target_local_memory_bytes": 16384,
                "predicted_blocks_per_cu": local_only_blocks,
                "predicted_ms_per_launch": local_only_ms,
                "signed_ms_per_layer_move": local_only_ms - current_ms,
                "ms_per_layer_reduction": current_ms - local_only_ms,
            },
        }
        analysis["faces"][face] = face_result
    analysis["launch_enumeration"] = {
        "file": "launch-enumeration.csv",
        "rep": 1,
        "phi4_rows": sum(row["face"] == "phi4-mini" for row in enumeration),
        "llama32_rows": sum(row["face"] == "llama32-3b" for row in enumeration),
        "note": "Sequence is timestamp order within the first steady record; no layer identifier is inferred.",
    }
    r152_caveats = {
        "source": "evidence/p13-1218/r152-reference/",
        "prompt_n_match": False,
        "prompt_n": 1021,
        "expected_prompt_n": 1022,
        "regenerated_analysis": True,
        "bank_note": "evidence/p13-1218/r152-reference/bank-note.md",
    }
    analysis["r152_denominator_caveats"] = r152_caveats
    analysis["faces"]["llama32-3b"]["r152_denominator_caveats"] = r152_caveats
    (HERE / "r157-analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    fields = [
        "face",
        "rep",
        "sequence",
        "dispatch_id",
        "grid_x",
        "grid_y",
        "grid_z",
        "workgroup_x",
        "start_ns",
        "end_ns",
        "kernel",
    ]
    with (HERE / "launch-enumeration.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(enumeration)
    lines = [
        "# R157 resource and occupancy page",
        "",
        "STATUS: READ_ONLY_NO_CARD_ANALYSIS_BANKED. SOURCE_WHEEL="
        + resources["wheel"]["md5"]
        + ". BUILD=false. PRODUCT_CHANGE=NONE. GPU_RUN=false. PR=NONE. MERGE=NONE. VLLM=UNTOUCHED.",
        "CAPACITY_MODEL: reported_cus=32, reported_warp=32, lds_capacity_bytes=65536, register_capacity=65536. Direct blocks-per-CU values come from the existing HIP occupancy query; the register capacity is a labelled budget model.",
    ]
    for face, result in analysis["faces"].items():
        pricing = result["pricing"]
        wmma = result["kernels"]["wmma"]
        vector = result["kernels"]["vector"]
        lines.append(
            f"FACE {face}: WMMA compiler_vgpr={wmma['compiler']['vgpr_count']} trace_vgpr={wmma['trace']['vgpr_count']} dynamic_lds={wmma['local_memory']['requested_dynamic_lds_bytes']} direct_blocks_per_cu={wmma['occupancy_model']['direct_blocks_per_cu']} grid={wmma['trace']['grid']} actual_blocks={wmma['trace']['actual_blocks_per_launch']} waves={wmma['trace']['actual_waves_per_launch']}."
        )
        lines.append(
            f"FACE {face}: VECTOR compiler_vgpr={vector['compiler']['vgpr_count']} trace_vgpr={vector['trace']['vgpr_count']} total_lds={vector['local_memory']['total_per_workgroup_bytes']} predicted_blocks_per_cu={vector['occupancy_model']['predicted_blocks_per_cu']} grid={vector['trace']['grid']} actual_blocks={vector['trace']['actual_blocks_per_launch']} waves={vector['trace']['actual_waves_per_launch']}."
        )
        lines.append(
            f"ANSWER {face}: local_memory_binding={str(pricing['local_memory_binding']).lower()} register_co_limit={str(pricing['register_co_limit']).lower()} current_ratio_to_reference={pricing['current_to_reference_ratio']:.9f} occupancy_alone_explains_ratio={str(pricing['occupancy_alone_explains_ratio']).lower()}."
        )
        prediction = pricing["doubling_prediction"]
        lines.append(
            f"PREDICTION {face}: counter=local_memory_and_registers; blocks_per_cu={prediction['from_blocks_per_cu']}->{prediction['to_blocks_per_cu']}; required_lds_at_most={prediction['required_local_memory_bytes_at_most']}; required_vgpr_at_most={prediction['required_vgpr_at_most']}; predicted_ms_per_launch={prediction['predicted_ms_per_launch']}; signed_ms_per_layer_move={prediction['signed_ms_per_layer_move']}; ms_per_pass_reduction_at_observed_launches={prediction['ms_per_pass_reduction_at_observed_launches']}; remaining_ratio_to_reference={prediction['remaining_ratio_to_reference']}."
        )
        local = pricing["local_memory_only_prediction"]
        lines.append(
            f"LOCAL_ONLY {face}: target_lds={local['target_local_memory_bytes']}; predicted_blocks_per_cu={local['predicted_blocks_per_cu']}; predicted_ms_per_launch={local['predicted_ms_per_launch']}; signed_ms_per_layer_move={local['signed_ms_per_layer_move']}."
        )
    lines.extend(
        [
            "LAUNCH_ENUMERATION: launch-enumeration.csv contains 31 phi4 rows and 27 llama32 rows from rep=1, with dispatch IDs, grid dimensions, workgroup width, timestamps, and timestamp sequence. No layer identifier is inferred.",
            "SCOPE: no card, no build, no product-source change, no PR, no merge, no vLLM operation, and no anchor change.",
            "",
        ]
    )
    (HERE / "terminal.md").write_text("\n".join(lines))
    print(
        json.dumps(
            {
                "output": str(HERE / "r157-analysis.json"),
                "enumeration": str(HERE / "launch-enumeration.csv"),
                "phi4_current_ms_per_launch": analysis["faces"]["phi4-mini"]["pricing"][
                    "current_wmma_ms_per_launch"
                ],
                "phi4_target_ms_per_launch": analysis["faces"]["phi4-mini"]["pricing"][
                    "doubling_prediction"
                ]["predicted_ms_per_launch"],
                "rows": len(enumeration),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
