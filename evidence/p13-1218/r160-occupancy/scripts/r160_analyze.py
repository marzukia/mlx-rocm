#!/usr/bin/env python3
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parents[1]
R159 = ROOT / "evidence/p13-1218/r159-run"
TRACE = R159 / "attempt2/traces/phi4-candidate-profiled"
GATE = json.loads((R159 / "gate1-summary.json").read_text())
metrics = (HERE / "metrics.txt").read_text()


def first_wmma_row():
    path = next(TRACE.rglob("*_kernel_trace.csv"))
    with path.open(errors="replace", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get(
                "Kind"
            ) == "KERNEL_DISPATCH" and "kernel_sdpa_flash_wmma" in row.get(
                "Kernel_Name", ""
            ):
                return row
    raise RuntimeError("no WMMA row")


def agent_row():
    path = next(TRACE.rglob("*_agent_info.csv"))
    with path.open(errors="replace", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("Agent_Type") == "GPU" and row.get("Name") == "gfx1201":
                return row
    raise RuntimeError("no gfx1201 agent row")


row = first_wmma_row()
agent = agent_row()
threads = (
    int(row["Workgroup_Size_X"])
    * int(row["Workgroup_Size_Y"])
    * int(row["Workgroup_Size_Z"])
)
wavefront = int(agent["Wave_Front_Size"])
waves_per_block = threads // wavefront
actual_blocks = (
    (int(row["Grid_Size_X"]) // int(row["Workgroup_Size_X"]))
    * int(row["Grid_Size_Y"])
    * int(row["Grid_Size_Z"])
)
vgpr = int(row["VGPR_Count"])
scratch = int(row["Scratch_Size"])
occupancy = GATE["unique_occupancy_records"][0]
register_capacity = 65536
lds_capacity = int(agent["Lds_Size_In_Kb"]) * 1024
register_blocks = register_capacity // (vgpr * threads)
lds_blocks = lds_capacity // occupancy["dynamic_smem"]
query_blocks = occupancy["blocks_per_cu"]
max_waves_per_cu = int(agent["Max_Waves_Per_Cu"])
target_vgpr = 128
target_register_blocks = register_capacity // (target_vgpr * threads)
target_lds_blocks = lds_capacity // 16384
target_waves = min(target_register_blocks, target_lds_blocks) * waves_per_block
target_percent = 100 * target_waves / max_waves_per_cu
history = [
    {
        "round": "R68",
        "commit": "7e44aa2aaff8de37bdb719df970d0c74ee9a9bd0",
        "wheel_md5": "cc416e73da8901f89c5cf23ae3395d8f",
        "threads_per_workgroup": 64,
        "config": "MLX_ROCM_WMMA_BLOCK_M=32",
        "result": "G2_FAIL token and logits moved; no wall scored",
        "evidence": "evidence/p13-1218/r68-attention/terminal.md",
    },
    {
        "round": "R124",
        "commit": "be75e0a26fa0d036a5c188467ae22f17a36f58e7",
        "wheel_md5": "92d30c5aa731f1cd54611553350c25b8",
        "threads_per_workgroup": 64,
        "config": "re-tile BM32",
        "dynamic_lds_bytes": 8704,
        "blocks_per_cu": "7 at D=32; 5 at D>=64",
        "result": "3 bitwise passes and 8 failures; no wall scored",
        "evidence": "evidence/p13-1218/r124-fullwidth-layout/",
    },
    {
        "round": "R132",
        "commit": "51352cfc4f211c3f2dccc3b57c86e2b20e19dac1",
        "wheel_md5": "cf90189d6d23c748def6f166c26f4897",
        "threads_per_workgroup": 128,
        "config": "BM64_BN32_INSTRUMENT",
        "dynamic_lds_bytes": 13056,
        "blocks_per_cu": "5 at D=32; 3 at D>=64",
        "registers": "UNPRINTED",
        "result": "3 bitwise passes and 8 failures; no wall scored",
        "evidence": "evidence/p13-1218/r132-bm64-instrument/",
    },
    {
        "round": "R142",
        "commit": "43715b5d398c0ab8ce8a7e56c8889bd81ec47854",
        "wheel_md5": "113335974b59c6c1855f6881a8114914",
        "threads_per_workgroup": 64,
        "config": "re-tile BM32",
        "dynamic_lds_bytes": 18944,
        "blocks_per_cu": 3,
        "registers": 101,
        "result": "0 of 8 launched cases bitwise equal; no wall scored",
        "evidence": "evidence/p13-1218/r142-window/",
    },
    {
        "round": "R159",
        "commit": "ba7c28dfcd769a49b804f5d7c5306606d000cd55",
        "wheel_md5": "ede5192c6c827d3df51bf70b3ec4537b",
        "threads_per_workgroup": threads,
        "dynamic_lds_bytes": occupancy["dynamic_smem"],
        "query_blocks_per_cu": query_blocks,
        "registers": vgpr,
        "scratch_bytes": scratch,
        "result": "GATE1_FAIL; stream_bank_match=false; no wall quoted",
        "evidence": "evidence/p13-1218/r159-run/",
    },
]
result = {
    "status": "NO_CARD_STATIC_ANALYSIS; MEASURED_PMC_VALIDATION_OPEN",
    "build": False,
    "gpu_run": False,
    "product_change": "NONE",
    "vllm": "UNTOUCHED",
    "metric": {
        "available_names": [
            "MeanOccupancyPerActiveCU",
            "MeanOccupancyPerCU",
            "OccupancyPercent",
            "max_waves_per_simd",
        ],
        "command": "rocprofv3 --pmc MeanOccupancyPerCU OccupancyPercent --kernel-include-regex kernel_sdpa_flash_wmma --kernel-trace -d OUT -f csv -- COMMAND",
        "list_avail_command": "rocprofv3 --list-avail",
        "list_avail_rc": 0,
        "occupancy_percent_formula": "100*reduce(SQ_WAVE_CYCLES,sum)/reduce(GRBM_GUI_ACTIVE,max)/CU_NUM/32",
        "max_waves_per_cu_from_agent_info": max_waves_per_cu,
        "wave_front_size": wavefront,
        "pmc_inputs_in_banked_trace": False,
        "measured_occupancy_percent": None,
        "metric_input_gate": "FAIL_NO_PMC_COUNTERS",
    },
    "deliberate_bad_case": {
        "round": "R159",
        "wheel_md5": "ede5192c6c827d3df51bf70b3ec4537b",
        "workgroup_threads": threads,
        "actual_blocks_per_launch": actual_blocks,
        "dynamic_lds_bytes": occupancy["dynamic_smem"],
        "query_blocks_per_cu": query_blocks,
        "vgpr": vgpr,
        "scratch_bytes": scratch,
        "stream_bank_match": False,
        "capacity_prediction_blocks_per_cu": query_blocks,
        "capacity_prediction_waves_per_cu": query_blocks * waves_per_block,
        "capacity_prediction_occupancy_percent": 100
        * query_blocks
        * waves_per_block
        / max_waves_per_cu,
        "register_capacity_model_blocks_per_cu": register_blocks,
        "register_capacity_model_waves_per_cu": register_blocks * waves_per_block,
        "failure": "The capacity prediction is not a measured occupancy result; register spill and the moved stream independently reject the shape.",
    },
    "history": history,
    "comparison_caveats": [
        "The R159 kernel trace reports Workgroup_Size_X=128. The value 256 is the compiler maximum flat workgroup size, not the launched width used in this budget.",
        "The R159 control and candidate logs both report registers=240. The earlier R142 shipped value of 164 belongs to a different wheel and is not a same-wheel control comparator.",
    ],
    "whole_resource_budget": {
        "capacity_model_status": "LABELLED_REGISTER_BUDGET; LDS_AND_WAVE_PROPERTIES_FROM_PROFILER_AGENT_INFO",
        "register_capacity": register_capacity,
        "lds_capacity_bytes": lds_capacity,
        "max_waves_per_cu": max_waves_per_cu,
        "waves_per_128_thread_block": waves_per_block,
        "r159_candidate": {
            "threads": threads,
            "dynamic_lds_bytes": occupancy["dynamic_smem"],
            "vgpr": vgpr,
            "scratch_bytes": scratch,
            "query_blocks_per_cu": query_blocks,
            "register_limited_blocks_per_cu": register_blocks,
            "lds_limited_blocks_per_cu": lds_blocks,
            "capacity_limited_waves_per_cu": min(register_blocks, lds_blocks)
            * waves_per_block,
            "measured_occupancy_percent": None,
        },
        "target_128_thread_candidate": {
            "threads": threads,
            "maximum_dynamic_lds_bytes": 16384,
            "maximum_vgpr": target_vgpr,
            "required_scratch_bytes": 0,
            "register_limited_blocks_per_cu": target_register_blocks,
            "lds_limited_blocks_per_cu": target_lds_blocks,
            "capacity_limited_waves_per_cu": target_waves,
            "predicted_occupancy_percent": target_percent,
            "status": "CAPACITY_PREDICTION_NOT_MEASURED",
        },
    },
    "prediction": {
        "counter": "OccupancyPercent",
        "required_value_at_least": target_percent,
        "supporting_counter": "MeanOccupancyPerCU",
        "required_resource_changes": "128 threads, dynamic LDS at most 16384 B, VGPR at most 128, Scratch_Size=0",
        "exactness_required": "token stream and logits digest identical to control",
        "fail_condition": "OccupancyPercent below the predicted value, nonzero spill, or moved output",
    },
    "file_count_scope": {
        "commit": "534d1c0a828b4b9e1fd46fc078b2d6988c0608c1",
        "r159_run_directory_files": 60,
        "r159_build_directory_files": 3,
        "total_directory_files": 63,
        "manifest_entries": 61,
        "manifest_scope": "58 r159-run payload files after two self-exclusions plus 3 r159-build files",
        "analysis_record_head": "196e6ca0d129d4b5daa70092f2fff9dacb5f2d92",
        "current_directory_counts_unchanged": True,
    },
    "scope": {
        "card": False,
        "build": False,
        "gpu_run": False,
        "pr": "NONE",
        "merge": "NONE",
        "vllm": "UNTOUCHED",
        "anchor_change": "NONE",
    },
}
(HERE / "r160-analysis.json").write_text(
    json.dumps(result, indent=2, sort_keys=True) + "\n"
)
print(
    json.dumps(
        {
            "output": str(HERE / "r160-analysis.json"),
            "bad_case_waves_per_cu": result["deliberate_bad_case"][
                "capacity_prediction_waves_per_cu"
            ],
            "register_limited_waves_per_cu": result["deliberate_bad_case"][
                "register_capacity_model_waves_per_cu"
            ],
            "target_occupancy_percent": target_percent,
            "metric_input_gate": result["metric"]["metric_input_gate"],
        },
        sort_keys=True,
    )
)
