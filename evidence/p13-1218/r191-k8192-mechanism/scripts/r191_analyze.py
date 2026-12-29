#!/usr/bin/env python3
"""Reproduce the R191 K=8192 source read and pre-build predictions."""

import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
R184A = ROOT / "evidence/p13-1218/r184a-20261222"
R189 = ROOT / "evidence/p13-1218/r189-dispatch-order"
LOCAL = ROOT / "evidence/p13-1218/r191-k8192-mechanism"


def load(path):
    return json.loads(path.read_text())


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_evidence():
    entries = [
        {
            "side": "ours",
            "path": "mlx/backend/rocm/gemms/hipblaslt_gemm.cpp",
            "lines": "96-166",
            "fact": "The per-device pool preallocates 32 MB; ensure_workspace returns null and zero only when required is zero or allocation fails.",
            "required": "std::pair<void*, size_t> ensure_workspace(int device_id, size_t required)",
        },
        {
            "side": "ours",
            "path": "mlx/backend/rocm/gemms/hipblaslt_gemm.cpp",
            "lines": "433-520",
            "fact": "The pinned path queries one canonical 5120x1024x3072 heuristic and stores heuristics[0].workspaceSize.",
            "required": "p.workspaceSize = heuristics[0].workspaceSize;",
        },
        {
            "side": "ours",
            "path": "mlx/backend/rocm/gemms/hipblaslt_gemm.cpp",
            "lines": "765-779",
            "fact": "The general heuristic path advertises a 32 MB maximum and requests up to eight algorithms.",
            "required": "static constexpr int kMaxAlgos = 8;",
        },
        {
            "side": "ours",
            "path": "mlx/backend/rocm/gemms/hipblaslt_gemm.cpp",
            "lines": "987-1005",
            "fact": "Pin-first reuses the pinned algorithm and skips the per-shape heuristic query.",
            "required": "heuristic.workspaceSize = p->workspaceSize;",
        },
        {
            "side": "ours",
            "path": "mlx/backend/rocm/gemms/hipblaslt_gemm.cpp",
            "lines": "1165-1177",
            "fact": "The wrapper reads heuristic.workspaceSize and calls ensure_workspace only when it is positive.",
            "required": "size_t ws_needed = heuristic.workspaceSize;",
        },
        {
            "side": "ours",
            "path": "mlx/backend/rocm/gemms/hipblaslt_gemm.cpp",
            "lines": "1250-1270",
            "fact": "The decision log prints the selected algorithm and the requested and actually granted workspace values.",
            "required": "[gemm-decide] M=%d N=%d K=%d dt=%d batch=%d path=%s algo=%s",
        },
        {
            "side": "reference",
            "path": "evidence/p13-1218/r191-k8192-mechanism/reference/mmq.cuh",
            "lines": "11-12",
            "fact": "MMQ_ITER_K is 256 logical K values.",
            "required": "#define MMQ_ITER_K             256",
        },
        {
            "side": "reference",
            "path": "evidence/p13-1218/r191-k8192-mechanism/reference/ggml-common.h",
            "lines": "251-255",
            "fact": "Q8_0 has a 32-value block.",
            "required": "#define QK8_0 32",
        },
        {
            "side": "reference",
            "path": "evidence/p13-1218/r191-k8192-mechanism/reference/config/mmq-config-rdna4.cuh",
            "lines": "90",
            "fact": "The matching Q8_0/J=128/fallback=false case uses 256 threads, I=J=128, K_vram=MMQ_ITER_K, stream_k=false.",
            "required": "CASE(GGML_TYPE_Q8_0, 256, 2, 128, 128, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, false, false);",
        },
        {
            "side": "reference",
            "path": "evidence/p13-1218/r191-k8192-mechanism/reference/mmq.cuh",
            "lines": "1489-1509",
            "fact": "The host derives the tile grid from I and J and the block from warp size and nwarps.",
            "required": "const dim3 block_nums_xy_tiling = rows_innermost ? dim3(nti, args.ntj, ntzw) : dim3(args.ntj, nti, ntzw);",
        },
        {
            "side": "reference",
            "path": "evidence/p13-1218/r191-k8192-mechanism/reference/mmq.cuh",
            "lines": "1523-1529",
            "fact": "When stream_k is false, the host takes the native tiled launch and returns.",
            "required": "if (has_fusion || !config.stream_k) {",
        },
        {
            "side": "reference",
            "path": "evidence/p13-1218/r191-k8192-mechanism/reference/mmq.cuh",
            "lines": "969-1006",
            "fact": "Each native-tile workgroup loops over K_vram chunks and accumulates the dot products.",
            "required": "for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {",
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


def reference_config():
    text = (LOCAL / "reference/config/mmq-config-rdna4.cuh").read_text()
    pattern = re.compile(
        r"CASE\(GGML_TYPE_Q8_0,\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0,\s*MMQ_ITER_K,\s*(false|true),\s*(false|true)\);"
    )
    matches = [
        m
        for m in pattern.finditer(text)
        if m.group(4) == "128" and m.group(6) == "false"
    ]
    if len(matches) != 1:
        raise RuntimeError(f"expected one matching Q8_0 config, got {len(matches)}")
    m = matches[0]
    return {
        "nthreads": int(m.group(1)),
        "occupancy": int(m.group(2)),
        "I": int(m.group(3)),
        "J": int(m.group(4)),
        "K_vram": 256,
        "stream_k": m.group(5) == "true",
        "fallback": m.group(6) == "true",
        "source": "reference/config/mmq-config-rdna4.cuh:90",
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    config = reference_config()
    evidence = source_evidence()
    (OUT / "source-evidence.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n"
    )
    result = load(R184A / "results/02-ours-profiled.json")
    pattern = re.compile(
        r"M=(\d+) N=(\d+) K=(\d+).*path=(\S+) algo=(\S+) ws_needed=(\d+) ws_granted=(\d+) ws_ptr=(\S+)"
    )
    decisions = Counter()
    for rep in result["reps"]:
        for line in rep.get("gemm_decide", []):
            match = pattern.search(line)
            if match:
                decisions[match.groups()] += 1
    k8192 = {
        key: count
        for key, count in decisions.items()
        if key[2] == "8192" and key[0] == "3072" and key[1] == "978"
    }
    if sum(k8192.values()) != 155:
        raise RuntimeError(f"unexpected K=8192 decision count: {sum(k8192.values())}")
    if len({key[4] for key in k8192}) != 1 or any(
        key[5] != "0" or key[6] != "0" or key[7] != "null" for key in k8192
    ):
        raise RuntimeError("K=8192 algorithm/workspace records are not uniform")
    algorithm_evidence = {
        "source": "evidence/p13-1218/r184a-20261222/results/02-ours-profiled.json gemm_decide",
        "records": len(result["reps"]),
        "all_decision_lines": sum(decisions.values()),
        "k8192_decisions": sum(k8192.values()),
        "k8192_path_counts": dict(
            Counter({key[3]: count for key, count in k8192.items()})
        ),
        "unique_algorithms": sorted({key[4] for key in k8192}),
        "ws_needed_values": sorted({int(key[5]) for key in k8192}),
        "ws_granted_values": sorted({int(key[6]) for key in k8192}),
        "ws_ptr_values": sorted({key[7] for key in k8192}),
        "interpretation": "The selected heuristic reports zero workspace bytes. The wrapper does not attempt an allocation for that algorithm; this is not evidence that every possible K-split algorithm was queried or denied.",
        "k8192_reachability": "UNPROVEN_NO_EXPLICIT_K_SPLIT_SELECTOR",
    }
    (OUT / "algorithm-evidence.json").write_text(
        json.dumps(algorithm_evidence, indent=2, sort_keys=True) + "\n"
    )
    shape_rows = defaultdict(list)
    with (R189 / "attempt1/PER-REP-SHAPE.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            shape_rows[(row["arm"], row["shape_M_N_K"])].append(row)
    diff = {}
    with (R189 / "PER-SHAPE-DIFF.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            diff[row["shape_M_N_K"]] = row
    k8192_row = diff["(3072, 978, 8192)"]
    k3072_row = diff["(3072, 978, 3072)"]
    ours_k8192 = float(k8192_row["r189_ours_ms_per_pass"])
    ours_k3072 = float(k3072_row["r189_ours_ms_per_pass"])
    reference_k8192 = float(k8192_row["banked_reference_ms_per_pass"])
    for shape in ("3072x978x3072", "3072x978x8192"):
        grids = {row["grid"] for row in shape_rows[("reference", shape)]}
        if grids != {"256x192x1"}:
            raise RuntimeError(f"reference grid changed for {shape}: {grids}")
        our_grids = {row["grid"] for row in shape_rows[("ours", shape)]}
        if our_grids != {"98304x1x1"}:
            raise RuntimeError(f"ours grid changed for {shape}: {our_grids}")
    M, N, K = 3072, 978, 8192
    ntj = math.ceil(N / config["J"])
    nti = math.ceil(M / config["I"])
    workgroups = ntj * nti
    warp_size = 32
    nwarps = config["nthreads"] // warp_size
    grid_workitems = (ntj * warp_size, nti * nwarps, 1)
    if grid_workitems != (256, 192, 1):
        raise RuntimeError(f"source grid does not match trace: {grid_workitems}")
    k_chunks = math.ceil(K / config["K_vram"])
    k_chunks_3072 = math.ceil(3072 / config["K_vram"])
    qk = 32
    tile_recovery = ours_k8192 - reference_k8192
    incremental = ours_k8192 - ours_k3072
    ideal_four_way = ours_k3072 + incremental / 4
    ideal_recovery = ours_k8192 - ideal_four_way
    predictions = {
        "status": "NOT_MEASURED",
        "build": "NOT_RUN",
        "R191-PREDICTION-1": {
            "mechanism": "tile/split retune to the reference native configuration",
            "expected_ms_per_pass_recovery": tile_recovery,
            "arithmetic": f"{ours_k8192} - {reference_k8192} = {tile_recovery}",
            "target_ms_per_pass": reference_k8192,
            "basis": "R189 accepted per-shape values; prediction only",
        },
        "R191-PREDICTION-2": {
            "mechanism": "workspace-granting four-way K-split of only the incremental K delta",
            "expected_ms_per_pass_recovery": ideal_recovery,
            "arithmetic": f"new={ours_k3072}+({ours_k8192}-{ours_k3072})/4={ideal_four_way}; recovery={ours_k8192}-{ideal_four_way}={ideal_recovery}",
            "ideal_new_ms_per_pass": ideal_four_way,
            "fixup_budget_to_reference_ms_per_pass": reference_k8192 - ideal_four_way,
            "model_caveat": "The K=3072 baseline and the K delta are measured; four-way scaling and zero fixup overhead are the pre-build model, not measurements.",
        },
    }
    (OUT / "predictions.json").write_text(
        json.dumps(predictions, indent=2, sort_keys=True) + "\n"
    )
    analysis = {
        "status": "FILE_ONLY_SOURCE_PREDICTION_NOT_MEASURED",
        "controls": {
            "build": "NOT_RUN",
            "gpu_run": "NOT_RUN",
            "decode": "FROZEN",
            "card": "NONE",
            "pr": "NOT_RUN",
            "merge": "NOT_RUN",
            "vllm": "UNTOUCHED",
        },
        "basis": {
            "ours_k8192_ms_per_pass": ours_k8192,
            "ours_k3072_ms_per_pass": ours_k3072,
            "reference_k8192_ms_per_pass": reference_k8192,
            "source": "evidence/p13-1218/r189-dispatch-order/PER-SHAPE-DIFF.csv",
        },
        "algorithm_evidence": algorithm_evidence,
        "reference_config": config,
        "shape_arithmetic": {
            "M_N_K": [M, N, K],
            "ntj": ntj,
            "nti": nti,
            "workgroups": workgroups,
            "warp_size": warp_size,
            "nwarps": nwarps,
            "threads_per_workgroup": config["nthreads"],
            "grid_workitems": list(grid_workitems),
            "trace_grid_workitems": [256, 192, 1],
            "trace_workgroup": [32, 8, 1],
            "K_vram": config["K_vram"],
            "k_chunks": k_chunks,
            "k_chunks_at_K_3072": k_chunks_3072,
            "additional_k_chunks": k_chunks - k_chunks_3072,
            "qk": qk,
            "q8_blocks": K // qk,
            "q8_blocks_at_K_3072": 3072 // qk,
            "stream_k": config["stream_k"],
            "native_tiling": True,
            "grid_note": "Both K=3072 and K=8192 reference rows have grid 256x192x1; ours has 98304x1x1 for both. The extra reduction stays inside the same workgroup shape.",
        },
        "workspace_path": {
            "selected_algorithm_reports_zero_workspace": True,
            "allocation_attempted_for_selected_algorithm": False,
            "allocation_failure": False,
            "general_heuristic_max_algorithms": 8,
            "general_heuristic_max_workspace_bytes": 33554432,
            "pinned_query_shape": [5120, 1024, 3072],
            "pinned_query_algorithm_count": 1,
            "k_split_reachability": "UNPROVEN_NO_EXPLICIT_K_SPLIT_SELECTOR",
        },
        "predictions": predictions,
        "source_evidence": evidence,
        "caveats": [
            "No build or new GPU run was performed for R191.",
            "The source proves the selected wrapper path and the reference native tile; it does not prove that hipBLASLt offers a K-split algorithm for N=978.",
            "The four-way K-split prediction is an explicit ideal model with zero fixup overhead, not a measured recovery.",
            "The reference config header is vendored at the named reference HEAD; git authorship is unchanged.",
        ],
    }
    (OUT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    stamp = {
        "reference_head": "9ad28c31f576d14d681ab4880dea4d61ad112af1",
        "remote_diff_rc": 0,
        "files": {
            str(path.relative_to(LOCAL)): {
                "md5": hashlib.md5(path.read_bytes()).hexdigest(),
                "sha256": sha256(path),
            }
            for path in sorted((LOCAL / "reference").rglob("*"))
            if path.is_file() and path.name != "source-stamp.json"
        },
    }
    (OUT / "reference").mkdir(parents=True, exist_ok=True)
    (OUT / "reference/source-stamp.json").write_text(
        json.dumps(stamp, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "status": analysis["status"],
                "k8192_decisions": algorithm_evidence["k8192_decisions"],
                "reference_workgroups": workgroups,
                "k_chunks": k_chunks,
                "predictions": {
                    key: value["expected_ms_per_pass_recovery"]
                    for key, value in predictions.items()
                    if key.startswith("R191-")
                },
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
