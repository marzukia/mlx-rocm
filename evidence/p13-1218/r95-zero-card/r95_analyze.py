#!/usr/bin/env python3
"""Generate the R95 zero-card schedule comparison and its arithmetic record."""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
LAYERS = 32
Q_L = 978
K_L = 978
OPS_PER_TILE_STAGE = 128
FLOPS_PER_OP = 2 * 16 * 16 * 16
BANKED_CAUSAL_GFLOP = 188.0512
OURS_MS = 35.297547
REFERENCE_MS = 3.5688409


def causal_tiles(query_length, kv_length, query_tile, kv_tile, head_groups):
    total = 0
    for q0 in range(0, query_length, query_tile):
        last_q = q0 + min(query_tile, query_length - q0) - 1
        max_k = (kv_length - query_length) + last_q
        count = (
            0
            if max_k < 0
            else min(math.ceil(kv_length / kv_tile), max_k // kv_tile + 1)
        )
        total += count
    return LAYERS * head_groups * total


def rate(gflop, milliseconds):
    return gflop / milliseconds


def main():
    ours_tiles = causal_tiles(Q_L, K_L, 64, 64, 24)
    reference_causal_tiles = causal_tiles(Q_L, K_L, 16, 64, 8)
    # The traced launch has qL=978, one sequence, and no kv_rows. The mask-scan
    # condition at fattn-common.cuh:1123 is false, so the reference schedules
    # the full square rather than the causal-skipped population.
    reference_raw_tiles = LAYERS * 8 * math.ceil(Q_L / 16) * math.ceil(K_L / 64)
    reference_valid_tiles = reference_raw_tiles * 3 // 4
    ours_gflop = ours_tiles * 2 * OPS_PER_TILE_STAGE * FLOPS_PER_OP / 1e9
    reference_raw_gflop = (
        reference_raw_tiles * 2 * OPS_PER_TILE_STAGE * FLOPS_PER_OP / 1e9
    )
    reference_valid_gflop = (
        reference_valid_tiles * 2 * OPS_PER_TILE_STAGE * FLOPS_PER_OP / 1e9
    )
    data = {
        "status": "R95_ZERO_CARD_FILE_READ",
        "ceiling": "UNCERTAIN",
        "first_line": "CEILING UNCERTAIN: per-tile matrix-core op counts are already comparable (128 WMMA ops per stage), but total scheduled work is not; the 5.30 vs 52.69 TFLOP/s gap is scheduling, pipelining, and mask/tile decomposition, not a proven instruction-count ceiling.",
        "basis": {
            "query_length": Q_L,
            "kv_length": K_L,
            "layers": LAYERS,
            "wmma_shape": "16x16x16",
            "flops_per_wmma": FLOPS_PER_OP,
            "ops_per_tile_per_stage": OPS_PER_TILE_STAGE,
            "tile_count_note": "Counts are source-loop tile iterations across 32 layers, not kernel launches; raw counts include boundary and GQA padding.",
            "reference_mask_scan": "NOT_ACTIVE: qL=978, one sequence, kv_rows=null; fattn-common.cuh:1123 requires a larger query or another sequence/list",
            "ours_mask": "causal block skip at flash_attention_wmma.hip:236-242",
            "reference_causal_tiles_context": reference_causal_tiles,
            "banked_causal_work_gflop_per_pass": BANKED_CAUSAL_GFLOP,
            "rate_unit_note": "GFLOP/ms = TFLOP/s.",
        },
        "schedule": {
            "ours": {
                "tile": "64 queries x 64 KV rows per query head, D=128",
                "threads": 128,
                "warps": 4,
                "ops_per_tile_per_stage": OPS_PER_TILE_STAGE,
                "causal_tiles_per_stage_32_layers": ours_tiles,
                "scheduled_gflop_both_stages": ours_gflop,
                "scheduled_rate_at_profiled_ms": rate(ours_gflop, OURS_MS),
                "banked_rate_at_profiled_ms": rate(BANKED_CAUSAL_GFLOP, OURS_MS),
                "measured_ms_per_pass": OURS_MS,
            },
            "reference": {
                "tile": "16 queries x 4 GQA columns x 64 KV rows, D=128; 3 valid query heads per group",
                "threads": 128,
                "warps": 4,
                "ops_per_tile_per_stage": OPS_PER_TILE_STAGE,
                "full_square_tiles_raw_per_stage_32_layers": reference_raw_tiles,
                "full_square_tiles_valid_3of4_per_stage_32_layers": reference_valid_tiles,
                "scheduled_gflop_raw_both_stages": reference_raw_gflop,
                "scheduled_gflop_valid_both_stages": reference_valid_gflop,
                "scheduled_rate_raw_at_prefill_ms": rate(
                    reference_raw_gflop, REFERENCE_MS
                ),
                "scheduled_rate_valid_at_prefill_ms": rate(
                    reference_valid_gflop, REFERENCE_MS
                ),
                "banked_rate_at_prefill_ms": rate(BANKED_CAUSAL_GFLOP, REFERENCE_MS),
                "measured_ms_per_pass": REFERENCE_MS,
            },
        },
        "structural_difference": "Keep S/P in registers across softmax and P@V, eliminating the global-scratch S store and scalar P conversion round trip.",
        "prediction": "With the same 128 ops/tile and causal schedule, a register-resident S/P candidate reaches below 28.24 ms/pass with a bit-exact unprofiled gate; at or above that line the scheduling-only hypothesis is rejected.",
        "cheapest_test": "0 card minutes for this paper; if ordered, budget 5 card minutes (4 build + 1 paired phi4 run), with actual build duration unknown until the R96 stamp exists.",
        "source_provenance": {
            "ours": "mlx/backend/rocm/flash_attention_wmma.hip",
            "reference": "$HOME/projects/attport/ref-src/",
            "reference_primitives": "$HOME/work/b97/src/mmq/mma.cuh",
            "trace_basis": "evidence/p13-1218/r92-zero-card/terminal.md and evidence/p13-1218/r94-attempt1/r94-results.json",
        },
    }
    (OUT / "r95-analysis.json").write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n"
    )
    ours = data["schedule"]["ours"]
    ref = data["schedule"]["reference"]
    text = f"""# R95 zero-card kernel-schedule comparison

{data['first_line']}

STATUS: R95_ZERO_CARD_FILE_READ. No card run, build, PR merge, decode, answer-key change, vLLM touch, or anchor change. The ceiling is uncertain; attention is parked after this paper.

## (i) Inner schedule at file:line

- OURS: `mlx/backend/rocm/flash_attention_wmma.hip:113-150` fixes BM=64, BN=64, WT=16 and a 128-thread/four-warp RDNA block; `:633-640` forms the grid. `:188-196` declares 16x16x16 rocWMMA A/B and f32 accumulator fragments. `:271-286` issues QK and `:493-501` issues P@V: 4 N-tiles x 8 D-tiles x 4 waves = 128 WMMA ops per stage per full tile. `:293-300` stores S to global scratch; `:314-369` runs cooperative wave-32 online softmax with shuffle reductions; `:405-435` rescales O through LDS; `:513-550` stores O fragments, normalizes scalar rows, and writes global output.
- REFERENCE: `ref-src/fattn-mma-f16.cuh:151-154` selects the traced D=128, ncols=64 RDNA config: 128 threads/four warps, 64 KV rows per rescale, Q-in-register. `:1150-1156` defines custom `tile<16,8,half2>` A/B and `tile<16,16,float>` KQ fragments; `:673-716` issues QK and `:1028-1064` issues VKQ. The 32x8 VKQ A tile is split into two 16x16x16 instructions by `mma.cuh:1261-1272`, giving 128 ops per stage per full 64x64-query-head tile. `:761-918` runs register/warp-shuffle softmax reductions and `:1404-1429` reduces partial row sums; `:1510-1780` converts VKQ fragments through shared tiles, divides by rowsum, and writes `dstk`.

## (ii) ONE structural difference

A rewrite candidate keeps S/P in registers across softmax and P@V, eliminating the global-scratch S store and scalar P conversion round trip; tile shape and the 128-op stage count stay fixed.

## (iii) Arithmetic and rate basis

Each 16x16x16 WMMA op is {FLOPS_PER_OP} FLOP. Raw source-loop counts include boundary and GQA padding and are not kernel-launch counts:

- OURS: {ours_tiles:,} causal tiles/stage across 32 layers x 2 stages x 128 ops = {ours_gflop:.6f} GFLOP scheduled; at {OURS_MS} ms this is {rate(ours_gflop, OURS_MS):.4f} TFLOP/s raw scheduled. On the banked causal-work ruler, {BANKED_CAUSAL_GFLOP} GFLOP / {OURS_MS} ms = {rate(BANKED_CAUSAL_GFLOP, OURS_MS):.4f} TFLOP/s, the ordered 5.30 post-R94 class.
- REFERENCE: the mask-scan condition is false for this launch (`fattn-common.cuh:1123`: qL=978, one sequence, no `kv_rows`), so the full square is scheduled. {reference_raw_tiles:,} raw tiles/stage across 32 layers x 2 stages x 128 ops = {reference_raw_gflop:.6f} GFLOP; at {REFERENCE_MS} ms this is {rate(reference_raw_gflop, REFERENCE_MS):.4f} TFLOP/s raw. The 3-valid-of-4 GQA population gives {reference_valid_tiles:,} tiles and {reference_valid_gflop:.6f} GFLOP, or {rate(reference_valid_gflop, REFERENCE_MS):.4f} TFLOP/s. On the same banked causal-work ruler, {BANKED_CAUSAL_GFLOP} GFLOP / {REFERENCE_MS} ms = {rate(BANKED_CAUSAL_GFLOP, REFERENCE_MS):.4f} TFLOP/s, the 52.69 reference class.

The per-tile instruction counts are comparable; total scheduled work and rates are not. The reference full-square schedule and ours' causal block skip are different work populations, so padding, masking, tile decomposition, and pipelining all prevent an op-count-only ceiling claim.

## (iv) Discriminating prediction and cheapest test

{data['prediction']}

{data['cheapest_test']} No fourth attention round follows this paper; the matrix leg is the next campaign item if Cloudy accepts the uncertain ceiling.
"""
    (OUT / "terminal.md").write_text(text)
    print(
        json.dumps(
            {
                "status": data["status"],
                "ours_tiles": ours_tiles,
                "reference_raw_tiles": reference_raw_tiles,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
