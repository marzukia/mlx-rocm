#!/usr/bin/env python3
"""Recompute the R166 D=128 LDS budget and finalize-reuse bound."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BM = BN = 64
DW = 64
CHUNKS = 2
ELEMENT_BYTES = 2
WT = 16
OT_PAD = 20
q_region = BM * DW * CHUNKS * ELEMENT_BYTES
kv_region = BN * DW * ELEMENT_BYTES
single_q = BM * DW * ELEMENT_BYTES
legal_total = single_q + kv_region
# Maximum finalize store address for D=256: wave=3, d=15, plus a 16x16
# fragment with ldm=20. The result is an upper bound on touched elements.
final_o_elements_d256 = 3 * WT * OT_PAD + 15 * WT + 15 * OT_PAD + 15 + 1
result = {
    "status": "R166_NO_CARD_LEGAL_ROUTE_BANKED",
    "source": "95e085ccac3b38eb863db3bffa9d80bf49b71322",
    "shape": {
        "D": 128,
        "BM": BM,
        "BN": BN,
        "DW": DW,
        "N_DCHUNKS": CHUNKS,
        "element_bytes": ELEMENT_BYTES,
    },
    "current": {
        "Q_region_bytes": q_region,
        "KV_region_bytes": kv_region,
        "global_scratch_and_register_state_dynamic_lds_bytes": 0,
        "total_dynamic_smem_bytes": q_region + kv_region,
    },
    "legal_change": {
        "description": "Stage one Q chunk at a time into one reused Q_sh region; retain the existing dc/d/n accumulation loops and KV_sh.",
        "single_Q_chunk_bytes": single_q,
        "KV_region_bytes": kv_region,
        "total_dynamic_smem_bytes": legal_total,
        "occupancy_query_blocks_per_cu_by_lds_proxy": 65536 // legal_total,
    },
    "finalize_reuse_check": {
        "source": "flash_attention_wmma.hip:551-557",
        "max_final_O_elements_at_D256": final_o_elements_d256,
        "max_final_O_bytes_at_D256": final_o_elements_d256 * 4,
        "fits_single_Q_chunk": final_o_elements_d256 * 4 <= single_q,
    },
    "prediction": {
        "blocks_per_cu": 4,
        "stream_sha": "3cb65cad26f0a517",
        "minimum_paired_wall_recovery_ms": 10,
        "illegal_shape_band_ms": [12.5, 17.9],
    },
}
(ROOT / "analysis.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
print(json.dumps(result, sort_keys=True))
