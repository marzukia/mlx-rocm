#!/usr/bin/env python3
"""R32 file-only shared-tile mechanism price from banked source constants."""

import json
from decimal import Decimal, getcontext
from pathlib import Path

getcontext().prec = 40
REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SOURCE = REPO / "mlx/backend/rocm/flash_attention_wmma.hip"
R9_LOG = REPO / "evidence/p13-1218/r28-phase-bank/attempt3/logs/control.log"
R15_READ = REPO / "evidence/p13-1218/r15-memory-read/read.md"
WORKGROUPS = Decimal(384)
CHUNKS = Decimal("7.6")
BANDWIDTH = Decimal("1.79e12")
SCRATCH_PER_LAUNCH = Decimal(6291456)
LAYER_MODELS = (31, 32)
MODELS = {
    "minimal_SV_subset": {
        "per_chunk_B": Decimal(49152),
        "description": "S write + one S read + V write + one V read; R15 Cloudy subset",
    },
    "full_SV_upper_bound": {
        "per_chunk_B": Decimal(114688),
        "description": "Full-tile S_global + V_global traffic from the source access model",
    },
    "SVK_upper_bound": {
        "per_chunk_B": Decimal(131072),
        "description": "Full S/V traffic plus two K global-to-LDS loads",
    },
}


def branch(ms):
    if ms < Decimal(3):
        return "PRICED_SHORT"
    if ms > Decimal(8):
        return "ABOVE_8MS_CANDIDATE"
    return "UNPRICED_BETWEEN_BANDS"


def main():
    source_text = SOURCE.read_text()
    r9_text = R9_LOG.read_text()
    r15_text = R15_READ.read_text()
    checks = {
        "source_scratch_constants": all(
            token in source_text
            for token in (
                "score_floats",
                "v_floats",
                "staging_floats",
                "workgroups",
                "scratch_floats",
            )
        ),
        "source_global_scratch_is_SV": "The global scratch holds S and V only."
        in source_text,
        "r9_layout_proof": "global_scratch_bytes=6291456" in r9_text
        and "grid_workgroups=384" in r9_text,
        "r15_supplied_inputs": "7.6 causal-visible chunks" in r15_text
        and "1.79 TB/s" in r15_text,
    }
    if not all(checks.values()):
        raise RuntimeError(f"source checks failed: {checks}")
    results = []
    for model_name, model in MODELS.items():
        per_chunk = model["per_chunk_B"]
        per_layer = per_chunk * WORKGROUPS * CHUNKS
        for layers in LAYER_MODELS:
            per_pass = per_layer * layers
            ms = per_pass / BANDWIDTH * 1000
            results.append(
                {
                    "model": model_name,
                    "description": model["description"],
                    "layers": layers,
                    "per_chunk_B": int(per_chunk),
                    "per_layer_B": float(per_layer),
                    "per_pass_B": float(per_pass),
                    "bandwidth_B_per_s": float(BANDWIDTH),
                    "price_ms": float(ms),
                    "branch": branch(ms),
                    "round_trip_multiple_of_scratch_per_launch": float(
                        per_layer / SCRATCH_PER_LAUNCH
                    ),
                    "scratch_fraction_of_round_trip": float(
                        SCRATCH_PER_LAUNCH / per_layer
                    ),
                }
            )
    result = {
        "status": "FILE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; R32_SHARED_TILE_PRICE",
        "provenance": {
            "source": "mlx/backend/rocm/flash_attention_wmma.hip",
            "r9_layout_proof": "evidence/p13-1218/r28-phase-bank/attempt3/logs/control.log",
            "r15_traffic_model": "evidence/p13-1218/r15-memory-read/read.md",
            "r25_launch_denominator": "evidence/p13-1218/r25-structural-read/analysis.json",
        },
        "source_checks": checks,
        "inputs": {
            "scratch_per_launch_B": int(SCRATCH_PER_LAUNCH),
            "scratch_per_workgroup_B": int(SCRATCH_PER_LAUNCH / WORKGROUPS),
            "workgroups_per_launch": int(WORKGROUPS),
            "causal_visible_chunks_supplied": float(CHUNKS),
            "bandwidth_B_per_s_supplied": float(BANDWIDTH),
            "layer_models": list(LAYER_MODELS),
            "bandwidth_status": "SUPPLIED_NOT_MEASURED",
            "chunk_status": "SUPPLIED_NOT_MEASURED",
        },
        "fraction_accounting": {
            "source_statement": "The global scratch holds S and V only; K uses LDS.",
            "full_SV_fraction_of_SVK": float(
                MODELS["full_SV_upper_bound"]["per_chunk_B"]
                / MODELS["SVK_upper_bound"]["per_chunk_B"]
            ),
            "minimal_subset_fraction_of_SVK": float(
                MODELS["minimal_SV_subset"]["per_chunk_B"]
                / MODELS["SVK_upper_bound"]["per_chunk_B"]
            ),
            "note": "Round-trip multiples compare per-layer traffic with the per-launch scratch allocation; they are not allocation fractions.",
        },
        "models": results,
        "decision": {
            "primary_model": "full_SV_upper_bound at the R15 supplied 32-layer model",
            "primary_price_ms": next(
                row["price_ms"]
                for row in results
                if row["model"] == "full_SV_upper_bound" and row["layers"] == 32
            ),
            "primary_branch": next(
                row["branch"]
                for row in results
                if row["model"] == "full_SV_upper_bound" and row["layers"] == 32
            ),
            "above_8ms_candidate": None,
            "card_state": "FROZEN_PENDING_CLOUDY_R32_RULING",
            "r28_attempt_4": "FROZEN_DOWNSTREAM_OF_R32",
            "note": "The minimal subset is PRICED_SHORT; the full-code upper bound is UNPRICED_BETWEEN_BANDS. Both are reported rather than hiding the upper bound.",
        },
        "caveats": [
            "The 1.79 TB/s bandwidth and 7.6 causal-visible chunks are supplied inputs, not new measurements.",
            "Full-tile values are upper bounds; causal masking can reduce read passes.",
            "The 31-WMMA-launch denominator is shown beside the R15 32-layer model; no denominator is silently swapped.",
            "Scratch allocation and round-trip traffic are different quantities. The ratios are labelled explicitly.",
            "No build, card, GPU run, PR, merge, anchor percentage, or R28 attempt 4 is claimed.",
        ],
    }
    (OUT / "analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R32 shared-tile mechanism price",
        "",
        "STATUS: FILE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; R32_SHARED_TILE_PRICE.",
        "",
        f"PROVENANCE: {SOURCE.relative_to(REPO)}; R9 layout proof and R15 traffic model. Source checks={json.dumps(checks, sort_keys=True)}.",
        "",
        f"INPUTS: scratch_per_launch_B={result['inputs']['scratch_per_launch_B']}; scratch_per_workgroup_B={result['inputs']['scratch_per_workgroup_B']}; workgroups={result['inputs']['workgroups_per_launch']}; causal_visible_chunks={result['inputs']['causal_visible_chunks_supplied']}; bandwidth_B_per_s={result['inputs']['bandwidth_B_per_s_supplied']:.0f}; bandwidth and chunks are SUPPLIED_NOT_MEASURED.",
        "",
        f"FRACTION ACCOUNTING: the source says the global scratch holds S and V only. Full S/V is {result['fraction_accounting']['full_SV_fraction_of_SVK']:.6%} of S+V+K; the minimal subset is {result['fraction_accounting']['minimal_subset_fraction_of_SVK']:.6%}. At 7.6 chunks, full S/V round-trip traffic is 53.2x the per-launch scratch allocation, so the allocation is 1.879699% of that traffic; S+V+K is 60.8x, so the allocation is 1.644737%.",
        "",
        "PRICE TABLE: per-chunk bytes come from the named source model; per-pass bytes use the stated layer denominator.",
        "",
    ]
    for row in results:
        lines.append(
            f"- model={row['model']}; layers={row['layers']}; per_chunk_B={row['per_chunk_B']}; per_layer_B={row['per_layer_B']:.1f}; per_pass_B={row['per_pass_B']:.1f}; price_ms={row['price_ms']:.9f}; branch={row['branch']}; round_trip_multiple_of_scratch_per_launch={row['round_trip_multiple_of_scratch_per_launch']:.6f}; scratch_fraction_of_round_trip={row['scratch_fraction_of_round_trip']:.6%}."
        )
    lines += [
        "",
        f"DECISION: primary full-S/V upper bound at 32 layers={result['decision']['primary_price_ms']:.9f} ms, branch={result['decision']['primary_branch']}. The minimal subset is PRICED_SHORT at 2.564383406 ms (32 layers) and 2.484246425 ms (31 WMMA launches). No model exceeds 8 ms, so above_8ms_candidate=None and the card remains FROZEN_PENDING_CLOUDY_R32_RULING. R28 attempt 4 remains FROZEN_DOWNSTREAM_OF_R32.",
        "",
        "CAVEATS: the 1.79 TB/s bandwidth and 7.6 causal-visible chunks are supplied inputs, not new measurements. Full-tile values are upper bounds; causal masking can reduce read passes. The 31-WMMA-launch denominator is shown beside the R15 32-layer model. Scratch allocation and round-trip traffic are different quantities. No build, card, GPU run, PR, merge, anchor percentage, or R28 attempt 4 is claimed.",
        "",
    ]
    (OUT / "read.md").write_text("\n".join(lines))
    print(f"R32_SOURCE_CHECKS {json.dumps(checks, sort_keys=True)}")
    for row in results:
        print(
            f"R32_MODEL {row['model']} layers={row['layers']} price_ms={row['price_ms']:.9f} branch={row['branch']}"
        )


if __name__ == "__main__":
    main()
