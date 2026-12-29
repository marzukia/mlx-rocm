#!/usr/bin/env python3
"""R30 file-only comparison for the unbuilt instruction/fragment member."""

import json
from decimal import Decimal
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
OUR_SOURCE = REPO / "mlx/backend/rocm/flash_attention_wmma.hip"
REFERENCE_SOURCE = REPO / "evidence/p13-1218/reference-source/fattn-mma-f16.cuh"
R22 = REPO / "evidence/p13-1218/r22-fragment-read/price.json"
R25 = REPO / "evidence/p13-1218/r25-structural-read/analysis.json"


def decimal(value):
    return Decimal(str(value))


def main():
    our_text = OUR_SOURCE.read_text()
    reference_text = REFERENCE_SOURCE.read_text()
    checks = {
        "our_global_scratch": "float* S_global = scratch" in our_text
        and "T* V_global = reinterpret_cast<T*>(S_global);" in our_text,
        "reference_shared_tiles": "extern __shared__ half2 tile_Q[];" in reference_text
        and "Q_in_reg" in reference_text,
    }
    if not all(checks.values()):
        raise RuntimeError(f"source checks failed: {checks}")
    r22 = json.loads(R22.read_text())
    r25 = json.loads(R25.read_text())
    our_class = decimal(r22["inputs"]["our_attention_ms"])
    reference_a = decimal(r22["inputs"]["reference_attention_ms"])
    our_route = decimal(r25["r22_reprice"]["wmma_median_ms"])
    reference_b = decimal(
        r25["r22_reprice"]["reference_route_crosscheck"]["reference_attention_ms"]
    )
    class_ceiling = our_class - reference_a
    route_ceiling = our_route - reference_b
    if class_ceiling != decimal(r22["derived"]["reference_rate_ceiling_saving_ms"]):
        raise RuntimeError("R22 retained ceiling does not reproduce")
    result = {
        "status": "FILE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; R30_UNBUILT_MEMBER_READ; PREDICTED_CEILING_CONTEXT_ONLY",
        "member": "instruction/fragment form",
        "member_state": "UNBUILT_NEVER_REFUTED_BY_MEASURED_NEGATIVE",
        "provenance": {
            "our_source": "mlx/backend/rocm/flash_attention_wmma.hip",
            "reference_source": "evidence/p13-1218/reference-source/fattn-mma-f16.cuh",
            "r22_inputs": "evidence/p13-1218/r22-fragment-read/price.json",
            "r25_analysis": "evidence/p13-1218/r25-structural-read/analysis.json",
            "reference_runtime_identity": "flash_attn_ext_f16<128,128,16,4>",
        },
        "source_checks": checks,
        "same_class": {
            "dtype_class": "16-bit floating point",
            "exact_dtype_labels": {"our_trace": "bf16", "reference_kernel": "f16"},
            "exact_dtype_match": False,
            "shape_class": "D=128 head dimension and 64-column tile class",
            "status": "SAME_16BIT_DTYPE_CLASS_NOT_BIT_EXACT_DTYPE",
        },
        "discriminating_difference": {
            "difference": "Global S/V scratch in our WMMA kernel versus shared K/V tiles in the reference form.",
            "our_evidence": "mlx/backend/rocm/flash_attention_wmma.hip:190-206,337-458,490-532",
            "reference_evidence": "evidence/p13-1218/reference-source/fattn-mma-f16.cuh:1234-1260",
            "scope": "ONE memory-hierarchy difference; no occupancy-only or launch-count explanation is claimed.",
        },
        "reference_total_reconciliation": {
            "value_a_ms": float(reference_a),
            "value_a_source": "R22 banked profiled-a class rollup",
            "value_b_ms": float(reference_b),
            "value_b_source": "R25 banked reference-route cross-check",
            "delta_ms": float(reference_b - reference_a),
            "status": "LABELED_NOT_SILENTLY_SWAPPED",
        },
        "prediction": {
            "retained_class_total_ceiling": {
                "our_numerator_ms": float(our_class),
                "reference_denominator_ms": float(reference_a),
                "predicted_ceiling_ms": float(class_ceiling),
                "status": "RETAINED_R22_CEILING_CONTEXT",
            },
            "measured_wmma_route_crosscheck": {
                "our_numerator_ms": float(our_route),
                "reference_denominator_ms": float(reference_b),
                "predicted_ceiling_ms": float(route_ceiling),
                "status": "CROSS_IMPLEMENTATION_CONTEXT_ONLY",
            },
            "gate_need_ms": 17.80,
            "member_bar_ms": 8.0,
            "member_bar_status": "LANE_GATE_NOT_OPERATOR_LINE",
            "measured_candidate": None,
        },
        "caveats": [
            "This is a source read, not a build or a new measurement.",
            "The exact dtype labels differ: our trace uses bf16 and the reference runtime identity uses f16.",
            "The two reference attention totals are retained as separately labelled inputs; their 0.015960999999999 ms difference is not hidden.",
            "The predicted values are ceilings or cross-implementation context, not an isolated saving from the one named difference.",
            "No anchor percentage, build, PR, merge, or R28 attempt 4 is claimed.",
        ],
    }
    (OUT / "analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    p = result["prediction"]
    lines = [
        "# R30 unbuilt-member source read",
        "",
        "STATUS: FILE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; R30_UNBUILT_MEMBER_READ; PREDICTED_CEILING_CONTEXT_ONLY.",
        "",
        f"PROVENANCE: our source {OUR_SOURCE.relative_to(REPO)}; reference source {REFERENCE_SOURCE.relative_to(REPO)}; R22 and R25 banked JSON inputs. Source checks={json.dumps(checks, sort_keys=True)}.",
        "",
        f"SAME CLASS: {result['same_class']['shape_class']}; dtype class={result['same_class']['dtype_class']}; exact dtype labels=bf16 versus f16; exact_dtype_match=False.",
        "",
        f"DISCRIMINATING DIFFERENCE: {result['discriminating_difference']['difference']} Our citations={result['discriminating_difference']['our_evidence']}; reference citations={result['discriminating_difference']['reference_evidence']}.",
        "",
        f"PREDICTED CEILING CONTEXT: retained class-total numerator={p['retained_class_total_ceiling']['our_numerator_ms']:.9f} ms minus reference denominator={p['retained_class_total_ceiling']['reference_denominator_ms']:.9f} ms gives {p['retained_class_total_ceiling']['predicted_ceiling_ms']:.9f} ms. The measured WMMA-route cross-check uses numerator={p['measured_wmma_route_crosscheck']['our_numerator_ms']:.9f} ms and denominator={p['measured_wmma_route_crosscheck']['reference_denominator_ms']:.9f} ms, giving {p['measured_wmma_route_crosscheck']['predicted_ceiling_ms']:.9f} ms against the retained {p['retained_class_total_ceiling']['predicted_ceiling_ms']:.9f} ms ceiling. Neither value is a measured candidate saving.",
        "",
        f"REFERENCE TOTAL RECONCILIATION: value A={result['reference_total_reconciliation']['value_a_ms']:.9f} ms from the R22 profiled-a class rollup; value B={result['reference_total_reconciliation']['value_b_ms']:.9f} ms from the R25 reference-route cross-check; delta={result['reference_total_reconciliation']['delta_ms']:.12f} ms. Both are labelled and neither is silently swapped.",
        "",
        f"MEMBER STATE: {result['member_state']}. The gate need is {p['gate_need_ms']:.2f} ms; the {p['member_bar_ms']:.1f} ms member bar is a lane gate, not an operator line.",
        "",
        "CAVEATS: this is a source read, not a build or a new measurement. The exact dtype labels differ. The predicted values are ceilings or cross-implementation context, not an isolated saving from the one named difference. No anchor percentage, build, PR, merge, or R28 attempt 4 is claimed.",
        "",
    ]
    (OUT / "read.md").write_text("\n".join(lines))
    print(f"R30_SOURCE_CHECKS {json.dumps(checks, sort_keys=True)}")
    print(f"R30_REFERENCE_DELTA_MS {reference_b - reference_a}")
    print(f"R30_CLASS_TOTAL_CEILING_MS {class_ceiling}")
    print(f"R30_WMMA_ROUTE_CEILING_MS {route_ceiling}")


if __name__ == "__main__":
    main()
