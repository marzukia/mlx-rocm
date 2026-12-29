#!/usr/bin/env python3
"""R27 no-card attention inner-loop family pricing from banked evidence."""

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
E = REPO / "evidence/p13-1218"


def load(relative):
    return json.loads((E / relative).read_text())


def traffic_ms(bytes_per_chunk):
    # R15's Cloudy-supplied workgroup/chunk/layer counts and bandwidth input.
    return bytes_per_chunk * 384 * 7.6 * 32 / 1.79e12 * 1000


def main():
    r25 = load("r25-structural-read/analysis.json")
    r16 = load("r16-parallel-decomposition/r16_price.json")
    r19 = load("r19-split-key-read/r19_price.json")
    r18 = load("r18-card/wall/paired-wall-analysis.json")
    own_deficit = r25["r22_reprice"]["read_input_deficit_ms"]
    current_range = r25["r22_reprice"]["current_build_deficit_range_ms"]
    full_s_v_k = traffic_ms(131072)
    full_s_global = traffic_ms(81920)
    global_v_prefetch = traffic_ms(32768)
    one_dw_slice = traffic_ms(16384)
    members = [
        {
            "id": "a-kv-lds-staging",
            "member": "How K/V tiles reach LDS/registers: packed read versus full-width staging",
            "price_ms": full_s_v_k,
            "price_basis": "R15 full S+V+K bandwidth-equivalent traffic; global V prefetch and one-DW components are also printed",
            "component_prices_ms": {
                "global_v_prefetch": global_v_prefetch,
                "one_dw_slice": one_dw_slice,
            },
            "status": (
                "PRICED_SHORT_UNBUILT" if full_s_v_k < 8 else "BUILD_CANDIDATE_UNBUILT"
            ),
            "discriminating_prediction": "A global V double buffer can hide no more than 1.710 ms of V round-trip traffic; the full S+V+K member remains below 8 ms before occupancy cost.",
            "source": "evidence/p13-1218/r15-memory-read/read.md",
        },
        {
            "id": "b-accumulation-fragment",
            "member": "Accumulation form and fragment count at frozen 16384 B LDS and 4 blocks/CU",
            "price_ms": r16["pricing"]["linear_block_scaling_saving_ms"],
            "price_basis": "R16 BM=128 linear block-scaling ceiling; reference-rate parity is context only",
            "reference_parity_ms": r16["pricing"][
                "reference_rate_parity_ceiling_saving_ms"
            ],
            "status": (
                "BUILD_CANDIDATE_UNBUILT"
                if r16["pricing"]["linear_block_scaling_saving_ms"] >= 8
                else "PRICED_SHORT_UNBUILT"
            ),
            "discriminating_prediction": "At frozen 16384 B LDS and 4 blocks/CU, BM=128 halves workgroups from 384 to 192; linear scaling predicts 13.860 ms while output pins must remain exact.",
            "source": "evidence/p13-1218/r16-parallel-decomposition/r16_price.json",
        },
        {
            "id": "c-online-softmax-rescale",
            "member": "Online-softmax rescale pass and its named barrier class",
            "price_ms": full_s_v_k,
            "price_basis": "R15 full S+V+K barrier-traffic ceiling; R19 split combine component is printed separately",
            "component_prices_ms": {
                "split_combine_with_partial_writes": r19["with_partial_writes_ms"],
                "combine_read_final_write": r19["combine_read_final_write_ms"],
            },
            "status": (
                "PRICED_SHORT_UNBUILT" if full_s_v_k < 8 else "BUILD_CANDIDATE_UNBUILT"
            ),
            "discriminating_prediction": "A split-key combine with two partial O/meta states costs 0.980836398 ms; the full S+V+K barrier traffic is 6.838 ms, so rescale alone is PRICED_SHORT.",
            "source": "evidence/p13-1218/r15-memory-read/read.md and evidence/p13-1218/r19-split-key-read/r19_price.json",
        },
        {
            "id": "d-output-store-width",
            "member": "Output store width and its traffic",
            "price_ms": full_s_global,
            "price_basis": "R15 full-tile S_global traffic ceiling; R19 final normalized write is context",
            "component_prices_ms": {
                "final_normalized_write": r19["combine_read_final_write_ms"],
                "split_combine_with_partial_writes": r19["with_partial_writes_ms"],
            },
            "status": (
                "PRICED_SHORT_UNBUILT"
                if full_s_global < 8
                else "BUILD_CANDIDATE_UNBUILT"
            ),
            "discriminating_prediction": "Full-tile S_global traffic is 4.274 ms bandwidth-equivalent and the final normalized write is 0.544897287 ms, so output-width reduction is PRICED_SHORT.",
            "source": "evidence/p13-1218/r15-memory-read/read.md and evidence/p13-1218/r19-split-key-read/r19_price.json",
        },
        {
            "id": "e-wave-scheduling-persistent",
            "member": "Wave scheduling and persistent-workgroup form",
            "price_ms": r19["priced_saving_ms"],
            "price_basis": "R19 split=2 priced saving; prior R18/R20b measured walls are negative context, not closure",
            "prior_measured_context_ms": {
                "r18_median_paired_saving": r18["median_paired_saving_ms"],
                "r20b_split2_wall": 1.319705042988062,
                "r20b_split4_wall": 1.9120610086247325,
            },
            "status": (
                "BUILD_CANDIDATE_UNBUILT"
                if r19["priced_saving_ms"] >= 8
                else "PRICED_SHORT_UNBUILT"
            ),
            "discriminating_prediction": "Split=2 persistent workgroups price 12.879163602 ms; prior split walls of 1.319705 and 1.912061 ms are measured negative context, not closure.",
            "source": "evidence/p13-1218/r19-split-key-read/r19_price.json and evidence/p13-1218/r20b-card/RESULTS.md",
        },
    ]
    for member in members:
        member["measured_candidate"] = None
        member["closure"] = "UNBUILT_NO_MEMBER_CLOSES_UNBUILT"
    result = {
        "status": "FILE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; R27_INNER_LOOP_FAMILY_PRICED",
        "class_ceiling": {
            "read_input_deficit_ms": own_deficit,
            "current_build_range_ms": current_range,
            "gate_need_ms": 17.80,
            "member_bar_ms": 8.0,
            "label": "CEILING_CONTEXT_FULL_CLOSURE_NOT_SAVING",
        },
        "closure_rule": "NO_MEMBER_CLOSES_UNBUILT",
        "members": members,
        "provenance": {
            "r25": "evidence/p13-1218/r25-structural-read/analysis.json",
            "r15": "evidence/p13-1218/r15-memory-read/read.md",
            "r16": "evidence/p13-1218/r16-parallel-decomposition/r16_price.json",
            "r18": "evidence/p13-1218/r18-card/wall/paired-wall-analysis.json",
            "r19": "evidence/p13-1218/r19-split-key-read/r19_price.json",
            "r20b": "evidence/p13-1218/r20b-card/RESULTS.md",
        },
        "caveats": [
            "Bandwidth-equivalent prices use R15's Cloudy-supplied 1.79 TB/s and workgroup/chunk/layer inputs; they are not new kernel measurements.",
            "Prior built negatives are context and do not close a new R27 member.",
            "No speed sentence, anchor percentage, build, PR, merge, or new GPU run is claimed.",
        ],
    }
    (OUT / "analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R27 attention inner-loop family read — no card",
        "",
        "STATUS: FILE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; R27_INNER_LOOP_FAMILY_PRICED.",
        "",
        f"CLASS CEILING: read-input deficit={own_deficit:.9f} ms; current-build range={current_range[0]:.9f}-{current_range[1]:.9f} ms; gate need=17.80 ms; member bar=8.0 ms. Label=CEILING_CONTEXT_FULL_CLOSURE_NOT_SAVING.",
        "",
        "CLOSURE RULE: NO_MEMBER_CLOSES_UNBUILT. Every member has measured_candidate=NONE and closure=UNBUILT_NO_MEMBER_CLOSES_UNBUILT.",
        "",
    ]
    for member in members:
        lines.append(
            f"- {member['id']}: {member['member']}. price_ms={member['price_ms']:.9f}; status={member['status']}; basis={member['price_basis']}. PREDICTION: {member['discriminating_prediction']} Source: {member['source']}."
        )
        if member.get("component_prices_ms"):
            lines.append(
                f"  Components: {json.dumps(member['component_prices_ms'], sort_keys=True)}."
            )
        if member.get("reference_parity_ms") is not None:
            lines.append(
                f"  Reference parity context: {member['reference_parity_ms']:.9f} ms."
            )
        if member.get("prior_measured_context_ms"):
            lines.append(
                f"  Prior measured context: {json.dumps(member['prior_measured_context_ms'], sort_keys=True)}."
            )
    lines += [
        "",
        "R22 IDENTITY: the earlier launch-reduction multiplication is not a ceiling. The reference uses more launches, so the deficit is per-launch duration. R22's two-launch reference-shaped form is withdrawn for inner-loop re-arguing.",
        "",
        "CAVEATS: bandwidth-equivalent prices use R15's Cloudy-supplied 1.79 TB/s and workgroup/chunk/layer inputs; they are not new kernel measurements. Prior built negatives are context and do not close a new R27 member. No speed sentence, anchor percentage, build, PR, merge, or new GPU run is claimed.",
        "",
    ]
    (OUT / "read.md").write_text("\n".join(lines))
    (OUT / "terminal.md").write_text(
        "# R27 terminal\n\nSTATUS: FILE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; NO_MEMBER_CLOSES_UNBUILT.\n\n"
        + "\n".join(
            f"- {m['id']}: price_ms={m['price_ms']:.9f}; status={m['status']}."
            for m in members
        )
        + "\n\nNo speed sentence or anchor percentage is issued.\n"
    )
    for member in members:
        print(
            f"R27_MEMBER {member['id']} price_ms={member['price_ms']:.9f} status={member['status']}"
        )
    print(f"R27_CLASS_DEFICIT_MS {own_deficit:.9f}")


if __name__ == "__main__":
    main()
