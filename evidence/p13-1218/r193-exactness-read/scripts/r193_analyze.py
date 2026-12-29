#!/usr/bin/env python3
"""Build the deterministic R193 file-only evidence packet."""

import hashlib
import html
import json
import math
import sys
from pathlib import Path

SOURCE_HEAD = "0be103d1eab70736ca2d424ebb7d0e6abe6b5aa2"
WHEEL_MD5 = "a88cdbbfe172c16a45470531e94c22ef"
SOURCE_REL = "mlx/backend/rocm/flash_attention_wmma.hip"
R192_REL = "evidence/p13-1218/r192-retile-card/attempt1/analysis.json"
R192_RETILE_LOG_REL = (
    "evidence/p13-1218/r192-retile-card/attempt1/logs/03-retile-unprofiled.log"
)
R192_CONTROL_LOG_REL = (
    "evidence/p13-1218/r192-retile-card/attempt1/logs/04-control-unprofiled.log"
)
R40T_REL = "evidence/p13-1218/r40t-retile-gate/sweep/analysis.json"
R40T_CONTROL_REL = "evidence/p13-1218/r40t-retile-gate/results/analysis.json"
R134_REL = "evidence/p13-1218/r134-recursion/analysis-attempt2/summary.json"
R136_REL = "evidence/p13-1218/r136-operand/run/analysis/summary.json"
R165_REL = "evidence/p13-1218/r165-register-mapping/result.json"
R142_REL = "evidence/p13-1218/r142-window/terminal.md"
R144_REL = "evidence/p13-1218/r144-window/terminal.md"


def digest(path):
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            md5.update(chunk)
            sha.update(chunk)
    return {"md5": md5.hexdigest(), "sha256": sha.hexdigest()}


def load(root, rel):
    return json.loads((root / rel).read_text())


def rescale_fields(root, rel):
    for line in (root / rel).read_text().splitlines():
        if "[rescale-batch]" not in line:
            continue
        fields = {}
        for key in ("requested_batch", "staging_bytes", "rounds"):
            marker = key + "="
            fields[key] = int(line.split(marker, 1)[1].split()[0])
        return fields
    raise RuntimeError(f"missing rescale-batch line in {rel}")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def source_excerpt(source):
    lines = source.read_text().splitlines()
    ranges = [
        (95, 105),
        (110, 150),
        (186, 204),
        (443, 457),
        (464, 518),
        (547, 606),
        (616, 677),
        (684, 743),
        (930, 945),
        (983, 1031),
        (1163, 1172),
    ]
    out = ["# R193 source excerpt; line numbers are from the execution source", ""]
    for first, last in ranges:
        out.append(f"## lines {first}-{last}")
        out.extend(
            f"{number}: {lines[number - 1]}" for number in range(first, last + 1)
        )
        out.append("")
    return "\n".join(out)


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r193_analyze.py REPO_ROOT OUTPUT_DIR")
    root = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = root / SOURCE_REL
    r192 = load(root, R192_REL)
    r40t = load(root, R40T_REL)
    r40t_control = load(root, R40T_CONTROL_REL)
    r134 = load(root, R134_REL)
    r136 = load(root, R136_REL)
    r165 = load(root, R165_REL)
    unprofiled = r192["numerical_delta"]["unprofiled"]
    profiled = r192["numerical_delta"]["profiled"]
    retile_rescale = rescale_fields(root, R192_RETILE_LOG_REL)
    control_rescale = rescale_fields(root, R192_CONTROL_LOG_REL)
    if retile_rescale != control_rescale:
        raise RuntimeError("R192 rescale fields differ")
    k_blocks_default = math.ceil(978 / 64)
    k_blocks_retile = math.ceil(978 / 32)
    row_tiles_retile = math.ceil(977 / 32)
    cases = {case["case"]: case for case in r40t["cases"]}
    r134_summary = [
        {key: item[key] for key in ("case", "first_divergence", "beyond_floor_counts")}
        for item in r134
    ]
    r136_summary = [
        {
            "case": item["case"],
            "candidate_read": item["candidate_read"],
            "staged_v_mismatch_count": item["staged_v"]["mismatch_count"],
            "accumulator_beyond_floor_count": item["accumulator_tile"][
                "beyond_floor_count"
            ],
            "fragment_to_tile_unmatched_count": item["fragment_to_tile"][
                "unmatched_count"
            ],
        }
        for item in r136
    ]
    input_rels = [
        SOURCE_REL,
        R192_REL,
        R192_RETILE_LOG_REL,
        R192_CONTROL_LOG_REL,
        R40T_REL,
        R40T_CONTROL_REL,
        R134_REL,
        R136_REL,
        R165_REL,
        R142_REL,
        R144_REL,
    ]
    input_digests = {rel: digest(root / rel) for rel in input_rels}
    write_json(out / "input-digests.json", input_digests)
    (out / "source-excerpt.hip").write_text(source_excerpt(source))
    analysis = {
        "status": "FILE_ONLY_SOURCE_READ_COMPLETE",
        "controls": {
            "build": "NOT_RUN",
            "gpu_run": "NOT_RUN",
            "card": "NONE",
            "decode": "FROZEN",
            "pr": "NOT_RUN",
            "merge": "NOT_RUN",
            "vllm": "UNTOUCHED",
            "anchor": "UNCHANGED",
        },
        "basis": {
            "record_branch": "candidate/r116-retile",
            "execution_source_head": SOURCE_HEAD,
            "source_sha256": input_digests[SOURCE_REL]["sha256"],
            "wheel_md5": WHEEL_MD5,
            "r192_analysis": R192_REL,
        },
        "finding": {
            "label": "RETILE_ROUTE_CLOSED_ON_EVIDENCE",
            "mechanism": "CONFIGURATION_DEPENDENT_ACCUMULATION_ORDER",
            "primary_candidate": "(a) K-block online-softmax reduction order",
            "secondary_candidate": "(c) D-chunk accumulation order",
            "not_sufficient": "(b) +4 padding and the rescale allocation fields",
            "primary_campaign": "K=8192",
            "statement": "No named single-cause partial change is proven to restore score equality while keeping the current 32x32x64 retile. The source shows a configuration-dependent accumulation contract at the K-block, D-chunk, online-softmax, and P@V loops. The retile route is closed on evidence, and K=8192 is the primary campaign.",
        },
        "source_sites": [
            "mlx/backend/rocm/flash_attention_wmma.hip:95-105 zeroes load_tile padding",
            "mlx/backend/rocm/flash_attention_wmma.hip:137-148 selects DW, D chunks, and retile pads",
            "mlx/backend/rocm/flash_attention_wmma.hip:443-447 sizes and advances the K-block loop by BLOCK_N",
            "mlx/backend/rocm/flash_attention_wmma.hip:473-518 accumulates QK over D chunks",
            "mlx/backend/rocm/flash_attention_wmma.hip:547-606 updates online-softmax state per K block",
            "mlx/backend/rocm/flash_attention_wmma.hip:632-677 rescales O accumulators per K block",
            "mlx/backend/rocm/flash_attention_wmma.hip:720-743 accumulates P@V over D chunks",
            "mlx/backend/rocm/flash_attention_wmma.hip:930-945 sizes retile shared memory",
            "mlx/backend/rocm/flash_attention_wmma.hip:983-1031 selects default and retile host geometry",
            "mlx/backend/rocm/flash_attention_wmma.hip:1163-1172 instantiates the 32x32x64 retile kernel",
        ],
        "computed": {
            "kL_978_default_BN64_blocks": k_blocks_default,
            "kL_978_retile_BN32_blocks": k_blocks_retile,
            "qL_977_retile_M32_row_tiles": row_tiles_retile,
            "qL_977_retile_workgroups_at_24_heads": 24 * row_tiles_retile,
            "r192_rescale_fields": {
                **retile_rescale,
                "control_and_retile_printed_same": True,
            },
        },
        "candidate_causes": [
            {
                "id": "a",
                "name": "rescale / online-softmax batching",
                "assessment": "PRIMARY_DEFECT",
                "evidence": [
                    "The retile launch changes BLOCK_N from 64 to 32 at lines 1006 and 1167-1169.",
                    "The K loop at lines 443-447 and the online-softmax update at lines 547-606 therefore run a different number of reduction boundaries.",
                    "R192 prints the same requested_batch=4, staging_bytes=10240, and rounds=2 for control and retile, so those allocation fields do not explain the score move.",
                ],
                "smallest_partial_change": "Change the logical K tile from 32 to 64 and update the launch, grid, padding, and shared-memory contracts together.",
                "discriminating_prediction": "If this is the defect, a contract-consistent 32x64x64 build must make the unprofiled logits checksum equal the control before any profiled leg.",
                "tile_shape_to_build": "32x64x64",
                "status": "NOT_MEASURED",
            },
            {
                "id": "b",
                "name": "K/V and score padding",
                "assessment": "NOT_SUFFICIENT",
                "evidence": [
                    "load_tile zeroes padding columns at lines 95-105.",
                    "WMMA loads use explicit Q_PAD, KV_PAD, S_PAD, and P_PAD leading dimensions at lines 501-514 and 739-743.",
                    "The banked R124 and R40t padding-repair sweeps still have eight launched failures, so padding restoration did not restore bitwise equality.",
                ],
                "smallest_partial_change": "Remove only the +4 padding while leaving the 32x32x64 tile, K loop, D chunks, and rescale path unchanged.",
                "discriminating_prediction": "If padding alone is the defect, that unpadded 32x32x64 build must make the unprofiled logits checksum equal the control.",
                "tile_shape_to_build": "32x32x64 with unpadded strides",
                "status": "NOT_MEASURED",
            },
            {
                "id": "c",
                "name": "D-chunking",
                "assessment": "NOT_PROVEN_SOLE_CAUSE",
                "evidence": [
                    "The retile host selects dw_max=64 at line 1008 and the launch hardcodes BLOCK_DW=64 at lines 1167-1169, while the default selects 128.",
                    "The QK loop at lines 473-518 and the P@V loop at lines 720-743 carry accumulators across D chunks.",
                    "The R165 source read qualifies a correct 64-wide two-chunk build as capable of reproducing reference words, so chunking alone is not a sufficient named explanation.",
                ],
                "smallest_partial_change": "Make a contract-consistent 32x32x128 instantiation and update the host dw_max, launch template, and smem helper together.",
                "discriminating_prediction": "If D chunking alone is the defect, that 32x32x128 build must make the unprofiled logits checksum equal the control.",
                "tile_shape_to_build": "32x32x128 with matching host allocation",
                "status": "NOT_MEASURED",
            },
        ],
        "r192_evidence": {
            "profiled_changed_elements": profiled["changed_elements"],
            "profiled_max_abs_delta": profiled["max_abs_delta"],
            "unprofiled_changed_elements": unprofiled["changed_elements"],
            "unprofiled_total_elements": unprofiled["total_elements"],
            "unprofiled_max_abs_delta": unprofiled["max_abs_delta"],
            "unprofiled_control_logits_sha256": unprofiled["control_logits_sha256"],
            "unprofiled_retile_logits_sha256": unprofiled["retile_logits_sha256"],
        },
        "r40t_evidence": {
            "same_wheel": r40t["same_wheel"],
            "all_input_digests_match": r40t["all_input_digests_match"],
            "flag0_assertion": r40t_control["environment_assertions"]["flag0"],
            "selected_cases": [
                {key: cases[name][key] for key in ("case", "input_shapes")}
                | {
                    "bitwise_equal": cases[name]["difference"]["bitwise_equal"],
                    "max_abs": cases[name]["difference"]["max_abs"],
                }
                for name in ("rows32", "rows64", "d64", "d128")
            ],
        },
        "prior_diagnostic_pointers": {
            "r134_first_divergence": r134_summary,
            "r136_fragment_and_operand_read": r136_summary,
            "r142_terminal": R142_REL,
            "r144_terminal": R144_REL,
            "r165_qualification": r165["answer"]["qualification"],
        },
        "conclusion": "The retile route is closed on evidence. No candidate build or score screen has run, so every restoring shape remains a discriminating prediction rather than a measured result. The next campaign is K=8192, and any future configuration-level candidate must pass the unprofiled score-equality screen before a profiled leg.",
        "no_speed_sentence": True,
    }
    write_json(out / "analysis.json", analysis)
    terminal = f"""# R193 terminal

STATUS=FILE_ONLY_SOURCE_READ_COMPLETE; BUILD=NOT_RUN; GPU_RUN=NOT_RUN; CARD=NONE; DECODE=FROZEN; PR=NOT_RUN; MERGE=NOT_RUN; VLLM=UNTOUCHED; ANCHOR=UNCHANGED.
BASIS=source_head={SOURCE_HEAD}; source_sha256={input_digests[SOURCE_REL]["sha256"]}; wheel_md5={WHEEL_MD5}; record_branch=candidate/r116-retile.
FINDING=RETILE_ROUTE_CLOSED_ON_EVIDENCE; MECHANISM=CONFIGURATION_DEPENDENT_ACCUMULATION_ORDER; PRIMARY_CAMPAIGN=K_8192.
PRIMARY_SITES=mlx/backend/rocm/flash_attention_wmma.hip:443-447,473-518,547-606,632-677,720-743,983-1031,1163-1172.
R192_UNPROFILED=changed_elements={unprofiled["changed_elements"]}/{unprofiled["total_elements"]}; max_abs_delta={unprofiled["max_abs_delta"]}; control_sha256={unprofiled["control_logits_sha256"]}; retile_sha256={unprofiled["retile_logits_sha256"]}.
PREDICTION_A=NOT_MEASURED; change=logical_K_tile_32_to_64_with_matching_contracts; tile_shape=32x64x64; expected=unprofiled_logits_checksum_matches_control.
PREDICTION_B=NOT_MEASURED; change=remove_plus4_padding_only; tile_shape=32x32x64_unpadded; expected=unprofiled_logits_checksum_matches_control.
PREDICTION_C=NOT_MEASURED; change=contract_consistent_BLOCK_DW_128; tile_shape=32x32x128; expected=unprofiled_logits_checksum_matches_control.
CONCLUSION=No named single-cause partial change is proven to restore score equality while keeping the current 32x32x64 retile. The retile route is closed on evidence and K=8192 is primary.
NO_SPEED_SENTENCE; no card, build, GPU run, PR, merge, board relabel, anchor change, or vLLM operation.
"""
    (out / "terminal.md").write_text(terminal)
    order = """# R193 order

Cloudy's R192 ruling at evidence/p13-1218/r192-retile-card/RULING-4268.md orders a file-only exactness read. The read must name a mechanism at file:line, give one discriminating prediction for each of rescale/online-softmax batching, K/V padding, and D-chunking, and cite the opened lines. No card, build, PR, merge, board relabel, anchor change, or vLLM operation is authorized. Decode remains FROZEN.
"""
    (out / "ORDER.md").write_text(order)
    provenance = f"""# R193 provenance

RECORD_BRANCH=candidate/r116-retile
EXECUTION_SOURCE_HEAD={SOURCE_HEAD}
SOURCE_FILE={SOURCE_REL}
SOURCE_SHA256={input_digests[SOURCE_REL]["sha256"]}
WHEEL_MD5={WHEEL_MD5}
R192_ANALYSIS={R192_REL}
R40T_SWEEP={R40T_REL}
R134_DIAGNOSTIC={R134_REL}
R136_DIAGNOSTIC={R136_REL}
R165_SOURCE_READ={R165_REL}
BUILD=NOT_RUN
GPU_RUN=NOT_RUN
DECODE=FROZEN
CARD=NONE
PR=NOT_RUN
MERGE=NOT_RUN
VLLM=UNTOUCHED

The analyzer reads existing banked artifacts and writes only this R193 packet. Personal identifiers are scrubbed in new file content and evidence paths only. Git authorship is not rewritten.
"""
    (out / "PROVENANCE.md").write_text(provenance)
    paragraphs = [
        "STATUS=FILE_ONLY_SOURCE_READ_COMPLETE. Decode is frozen. No card, build, GPU run, PR, merge, board relabel, anchor change, or vLLM operation was made.",
        "Finding: the retile route is closed on evidence. The named defect is configuration-dependent accumulation order, not the rescale allocation fields or the +4 padding alone. K=8192 is the primary campaign.",
        f"Source read: {SOURCE_REL} at execution head {SOURCE_HEAD}, SHA256 {input_digests[SOURCE_REL]['sha256']}. The exact opened lines are preserved in source-excerpt.hip.",
        "Primary mechanism: the retile launch changes the K tile from 64 to 32. The K loop and online-softmax update therefore cross a different number of floating-point reduction boundaries. R192 prints the same rescale batch, staging bytes, and rounds for control and retile, so those fields do not explain the score move.",
        "Candidate (a) prediction, not measured: a contract-consistent 32x64x64 build must make the unprofiled logits checksum equal the control before any profiled leg. Candidate (b) prediction, not measured: removing only the +4 padding must make that checksum equal if padding alone is the defect. Candidate (c) prediction, not measured: a contract-consistent 32x32x128 build must make that checksum equal if D chunking alone is the defect.",
        f"R192 evidence: unprofiled logits changed in {unprofiled['changed_elements']} of {unprofiled['total_elements']} elements, with maximum absolute delta {unprofiled['max_abs_delta']}. The banked R40t same-wheel sweep has rows32 bitwise equal and rows64 different; its flag0 environment assertion is preserved as a caveat.",
        "Prior diagnostics are context, not new measurements. R134 localizes the first beyond-floor value to partial O at k=0. R136 finds staged V matches while the accumulator tile remains beyond the floor. R142 and R144 retain the strict-sweep failures. R165 qualifies a correct two-chunk build rather than proving the current retile exact.",
        "Conclusion: no named single-cause partial change is proven to restore score equality while keeping the current 32x32x64 retile. Every restoring shape remains a discriminating prediction. Any future configuration-level candidate must pass the unprofiled score-equality screen before a profiled leg. No speed sentence is made.",
    ]
    report = '<!doctype html>\n<html><head><meta charset="utf-8"><title>R193 exactness read</title></head><body>\n<h1>R193 exactness read</h1>\n'
    report += "\n".join(f"<p>{html.escape(text)}</p>\n" for text in paragraphs)
    report += "</body></html>\n"
    (out / "report.html").write_text(report)
    print(
        json.dumps(
            {
                "status": analysis["status"],
                "finding": analysis["finding"]["label"],
                "inputs": len(input_digests),
                "output": str(out),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
