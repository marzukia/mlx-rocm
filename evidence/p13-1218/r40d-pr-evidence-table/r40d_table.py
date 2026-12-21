#!/usr/bin/env python3
"""Build the R40d PR evidence table from existing banks only."""
import json
import re
import sys
from pathlib import Path

FACE_MODELS = {
    "llama32-3b": "Llama-3.2-3B-Instruct",
    "phi4-mini": "Phi-4-mini",
    "mistral-7b": "Mistral-7B-Instruct-v0.3",
    "llama31-8b": "Llama-3.1-8B-Instruct",
    "gemma-4-e4b": "Gemma 4 E4B it",
    "qwen35-4b": "Qwen3.5-4B",
    "nemotron-e4b": "NVIDIA Nemotron 3.5 Bolt E4B",
}
CURRENT = {
    "build_commit": "38c5e1008189c281cd73e9cf6bc14a4d537adb01",
    "wheel_so_md5": "13c1b754a0fd6d7f36237f4529912d26",
    "record_bank_commit": "0d6ffe9e287603506117aef1442e083b1dbd9137",
    "ruling_commit": "124676de51c45ad0c124835033e8c9065f7bad28",
}
OLDER = {
    "build_commit": "302af976edfd968fb74879b793f2ef7651f8d93a",
    "wheel_so_md5": "d673edeaeae294fa9144e516dd30063d",
    "record_commit": "4ea7123e15200d6c35179af7b91cabd7c51a12b7",
}


def load(path):
    return json.loads(Path(path).read_text())


def percent(anchor_ms, wall_ms):
    return round(anchor_ms / wall_ms * 100, 6)


def bullet(row, fields):
    parts = [f"- {row['face']}:"]
    for field in fields:
        value = row.get(field, "NO_BANK_AT_CURRENT_BUILD")
        parts.append(f"{field}={json.dumps(value, sort_keys=True, separators=(',', ':'))}")
    return " ".join(parts)


def main():
    root = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2]).resolve()
    bank168 = load(root / "evidence/p13-1218/r168b-battery/analysis.json")
    anchor_doc = load(root / "harness/pins/llama-anchors-9070xt-1209.json")
    anchors = {row["model"]: row for row in anchor_doc["rows"]}
    reviewed = load(root / "evidence/p13-1218/r170-instrument/pins/output-pins-reviewed.json")
    figures = (root / "evidence/p13-1218/cope-1221a-adopted/figures.md").read_text()
    assert "qwen35-4b" in figures and "PIN-VINTAGE class" in figures
    r40 = load(out / "r40-input.json")
    round1 = load(root / "evidence/p13-1218/r168-lds16k/remote/results/round1-candidate.json")
    round2 = load(root / "evidence/p13-1218/r168-lds16k/remote/results/round2-candidate.json")

    current_rows = []
    for face in FACE_MODELS:
        row = {
            "face": face,
            "current_wall_ms": "NO_BANK_AT_CURRENT_BUILD",
            "current_percent_of_frozen_anchor": "NO_BANK_AT_CURRENT_BUILD",
            "wheel_so_md5": CURRENT["wheel_so_md5"],
            "build_commit": CURRENT["build_commit"],
            "record_bank_commit": CURRENT["record_bank_commit"],
            "attribution": "NO_BANK_AT_CURRENT_BUILD",
        }
        if face == "phi4-mini":
            groups = r40["wall_statistics"]["groups"]
            candidate_non_outlier = groups["candidate"]["pooled_median_non_outlier_reps_ms"]
            candidate_all_reps = groups["candidate"]["pooled_median_all_reps_ms"]
            anchor_ms = float(anchors[FACE_MODELS[face]]["prefill_ms"])
            round_medians = [
                r40["arms"]["round1-a2-candidate"]["median_wall_ms"],
                r40["arms"]["round2-a2-candidate"]["median_wall_ms"],
            ]
            row.update({
                "current_wall_ms": candidate_non_outlier,
                "current_percent_of_frozen_anchor": percent(anchor_ms, candidate_non_outlier),
                "all_reps_context_wall_ms": candidate_all_reps,
                "all_reps_context_percent_of_frozen_anchor": percent(anchor_ms, candidate_all_reps),
                "anchor_prefill_ms": anchor_ms,
                "percentage_basis": "frozen anchor prefill_ms / graded wall_ms * 100; graded reading wall; pooled candidate non-outlier; job_form=identity_run_gen_tokens_1",
                "attribution": "CURRENT_BUILD",
                "pin_vintage_flag": "NONE_EXPLICIT",
                "pin_status": "PINS_PASS_IN_R40_BANK",
                "cache_state": "CHURNED",
                "route_evictions_total": 0,
                "over_200_ms": {"steady": True, "rep_wall_ms": 262.75150710716844, "excluded_position": 1},
                "steady_n": "3/arm raw; pooled non-outlier n=5",
                "raw_reps_per_arm": 3,
                "pooled_non_outlier_n": 5,
                "cross_round_scatter_ms": abs(round_medians[0] - round_medians[1]),
                "cross_round_medians_ms": round_medians,
            })
        current_rows.append(row)

    inherited_rows = []
    pin_faces = reviewed["wheels"][OLDER["wheel_so_md5"]]
    for face, item in bank168["faces"].items():
        anchor_ms = float(anchors[FACE_MODELS[face]]["prefill_ms"])
        wall_ms = item["steady"]["median_ms"]
        routes = item["route_counters"]
        cold = next((r for r in routes if r.get("cold")), routes[0])
        steady_walls = item["steady"]["walls_ms"]
        pin = pin_faces[face]
        allocator_text = " ".join(item.get("allocator_lines", []))
        allocator_match = re.search(r"evict_freed_calls=(\d+)", allocator_text)
        if face == "phi4-mini":
            cross_round = {
                "status": "BANKED_SAME_BUILD_TWO_ROUNDS",
                "round1_median_ms": round1["steady"]["median_ms"],
                "round2_median_ms": round2["steady"]["median_ms"],
                "scatter_ms": abs(round2["steady"]["median_ms"] - round1["steady"]["median_ms"]),
                "steady_n_per_round": round1["steady"]["n"],
            }
        else:
            cross_round = {"status": "NO_SAME_BUILD_CROSS_ROUND_BANK"}
        inherited_rows.append({
            "face": face,
            "graded_wall_ms": wall_ms,
            "percent_of_frozen_anchor": percent(anchor_ms, wall_ms),
            "anchor_prefill_ms": anchor_ms,
            "percentage_basis": "frozen anchor prefill_ms / graded wall_ms * 100; graded reading wall; arm=candidate; job_form=identity_run_gen_tokens_1",
            "wheel_so_md5": item["wheel_so_md5"],
            "build_commit": item["repo_head"],
            "record_commit": OLDER["record_commit"],
            "attribution": "INHERITED_OLDER_BUILD",
            "pin_vintage_flag": "PIN-VINTAGE" if face == "qwen35-4b" else "NONE_EXPLICIT",
            "pin_status": pin.get("pin_status"),
            "distinctness": pin.get("distinctness"),
            "accepted_idfull_match": pin.get("accepted_idfull_match"),
            "accepted_id128_match": pin.get("accepted_id128_match"),
            "regression_label": pin.get("regression_label"),
            "stream_bank_match": pin.get("stream_bank_match"),
            "pin_blocking_reasons": pin.get("pin_blocking_reasons", []),
            "route_evictions_total": sum(r.get("evictions", 0) for r in routes),
            "allocator_evict_freed_calls": int(allocator_match.group(1)) if allocator_match else None,
            "over_200_ms": {
                "cold": cold["wall_ms"] > 200,
                "steady": any(w > 200 for w in steady_walls),
                "cold_wall_ms": cold["wall_ms"],
                "steady_max_wall_ms": max(steady_walls),
            },
            "steady_n": item["steady"]["n"],
            "within_session_spread_ms": item["steady"]["spread_ms"],
            "cross_round": cross_round,
        })

    precision_note = {
        "source": "Cloudy fleet say 2026-12-21T15:06:18Z; folded into R40d delivery; no new round and no GPU",
        "our_graded": {
            "per_output_tile": "fixed n across 8 d-iterations: 8 K fragment loads + 8 mma_sync; 8 Q loads touching the tile; 16 attributed fragment loads with shared Q",
            "per_key_chunk_per_workgroup": "8 d-iterations x 4 n-iterations = 32 K loads + 32 mma_sync pairs; plus 8 actual Q loads = 40 fragment loads; nominal payload 20480 B",
        },
        "vendored_reference": {
            "per_output_tile": "8 K fragment loads + 8 mma calls; zero inner-loop Q loads; nominal K payload 4096 B",
            "per_key_chunk_per_workgroup": "4 output-tile iterations x 8 K slices = 32 K loads + 32 mma calls; zero inner-loop Q loads; nominal K payload 16384 B",
        },
    }
    missing_faces = [face for face in FACE_MODELS if face != "phi4-mini"]
    acts = [
        {"act": "Run two current-build seven-face battery rounds on the existing R40 wheel", "expected_card_s": 96, "expected_seconds_basis": "2 x 48 s R168b seven-face battery stamp", "clears": missing_faces},
        {"act": "Run clean-cache paired phi4 current-build arms", "expected_card_s": 30, "expected_seconds_basis": "R40 four-arm stamp 8+7+7+8 s", "clears": ["phi4-mini"]},
        {"act": "Operator accepted-pin refresh plus current-build identity review for qwen35-4b", "expected_card_s": 51, "expected_seconds_basis": "R170 repeat/d seven-face identity stamp", "clears": ["qwen35-4b"]},
        {"act": "Current-build identity and distinctness review for gemma-4-e4b and nemotron-e4b", "expected_card_s": 51, "expected_seconds_basis": "R170 repeat/d seven-face identity stamp", "clears": ["gemma-4-e4b", "nemotron-e4b"]},
        {"act": "Current-build identity retry for llama32-3b", "expected_card_s": 51, "expected_seconds_basis": "R170 repeat/d seven-face identity stamp", "clears": ["llama32-3b"]},
        {"act": "Clean-cache current-build arms for llama31-8b and mistral-7b", "expected_card_s": 48, "expected_seconds_basis": "R168b seven-face battery stamp", "clears": ["llama31-8b", "mistral-7b"]},
    ]
    result = {
        "status": "R40D_FILE_ONLY_EVIDENCE_TABLE; NO_NEW_MEASUREMENT; NO_BUILD; NO_GPU; PR_DECISION=HOLD_PENDING_CLEANUP",
        "current_build": CURRENT,
        "older_build": OLDER,
        "percentage_formula": "frozen anchor prefill_ms / graded wall_ms * 100; denominator and arm are printed per row",
        "anchor_source": "harness/pins/llama-anchors-9070xt-1209.json",
        "current_rows": current_rows,
        "inherited_rows": inherited_rows,
        "r40c_precision_note": precision_note,
        "card_acts": acts,
        "act_time_caveat": "Expected seconds are banked stamps, not new measurements; identity acts use the same seven-face stamp and are not additive across acts.",
        "pr_decision": "HOLD: six faces have NO_BANK_AT_CURRENT_BUILD; the phi4 current candidate is below the 80% line.",
    }
    (out / "table.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    lines = [
        "# R40d PR evidence table",
        "",
        "STATUS: R40D_FILE_ONLY_EVIDENCE_TABLE; NO_NEW_MEASUREMENT; NO_BUILD; NO_GPU; PR_DECISION=HOLD_PENDING_CLEANUP.",
        f"CURRENT_BUILD: {json.dumps(CURRENT, sort_keys=True)}.",
        f"OLDER_BUILD_CONTEXT: {json.dumps(OLDER, sort_keys=True)}.",
        "PERCENTAGE_FORMULA: frozen anchor prefill_ms / graded wall_ms * 100; denominator, basis, and arm are named per row. Anchor source: harness/pins/llama-anchors-9070xt-1209.json.",
        "CROSS_BUILD_RULE: current-build rows and inherited older-build rows are separate; no cross-build row is blended with a cross-session row.",
        "",
        "## Current build",
        "",
    ]
    current_fields = ["current_wall_ms", "current_percent_of_frozen_anchor", "anchor_prefill_ms", "percentage_basis", "all_reps_context_wall_ms", "all_reps_context_percent_of_frozen_anchor", "wheel_so_md5", "build_commit", "record_bank_commit", "attribution", "pin_vintage_flag", "pin_status", "cache_state", "route_evictions_total", "over_200_ms", "steady_n", "raw_reps_per_arm", "pooled_non_outlier_n", "cross_round_scatter_ms", "cross_round_medians_ms"]
    lines.extend(bullet(row, current_fields) for row in current_rows)
    lines.extend([
        "",
        "## Inherited older-build context (not a current-build verdict)",
        "",
    ])
    inherited_fields = ["graded_wall_ms", "percent_of_frozen_anchor", "anchor_prefill_ms", "percentage_basis", "wheel_so_md5", "build_commit", "record_commit", "attribution", "pin_vintage_flag", "pin_status", "distinctness", "accepted_idfull_match", "accepted_id128_match", "regression_label", "stream_bank_match", "pin_blocking_reasons", "route_evictions_total", "allocator_evict_freed_calls", "over_200_ms", "steady_n", "within_session_spread_ms", "cross_round"]
    lines.extend(bullet(row, inherited_fields) for row in inherited_rows)
    lines.extend([
        "",
        "## R40c precision note folded into this delivery",
        "",
        f"- OUR_GRADED: {json.dumps(precision_note['our_graded'], sort_keys=True)}.",
        f"- VENDORED_REFERENCE: {json.dumps(precision_note['vendored_reference'], sort_keys=True)}.",
        "",
        "## Priced cleaning acts",
        "",
        "EXPECTED_SECONDS_CAVEAT: banked stamps, not new measurements; identity acts use the same seven-face stamp and are not additive across acts.",
    ])
    for act in acts:
        lines.append(f"- ACT: {act['act']}; expected_card_s={act['expected_card_s']}; basis={act['expected_seconds_basis']}; clears={json.dumps(act['clears'])}.")
    lines.extend([
        "",
        f"PR_DECISION: {result['pr_decision']}",
        "",
    ])
    (out / "table.md").write_text("\n".join(lines))
    print(json.dumps({"status": result["status"], "current_rows": len(current_rows), "inherited_rows": len(inherited_rows), "acts": len(acts)}, sort_keys=True))


if __name__ == "__main__":
    main()
