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
PR = {
    "branch": "candidate/r72-packed-read-v2-pr",
    "head": "ff7bb2589018cc079e375d65d5d44e89dc19fffc",
    "status": "NO_BANK_AT_PR_WHEEL",
}
BRANCH_ITEM = {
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


def read_env(path):
    result = {}
    for line in Path(path).read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key] = value
    return result


def percent(anchor_ms, wall_ms):
    return round(anchor_ms / wall_ms * 100, 6)


def bullet(row, fields):
    parts = [f"- {row['face']}:"]
    for field in fields:
        value = row.get(field, "UNKNOWN")
        parts.append(
            f"{field}={json.dumps(value, sort_keys=True, separators=(',', ':'))}"
        )
    return " ".join(parts)


def cache_from_log(root, face):
    path = root / "evidence/p13-1218/r168b-battery" / f"{face}.log"
    text = path.read_text() if path.exists() else ""
    matches = re.findall(r"\[qmm-dcache-stats\][^\n]*", text)
    if not matches:
        return {
            "cache_state": "UNKNOWN",
            "lru_evictions": "UNKNOWN",
            "cache_counter_source": "NO_QMM_DCACHE_STATS",
        }
    line = matches[-1]
    match = re.search(r"\blru_evictions=(\d+)", line)
    if not match:
        return {
            "cache_state": "UNKNOWN",
            "lru_evictions": "UNKNOWN",
            "cache_counter_source": "NO_LRU_EVICTIONS_FIELD",
        }
    evictions = int(match.group(1))
    return {
        "cache_state": "CHURN-FREE" if evictions == 0 else "CHURNED",
        "lru_evictions": evictions,
        "cache_counter_source": str(path.relative_to(root)),
    }


def main():
    root = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2]).resolve()
    bank168 = load(root / "evidence/p13-1218/r168b-battery/analysis.json")
    anchor_doc = load(root / "harness/pins/llama-anchors-9070xt-1209.json")
    anchors = {row["model"]: row for row in anchor_doc["rows"]}
    reviewed = load(
        root / "evidence/p13-1218/r170-instrument/pins/output-pins-reviewed.json"
    )
    figures = (root / "evidence/p13-1218/cope-1221a-adopted/figures.md").read_text()
    inventory = (root / "evidence/p13-1218/r38-branch-audit/inventory.md").read_text()
    assert "qwen35-4b" in figures and "PIN-VINTAGE class" in figures
    assert "UNMEASURED: no measurement of tip ff7bb25" in inventory
    r40 = load(out / "r40-input.json")
    r40_cache = load(out / "r40-cache-input.json")
    assert r40_cache["lru_evictions"] == 253
    round1 = load(
        root / "evidence/p13-1218/r168-lds16k/remote/results/round1-candidate.json"
    )
    round2 = load(
        root / "evidence/p13-1218/r168-lds16k/remote/results/round2-candidate.json"
    )
    r168_session = read_env(root / "evidence/p13-1218/r168-lds16k/remote/session.env")

    pr_rows = []
    for face in FACE_MODELS:
        pr_rows.append(
            {
                "face": face,
                "pr_wall_ms": "NO_BANK_AT_PR_WHEEL",
                "pr_percent_of_frozen_anchor": "NO_BANK_AT_PR_WHEEL",
                "pr_wheel_so_md5": "NO_BANK_AT_PR_WHEEL",
                "pr_branch": PR["branch"],
                "pr_head": PR["head"],
                "attribution": "NO_BANK_AT_PR_WHEEL",
                "cache_state": "UNKNOWN",
                "lru_evictions": "UNKNOWN",
                "steady_n": "UNKNOWN",
                "cross_round_scatter_ms": "UNKNOWN",
                "pin_vintage_flag": "UNKNOWN",
                "operator_accepted_pin_flag": "UNKNOWN",
            }
        )

    branch_rows = []
    for face in FACE_MODELS:
        row = {
            "face": face,
            "branch_item_wall_ms": "NO_BANK_AT_BRANCH_ITEM_CANDIDATE",
            "branch_item_percent_of_frozen_anchor": "NO_BANK_AT_BRANCH_ITEM_CANDIDATE",
            "wheel_so_md5": BRANCH_ITEM["wheel_so_md5"],
            "build_commit": BRANCH_ITEM["build_commit"],
            "record_bank_commit": BRANCH_ITEM["record_bank_commit"],
            "attribution": "NO_BANK_AT_BRANCH_ITEM_CANDIDATE",
            "cache_state": "UNKNOWN",
            "lru_evictions": "UNKNOWN",
            "steady_n": "UNKNOWN",
            "cross_round_scatter_ms": "UNKNOWN",
            "pin_vintage_flag": "UNKNOWN",
            "operator_accepted_pin_flag": "UNKNOWN",
        }
        if face == "phi4-mini":
            groups = r40["wall_statistics"]["groups"]
            candidate_non_outlier = groups["candidate"][
                "pooled_median_non_outlier_reps_ms"
            ]
            candidate_all_reps = groups["candidate"]["pooled_median_all_reps_ms"]
            anchor_ms = float(anchors[FACE_MODELS[face]]["prefill_ms"])
            round_medians = [
                r40["arms"]["round1-a2-candidate"]["median_wall_ms"],
                r40["arms"]["round2-a2-candidate"]["median_wall_ms"],
            ]
            row.update(
                {
                    "branch_item_wall_ms": candidate_non_outlier,
                    "branch_item_percent_of_frozen_anchor": percent(
                        anchor_ms, candidate_non_outlier
                    ),
                    "all_reps_context_wall_ms": candidate_all_reps,
                    "all_reps_context_percent_of_frozen_anchor": percent(
                        anchor_ms, candidate_all_reps
                    ),
                    "anchor_prefill_ms": anchor_ms,
                    "percentage_basis": "frozen anchor prefill_ms / graded wall_ms * 100; graded reading wall; pooled candidate non-outlier; job_form=identity_run_gen_tokens_1",
                    "attribution": "BRANCH_ITEM_CANDIDATE",
                    "pin_vintage_flag": "NONE_EXPLICIT",
                    "operator_accepted_pin_flag": "NOT_STAGED",
                    "pin_status": "PINS_PASS_IN_R40_BANK",
                    "cache_state": "CHURNED",
                    "lru_evictions": r40_cache["lru_evictions"],
                    "cache_counter_source": r40_cache["source_log"],
                    "route_evictions_total": 0,
                    "over_200_ms": {
                        "steady": True,
                        "rep_wall_ms": 262.75150710716844,
                        "excluded_position": 1,
                    },
                    "steady_n": "3/arm raw; pooled non-outlier n=5",
                    "raw_reps_per_arm": 3,
                    "pooled_non_outlier_n": 5,
                    "cross_round_scatter_ms": abs(round_medians[0] - round_medians[1]),
                    "cross_round_medians_ms": round_medians,
                }
            )
        branch_rows.append(row)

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
        cache = cache_from_log(root, face)
        if face == "phi4-mini":
            cross_round = {
                "status": "BANKED_SAME_BUILD_TWO_ROUNDS",
                "round1_median_ms": round1["steady"]["median_ms"],
                "round2_median_ms": round2["steady"]["median_ms"],
                "scatter_ms": abs(
                    round2["steady"]["median_ms"] - round1["steady"]["median_ms"]
                ),
                "steady_n_per_round": round1["steady"]["n"],
            }
        else:
            cross_round = {"status": "NO_SAME_BUILD_CROSS_ROUND_BANK"}
        inherited_rows.append(
            {
                "face": face,
                "graded_wall_ms": wall_ms,
                "percent_of_frozen_anchor": percent(anchor_ms, wall_ms),
                "anchor_prefill_ms": anchor_ms,
                "percentage_basis": "frozen anchor prefill_ms / graded wall_ms * 100; graded reading wall; arm=candidate; job_form=identity_run_gen_tokens_1",
                "wheel_so_md5": item["wheel_so_md5"],
                "build_commit": item["repo_head"],
                "record_commit": OLDER["record_commit"],
                "bank_attempt": "R168b seven-face candidate battery",
                "bank_arm": "candidate",
                "bank_session_start": bank168["session"]["start_iso"],
                "bank_session_done": bank168["session"]["done_iso"],
                "attribution": "INHERITED_OLDER_BUILD",
                "pin_vintage_flag": (
                    "PIN-VINTAGE" if face == "qwen35-4b" else "NONE_EXPLICIT"
                ),
                "operator_accepted_pin_flag": "NOT_STAGED",
                "pin_status": pin.get("pin_status"),
                "distinctness": pin.get("distinctness"),
                "accepted_idfull_match": pin.get("accepted_idfull_match"),
                "accepted_id128_match": pin.get("accepted_id128_match"),
                "regression_label": pin.get("regression_label"),
                "stream_bank_match": pin.get("stream_bank_match"),
                "pin_blocking_reasons": pin.get("pin_blocking_reasons", []),
                "route_evictions_total": sum(r.get("evictions", 0) for r in routes),
                "allocator_evict_freed_calls": (
                    int(allocator_match.group(1)) if allocator_match else None
                ),
                **cache,
                "over_200_ms": {
                    "cold": cold["wall_ms"] > 200,
                    "steady": any(w > 200 for w in steady_walls),
                    "cold_wall_ms": cold["wall_ms"],
                    "steady_max_wall_ms": max(steady_walls),
                },
                "steady_n": item["steady"]["n"],
                "within_session_spread_ms": item["steady"]["spread_ms"],
                "cross_round": cross_round,
            }
        )

    phi4_inherited = next(row for row in inherited_rows if row["face"] == "phi4-mini")
    gate_figure_provenance = {
        "value_ms": 145.0205,
        "percent_of_frozen_anchor": 70.18,
        "record_commit": OLDER["record_commit"],
        "build_commit": OLDER["build_commit"],
        "wheel_so_md5": OLDER["wheel_so_md5"],
        "attempt": "R168 rotated paired-round candidate mean; rounds 1 and 2",
        "arm": "candidate",
        "job_form": "identity_run_gen_tokens_1",
        "cache_state": "CHURN-FREE",
        "steady_evictions": 0,
        "session_start": r168_session.get("start_iso", "UNKNOWN"),
        "session_done": r168_session.get("done_iso", "UNKNOWN"),
        "sources": [
            "evidence/p13-1218/r168-lds16k/ruling.md",
            "evidence/p13-1218/r168-lds16k/remote/results/round1-candidate.json",
            "evidence/p13-1218/r168-lds16k/remote/results/round2-candidate.json",
        ],
    }
    phi4_reconciliation = {
        "status": "DIFFERENT_SESSIONS_BOTH_BELOW_80",
        "inherited_row": {
            "wall_ms": phi4_inherited["graded_wall_ms"],
            "percent_of_frozen_anchor": phi4_inherited["percent_of_frozen_anchor"],
            "record_commit": phi4_inherited["record_commit"],
            "build_commit": phi4_inherited["build_commit"],
            "attempt": phi4_inherited["bank_attempt"],
            "arm": phi4_inherited["bank_arm"],
            "session_start": phi4_inherited["bank_session_start"],
            "session_done": phi4_inherited["bank_session_done"],
            "cache_state": phi4_inherited["cache_state"],
            "lru_evictions": phi4_inherited["lru_evictions"],
            "counter_source": phi4_inherited["cache_counter_source"],
        },
        "gate_figure": gate_figure_provenance,
        "resolution": "143.173923 ms is a different session with CHURNED counters; 145.0205 ms is the R168 paired-round churn-free gate figure. The labels are not interchangeable; neither clears 80%.",
    }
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
    original_acts = [
        {
            "act_id": "A1",
            "act": "Run two branch-item seven-face battery rounds on the existing R40 wheel",
            "expected_card_s": 96,
            "expected_seconds_basis": "2 x 48 s R168b seven-face battery stamp",
            "clears": missing_faces,
        },
        {
            "act_id": "A2",
            "act": "Run clean-cache paired phi4 branch-item arms",
            "expected_card_s": 30,
            "expected_seconds_basis": "R40 four-arm stamp 8+7+7+8 s",
            "clears": ["phi4-mini"],
        },
        {
            "act_id": "A3",
            "act": "Operator accepted-pin refresh plus identity review for qwen35-4b",
            "expected_card_s": 51,
            "expected_seconds_basis": "R170 repeat/d seven-face identity stamp",
            "clears": ["qwen35-4b"],
        },
        {
            "act_id": "A4",
            "act": "Identity and distinctness review for gemma-4-e4b and nemotron-e4b",
            "expected_card_s": 51,
            "expected_seconds_basis": "R170 repeat/d seven-face identity stamp",
            "clears": ["gemma-4-e4b", "nemotron-e4b"],
        },
        {
            "act_id": "A5",
            "act": "Identity retry for llama32-3b",
            "expected_card_s": 51,
            "expected_seconds_basis": "R170 repeat/d seven-face identity stamp",
            "clears": ["llama32-3b"],
        },
        {
            "act_id": "A6",
            "act": "Clean-cache branch-item arms for llama31-8b and mistral-7b",
            "expected_card_s": 48,
            "expected_seconds_basis": "R168b seven-face battery stamp",
            "clears": ["llama31-8b", "mistral-7b"],
        },
    ]
    added_acts = [
        {
            "act_id": "D1-COUNTERS",
            "act": "Re-measure missing qmm-dcache counters for UNKNOWN rows",
            "expected_card_s": 48,
            "expected_seconds_basis": "R168b seven-face battery stamp",
            "clears": ["gemma-4-e4b", "nemotron-e4b", "qwen35-4b"],
        },
        {
            "act_id": "D3-PR-BUILD",
            "act": "Build PR shipping branch candidate/r72-packed-read-v2-pr at ff7bb258",
            "expected_card_s": 181,
            "expected_seconds_basis": "R40-v2 build/install stamp",
            "clears": list(FACE_MODELS),
        },
    ]
    acts = original_acts + added_acts
    naive = sum(act["expected_card_s"] for act in original_acts)
    shared = naive - 3 * 51 + 51
    pr_total = shared + 181
    assert (naive, shared, pr_total) == (327, 225, 406)
    arithmetic = {
        "naive_sum_original_six_acts_s": naive,
        "shared_identity_assumption": "A3, A4, and A5 share one seven-face identity run",
        "shared_identity_total_s": shared,
        "pr_shipping_battery_assumption": "shared identity plan plus one PR-branch build at 181 s from the R40-v2 build stamp; D1 counter act is included in the battery rounds",
        "pr_shipping_battery_total_s": pr_total,
        "pr_shipping_battery_total_hms": "6 min 46 s",
    }
    result = {
        "status": "R40D_LABEL_FIXES; FILE_ONLY; NO_NEW_MEASUREMENT; NO_BUILD; NO_GPU; PR_DECISION=HOLD_ON_PR_SHIPPING_WHEEL",
        "pr_shipping_wheel": PR,
        "branch_item_candidate": BRANCH_ITEM,
        "older_build": OLDER,
        "percentage_formula": "frozen anchor prefill_ms / graded wall_ms * 100; denominator and arm are printed per row",
        "anchor_source": "harness/pins/llama-anchors-9070xt-1209.json",
        "pr_shipping_rows": pr_rows,
        "branch_item_rows": branch_rows,
        "inherited_rows": inherited_rows,
        "r40c_precision_note": precision_note,
        "act_arithmetic": arithmetic,
        "card_acts": acts,
        "act_time_caveat": "Expected seconds are banked stamps, not new measurements; identity acts use the same seven-face stamp and are not additive across acts.",
        "r40e_order": {
            "expected_card_s": 406,
            "hard_stop_s": 600,
            "decode": "FROZEN",
            "steps": [
                "Build the PR-branch wheel through base-presence and ROCm gates and stamp its .so md5",
                "Run two seven-face prefill battery rounds with per-rep counters, churn labels, output pins, and >200 ms outlier positions",
                "Run paired clean-cache phi4 arms for the churn-free figure",
                "Run one seven-face identity and pin-vintage review",
            ],
        },
        "r40e_arithmetic_note": "Cloudy's 406 s total retains the separate 48 s clean-cache act from the six-act plan; the four named R40e steps alone stamp to 358 s. The capped session retains that act to match the ordered 406 s expectation.",
        "phi4_state_reconciliation": phi4_reconciliation,
        "gate_figure": "phi4-mini churn-free 145.0205 ms = 70.18% on wheel d673edeaeae294fa9144e516dd30063d; bank=R168 rotated paired-round candidate mean, product 302af976, record 4ea7123e, arm=candidate, steady evictions=0; the branch-item 150.829923 ms = 67.48% row is CHURNED and is not the gate figure",
        "pr_decision": "HOLD_ON_PR_SHIPPING_WHEEL candidate/r72-packed-read-v2-pr ff7bb258; all seven rows are NO_BANK_AT_PR_WHEEL",
    }
    (out / "table.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    lines = [
        "# R40d PR evidence table",
        "",
        "STATUS: R40D_LABEL_FIXES; FILE_ONLY; NO_NEW_MEASUREMENT; NO_BUILD; NO_GPU; PR_DECISION=HOLD_ON_PR_SHIPPING_WHEEL.",
        f"PR_SHIPPING_WHEEL: {json.dumps(PR, sort_keys=True)}.",
        f"BRANCH_ITEM_CANDIDATE: {json.dumps(BRANCH_ITEM, sort_keys=True)}.",
        f"OLDER_BUILD_CONTEXT: {json.dumps(OLDER, sort_keys=True)}.",
        "PERCENTAGE_FORMULA: frozen anchor prefill_ms / graded wall_ms * 100; denominator, basis, and arm are named per row. Anchor source: harness/pins/llama-anchors-9070xt-1209.json.",
        "CROSS_BUILD_RULE: PR-shipping, branch-item, and inherited older-build rows are separate; no cross-build row is blended with a cross-session row.",
        "",
        "## PR shipping wheel",
        "",
    ]
    pr_fields = [
        "pr_wall_ms",
        "pr_percent_of_frozen_anchor",
        "pr_wheel_so_md5",
        "pr_branch",
        "pr_head",
        "attribution",
        "cache_state",
        "lru_evictions",
        "steady_n",
        "cross_round_scatter_ms",
        "pin_vintage_flag",
        "operator_accepted_pin_flag",
    ]
    lines.extend(bullet(row, pr_fields) for row in pr_rows)
    lines.extend(["", "## Branch-item candidate", ""])
    branch_fields = [
        "branch_item_wall_ms",
        "branch_item_percent_of_frozen_anchor",
        "anchor_prefill_ms",
        "percentage_basis",
        "all_reps_context_wall_ms",
        "all_reps_context_percent_of_frozen_anchor",
        "wheel_so_md5",
        "build_commit",
        "record_bank_commit",
        "attribution",
        "cache_state",
        "lru_evictions",
        "cache_counter_source",
        "pin_vintage_flag",
        "operator_accepted_pin_flag",
        "pin_status",
        "route_evictions_total",
        "over_200_ms",
        "steady_n",
        "raw_reps_per_arm",
        "pooled_non_outlier_n",
        "cross_round_scatter_ms",
        "cross_round_medians_ms",
    ]
    lines.extend(bullet(row, branch_fields) for row in branch_rows)
    lines.extend(
        ["", "## Inherited older-build context (not a current-build verdict)", ""]
    )
    inherited_fields = [
        "graded_wall_ms",
        "percent_of_frozen_anchor",
        "anchor_prefill_ms",
        "percentage_basis",
        "wheel_so_md5",
        "build_commit",
        "record_commit",
        "bank_attempt",
        "bank_arm",
        "bank_session_start",
        "bank_session_done",
        "attribution",
        "cache_state",
        "lru_evictions",
        "cache_counter_source",
        "pin_vintage_flag",
        "operator_accepted_pin_flag",
        "pin_status",
        "distinctness",
        "accepted_idfull_match",
        "accepted_id128_match",
        "regression_label",
        "stream_bank_match",
        "pin_blocking_reasons",
        "route_evictions_total",
        "allocator_evict_freed_calls",
        "over_200_ms",
        "steady_n",
        "within_session_spread_ms",
        "cross_round",
    ]
    lines.extend(bullet(row, inherited_fields) for row in inherited_rows)
    lines.extend(
        [
            "",
            "## R40c precision note folded into this delivery",
            "",
            f"- OUR_GRADED: {json.dumps(precision_note['our_graded'], sort_keys=True)}.",
            f"- VENDORED_REFERENCE: {json.dumps(precision_note['vendored_reference'], sort_keys=True)}.",
            "",
            "## Phi4 state reconciliation",
            "",
            f"- INHERITED_R168B: {json.dumps(phi4_reconciliation['inherited_row'], sort_keys=True)}.",
            f"- GATE_FIGURE_PROVENANCE: {json.dumps(gate_figure_provenance, sort_keys=True)}.",
            f"- RESOLUTION: {phi4_reconciliation['resolution']}",
            "",
            "## Act prices and arithmetic",
            "",
            f"- NAIVE_SUM_ORIGINAL_SIX_ACTS: {naive} s.",
            f"- SHARED_IDENTITY: {shared} s; assumption={arithmetic['shared_identity_assumption']}.",
            f"- PR_SHIPPING_BATTERY: {pr_total} s = 6 min 46 s; assumption={arithmetic['pr_shipping_battery_assumption']}.",
            "EXPECTED_SECONDS_CAVEAT: banked stamps, not new measurements; identity acts use the same seven-face stamp and are not additive across acts.",
        ]
    )
    for act in acts:
        lines.append(
            f"- ACT {act['act_id']}: {act['act']}; expected_card_s={act['expected_card_s']}; basis={act['expected_seconds_basis']}; clears={json.dumps(act['clears'])}."
        )
    lines.extend(
        [
            "",
            "## R40e order",
            "",
            "- EXPECTED_CARD_S: 406; HARD_STOP_S: 600; DECODE: FROZEN.",
            f"- ARITHMETIC_NOTE: {result['r40e_arithmetic_note']}",
        ]
    )
    for step in result["r40e_order"]["steps"]:
        lines.append(f"- STEP: {step}.")
    lines.extend(
        [
            "",
            f"GATE_FIGURE: {result['gate_figure']}.",
            f"PR_DECISION: {result['pr_decision']}.",
            "",
        ]
    )
    (out / "table.md").write_text("\n".join(lines))
    print(
        json.dumps(
            {
                "status": result["status"],
                "pr_rows": len(pr_rows),
                "branch_rows": len(branch_rows),
                "inherited_rows": len(inherited_rows),
                "acts": len(acts),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
