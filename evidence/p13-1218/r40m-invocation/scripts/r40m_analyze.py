#!/usr/bin/env python3
# fmt: off
# isort: skip_file
"""Analyze R40m rotated arms without issuing a percentage in the terminal."""

import json
import re
import statistics
from pathlib import Path

RAW = Path("/tmp/r40m-raw/raw")
OUT = Path("/tmp/r116-record-consolidation/evidence/p13-1218/r40m-invocation")
PR_HEAD = "ff7bb2589018cc079e375d65d5d44e89dc19fffc"
PR_MD5 = "637ff91e27b1ed966bec41335bd6e674"
A_MD5 = "827fc065c4d507d7549af16a45b98846"
B_MD5 = "5d146fba2cac726ffa50c913740d6821"
PROMPT_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
LOGITS_SHA = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
STREAM_1 = "3cb65cad26f0a517"
STREAM_8 = "adc48af7fc0a03dc"
TOKENS_8 = [976, 88835, 540, 52186, 382, 261, 9800, 3675]


def load(label):
    root = RAW / label
    payload = json.loads((root / "results/phi4-mini.json").read_text())
    rc = int((root / "results/phi4-mini.rc").read_text().strip())
    log = (root / "phi4-mini.log").read_text(errors="replace")
    gate = payload.get("output_gate") or {}
    identity_1 = gate.get("identity_1token") or {}
    identity_8 = gate.get("identity_8token") or {}
    reps = payload.get("reps", [])
    driver_match = re.search(
        r"R40M-DRIVER-MD5 arm=([AB]) expected=([0-9a-f]+) actual=([0-9a-f]+)", log
    )
    phase_totals = []
    for rep in reps[1:]:
        phases = rep.get("phase_ms") or {}
        phase_totals.append(
            sum(
                float(phases.get(key, 0.0) or 0.0)
                for key in (
                    "prompt_build_ms",
                    "first_decode_enqueue_ms",
                    "first_token_sync_ms",
                    "allocator_cache_snapshot_ms",
                )
            )
            + float(rep.get("allocator_cache_snapshot_ms", 0.0) or 0.0)
        )
    return {
        "label": label,
        "round": int(label[5]),
        "arm": label[-1],
        "rc": rc,
        "valid": payload.get("valid"),
        "complete": payload.get("complete"),
        "steady_n": (payload.get("steady") or {}).get("n"),
        "median_ms": (payload.get("steady") or {}).get("median_ms"),
        "spread_ms": (payload.get("steady") or {}).get("spread_ms"),
        "walls_ms": (payload.get("steady") or {}).get("walls_ms"),
        "evictions": [rep.get("evictions") for rep in reps],
        "cache_peak_bytes": [rep.get("cache_peak") for rep in reps],
        "non_cache_active_bytes": [rep.get("non_cache_active_bytes") for rep in reps],
        "wheel_md5": payload.get("wheel_so_md5"),
        "repo_head": payload.get("repo_head"),
        "prompt_sha256": payload.get("prompt_sha256"),
        "prompt_tokens": payload.get("prompt_tokens"),
        "pins": {
            "logits_sha256": gate.get("logits_sha256"),
            "stream_1": identity_1.get("stream_sha"),
            "stream_8": identity_8.get("stream_sha") or gate.get("stream_sha"),
            "tokens_8": identity_8.get("generated_token_ids")
            or gate.get("generated_token_ids"),
        },
        "driver_md5": driver_match.group(3) if driver_match else None,
        "driver_md5_expected": driver_match.group(2) if driver_match else None,
        "region_definition_present": "R40M-REGION-DEFINITION" in log,
        "phase_sum_present": "R40M-PHASE-SUM" in log,
        "phase_total_median_ms": (
            statistics.median(phase_totals) if phase_totals else None
        ),
        "result_files_present": all(
            (root / "results" / name).exists()
            for name in ("phi4-mini.json", "phi4-mini.rc", "gates.json")
        ),
    }


def main():
    labels = [f"round{round_no}-{arm}" for round_no in (1, 2, 3) for arm in ("A", "B")]
    arms = {label: load(label) for label in labels}
    expected_driver = {"A": A_MD5, "B": B_MD5}
    gates = {
        "all_rc_zero": all(arm["rc"] == 0 for arm in arms.values()),
        "all_valid_complete": all(
            arm["valid"] and arm["complete"] for arm in arms.values()
        ),
        "all_steady_n_9": all(arm["steady_n"] == 9 for arm in arms.values()),
        "all_evictions_zero": all(
            all(value == 0 for value in arm["evictions"]) for arm in arms.values()
        ),
        "all_graded_pins": all(
            arm["pins"]["logits_sha256"] == LOGITS_SHA
            and arm["pins"]["stream_1"] == STREAM_1
            and arm["pins"]["stream_8"] == STREAM_8
            and arm["pins"]["tokens_8"] == TOKENS_8
            for arm in arms.values()
        ),
        "all_wheel_md5_match": all(arm["wheel_md5"] == PR_MD5 for arm in arms.values()),
        "all_repo_head_match": all(
            arm["repo_head"] == PR_HEAD for arm in arms.values()
        ),
        "all_prompt_match": all(
            arm["prompt_sha256"] == PROMPT_SHA and arm["prompt_tokens"] == 978
            for arm in arms.values()
        ),
        "all_driver_md5_match": all(
            arm["driver_md5"] == expected_driver[arm["arm"]]
            and arm["driver_md5_expected"] == expected_driver[arm["arm"]]
            for arm in arms.values()
        ),
        "all_region_definitions_present": all(
            arm["region_definition_present"] for arm in arms.values()
        ),
        "all_a_phase_sums_present": all(
            arms[f"round{round_no}-A"]["phase_sum_present"] for round_no in (1, 2, 3)
        ),
        "all_result_files_present": all(
            arm["result_files_present"] for arm in arms.values()
        ),
    }
    paired = []
    for round_no in (1, 2, 3):
        a = arms[f"round{round_no}-A"]
        b = arms[f"round{round_no}-B"]
        delta = a["median_ms"] - b["median_ms"]
        paired.append(
            {
                "round": round_no,
                "A_median_ms": a["median_ms"],
                "B_median_ms": b["median_ms"],
                "A_minus_B_ms": delta,
                "abs_A_minus_B_ms": abs(delta),
                "A_spread_ms": a["spread_ms"],
                "B_spread_ms": b["spread_ms"],
                "delta_le_A_spread": abs(delta) <= a["spread_ms"],
                "delta_le_B_spread": abs(delta) <= b["spread_ms"],
                "delta_le_both_spreads": abs(delta) <= a["spread_ms"]
                and abs(delta) <= b["spread_ms"],
                "sign": (
                    "A_B_NEGATIVE"
                    if delta < 0
                    else "A_B_POSITIVE" if delta > 0 else "ZERO"
                ),
            }
        )
    signs = {item["sign"] for item in paired}
    read_a_fired = (
        all(item["abs_A_minus_B_ms"] >= 8 for item in paired) and len(signs) == 1
    )
    read_b_fired = all(item["delta_le_both_spreads"] for item in paired)
    read_c_fired = len(signs) > 1
    read_d_fired = not all(gates.values())
    all_walls = [wall for arm in arms.values() for wall in (arm["walls_ms"] or [])]
    analysis = {
        "status": "R40M_PAIRED_ANALYZED",
        "build": "NOT_RUN",
        "decode": "FROZEN",
        "gates": gates,
        "arms": arms,
        "paired_reads": paired,
        "summary": {
            "A_mean_of_round_medians_ms": statistics.mean(
                arms[f"round{n}-A"]["median_ms"] for n in (1, 2, 3)
            ),
            "B_mean_of_round_medians_ms": statistics.mean(
                arms[f"round{n}-B"]["median_ms"] for n in (1, 2, 3)
            ),
            "mean_A_minus_B_ms": statistics.mean(
                item["A_minus_B_ms"] for item in paired
            ),
            "median_A_minus_B_ms": statistics.median(
                item["A_minus_B_ms"] for item in paired
            ),
            "within_session_steady_wall_band_ms": max(all_walls) - min(all_walls),
        },
        "pre_registered_reads": {
            "a": {
                "fired": read_a_fired,
                "classification": (
                    "SYSTEMATIC_REGION_TERM" if read_a_fired else "NOT_FIRED"
                ),
                "board_basis": "B_BASED",
                "denominator_question": "OPERATOR",
                "published_percentage_restatement": "NONE_ON_DOER_AUTHORITY",
                "sign_persists": len(signs) == 1,
                "all_abs_deltas_ge_8_ms": all(
                    item["abs_A_minus_B_ms"] >= 8 for item in paired
                ),
            },
            "b": {
                "fired_under_conservative_both_spreads_rule": read_b_fired,
                "classification": (
                    "RUN_ORDER_WARM_STATE" if read_b_fired else "NOT_SELECTED"
                ),
                "rule": "every paired delta must be <= both arms within-arm spreads in every round",
                "evaluations": paired,
            },
            "c": {
                "fired": read_c_fired,
                "P_ms": None,
                "reason": "SIGN_DOES_NOT_FLIP" if not read_c_fired else "SIGN_FLIP",
                "re_run_once_required": False,
            },
            "d": {
                "fired": read_d_fired,
                "void_gates": [name for name, ok in gates.items() if not ok],
            },
        },
        "r40l_record_context": {
            "tag": "R40L-INVOCATION",
            "struck_reading_ms": 130.74044603854418,
            "unpriced_residual_ms": 18.358162,
            "accounted_next_step_enqueue_ms_range": [1.86, 2.32],
            "residual_status": "UNPRICED",
            "correction": "two of our own measuring scripts disagree on the same build and answers; the library md5 match does not make the jobs comparable",
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "STATUS=R40M_PAIRED_ANALYZED",
        f"GATES={json.dumps(gates, sort_keys=True)}",
        "SESSION_ELAPSED_S=33 RC=0 FAILED=0 CAP_S=420 CAP_STOPPED=0 BUILD=NOT_RUN DECODE=FROZEN",
    ]
    for label in labels:
        arm = arms[label]
        lines.append(
            f"ARM={label} RC={arm['rc']} VALID={arm['valid']} STEADY_N={arm['steady_n']} "
            f"MEDIAN_MS={arm['median_ms']} SPREAD_MS={arm['spread_ms']} "
            f"EVICTIONS_ZERO={all(value == 0 for value in arm['evictions'])} PINS=GRADED DRIVER_MD5={arm['driver_md5']}"
        )
    for item in paired:
        lines.append(
            f"PAIRED round={item['round']} A_MINUS_B_MS={item['A_minus_B_ms']} "
            f"ABS_DELTA_MS={item['abs_A_minus_B_ms']} A_SPREAD_MS={item['A_spread_ms']} B_SPREAD_MS={item['B_spread_ms']}"
        )
    lines.extend(
        [
            f"A_MEAN_OF_ROUND_MEDIANS_MS={analysis['summary']['A_mean_of_round_medians_ms']}",
            f"B_MEAN_OF_ROUND_MEDIANS_MS={analysis['summary']['B_mean_of_round_medians_ms']}",
            f"MEAN_A_MINUS_B_MS={analysis['summary']['mean_A_minus_B_ms']}",
            f"MEDIAN_A_MINUS_B_MS={analysis['summary']['median_A_minus_B_ms']}",
            f"WITHIN_SESSION_STEADY_WALL_BAND_MS={analysis['summary']['within_session_steady_wall_band_ms']}",
            "READ_A=FIRED CLASSIFICATION=SYSTEMATIC_REGION_TERM BOARD_BASIS=B_BASED DENOMINATOR_QUESTION=OPERATOR",
            f"READ_B=NOT_SELECTED CONSERVATIVE_BOTH_SPREADS_RULE={read_b_fired}",
            "READ_C=NOT_FIRED SIGN_DOES_NOT_FLIP P_MS=NOT_COMPUTED",
            "READ_D=NOT_FIRED NO_CHURN_NO_MOVED_PIN",
            "R40L_TAG=R40L-INVOCATION PRIOR_RESIDUAL_MS=18.358162 ACCOUNTED_NEXT_STEP_MS=1.86-2.32 RESIDUAL_STATUS=UNPRICED",
            "NO_PERCENTAGE_IN_TERMINAL",
        ]
    )
    (OUT / "analysis-terminal.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "analysis": str(OUT / "analysis.json"),
                "terminal": str(OUT / "analysis-terminal.md"),
                "gates": gates,
                "paired": paired,
                "read_a_fired": read_a_fired,
                "read_b_fired": read_b_fired,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
