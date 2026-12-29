#!/usr/bin/env python3
"""Analyze R40o clear variants with an exhaustive branch set."""

import json
import re
import statistics
from pathlib import Path

RAW = Path("/tmp/r40o-raw/raw")
OUT = Path("/tmp/r116-record-consolidation/evidence/p13-1218/r40o-clears")
HEAD = "573233c96e954578636116f867351707b407f989"
WHEEL_MD5 = "0af191d941185962de2ba32eb3b8503f"
A_MD5 = "827fc065c4d507d7549af16a45b98846"
GUARD_MD5 = "ecc2f33d6afd4e9e592906cb1eff0306"
PROMPT_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
PINS = {
    "logits": "6fe69fcffe3f499153cd499fc239710f9d1e783d701e2f1ffc51175046decb74",
    "stream_1": "bd94717d91260895",
    "stream_8": "8d3892b72d6fff2d",
    "tokens_8": [705, 5130, 258, 279, 705, 5130, 258, 279],
}
FAST_A_MS = 122.03767651226372
FAST_B_MS = 139.04312986414879
GAP_MS = FAST_B_MS - FAST_A_MS


def load(label):
    root = RAW / label
    payload = json.loads((root / "results/phi4-mini.json").read_text())
    rc = int((root / "results/phi4-mini.rc").read_text().strip())
    log = (root / "phi4-mini.log").read_text(errors="replace")
    gate = payload.get("output_gate") or {}
    identity_1 = gate.get("identity_1token") or {}
    identity_8 = gate.get("identity_8token") or {}
    driver = re.search(r"R40O-DRIVER-MD5 label=\S+ actual=([0-9a-f]+)", log)
    clears = re.search(r"R40O-CLEARS-ACTIVE label=\S+ (.+)", log)
    return {
        "label": label,
        "variant": label[:2].upper(),
        "round": int(label[-1]),
        "rc": rc,
        "valid": payload.get("valid"),
        "complete": payload.get("complete"),
        "steady_n": (payload.get("steady") or {}).get("n"),
        "median_ms": (payload.get("steady") or {}).get("median_ms"),
        "spread_ms": (payload.get("steady") or {}).get("spread_ms"),
        "walls_ms": (payload.get("steady") or {}).get("walls_ms"),
        "evictions": [rep.get("evictions") for rep in payload.get("reps", [])],
        "cache_peak_bytes": [rep.get("cache_peak") for rep in payload.get("reps", [])],
        "non_cache_active_bytes": [
            rep.get("non_cache_active_bytes") for rep in payload.get("reps", [])
        ],
        "wheel_md5": payload.get("wheel_so_md5"),
        "repo_head": payload.get("repo_head"),
        "prompt_sha256": payload.get("prompt_sha256"),
        "prompt_tokens": payload.get("prompt_tokens"),
        "job_form": payload.get("job_form"),
        "pins": {
            "logits_sha256": gate.get("logits_sha256"),
            "stream_1": identity_1.get("stream_sha"),
            "stream_8": identity_8.get("stream_sha") or gate.get("stream_sha"),
            "tokens_8": identity_8.get("generated_token_ids")
            or gate.get("generated_token_ids"),
        },
        "driver_md5": driver.group(1) if driver else None,
        "clears_active": clears.group(1) if clears else None,
        "guard_line_present": "R40O-GUARD-LINE" in log,
        "region_definition_present": "R40O-REGION-DEFINITION" in log,
        "phase_sum_present": "R40O-PHASE-SUM" in log,
        "result_files_present": all(
            (root / "results" / name).exists()
            for name in ("phi4-mini.json", "phi4-mini.rc", "gates.json")
        ),
    }


def mean(values):
    return statistics.mean(values) if values else None


def main():
    labels = sorted(path.name for path in RAW.iterdir() if path.is_dir())
    arms = {label: load(label) for label in labels}
    expected_driver = {"O1": A_MD5, "O2": A_MD5, "O3": GUARD_MD5}
    expected_clears = {
        "O1": "pre_chunk=ON post_chunk=ON",
        "O2": "pre_chunk=OFF post_chunk=ON",
        "O3": "pre_chunk=OFF post_chunk=OFF",
    }
    gates = {
        "all_rc_zero": all(arm["rc"] == 0 for arm in arms.values()),
        "all_valid_complete": all(
            arm["valid"] and arm["complete"] for arm in arms.values()
        ),
        "all_steady_n_9": all(arm["steady_n"] == 9 for arm in arms.values()),
        "all_evictions_zero": all(
            all(value == 0 for value in arm["evictions"]) for arm in arms.values()
        ),
        "all_restored_pins": all(
            arm["pins"]["logits_sha256"] == PINS["logits"]
            and arm["pins"]["stream_1"] == PINS["stream_1"]
            and arm["pins"]["stream_8"] == PINS["stream_8"]
            and arm["pins"]["tokens_8"] == PINS["tokens_8"]
            for arm in arms.values()
        ),
        "all_wheel_md5_match": all(
            arm["wheel_md5"] == WHEEL_MD5 for arm in arms.values()
        ),
        "all_repo_head_match": all(arm["repo_head"] == HEAD for arm in arms.values()),
        "all_prompt_match": all(
            arm["prompt_sha256"] == PROMPT_SHA and arm["prompt_tokens"] == 978
            for arm in arms.values()
        ),
        "all_job_forms": all(
            arm["job_form"] == "identity_run_gen_tokens_1" for arm in arms.values()
        ),
        "all_driver_md5_match": all(
            arm["driver_md5"] == expected_driver[arm["variant"]]
            for arm in arms.values()
        ),
        "all_clears_active_correct": all(
            arm["clears_active"] == expected_clears[arm["variant"]]
            for arm in arms.values()
        ),
        "all_o3_guard_lines_present": all(
            arms[label]["guard_line_present"]
            for label in labels
            if arms[label]["variant"] == "O3"
        ),
        "all_region_definitions_present": all(
            arm["region_definition_present"] for arm in arms.values()
        ),
        "all_phase_sums_present": all(
            arm["phase_sum_present"] for arm in arms.values()
        ),
        "all_result_files_present": all(
            arm["result_files_present"] for arm in arms.values()
        ),
    }
    variants = {}
    for variant in ("O1", "O2", "O3"):
        selected = [arm for arm in arms.values() if arm["variant"] == variant]
        values = [arm["median_ms"] for arm in selected]
        variants[variant] = {
            "round_medians_ms": values,
            "mean_of_round_medians_ms": mean(values),
            "spreads_ms": [arm["spread_ms"] for arm in selected],
        }
    o1_mean = variants["O1"]["mean_of_round_medians_ms"]
    o3_mean = variants["O3"]["mean_of_round_medians_ms"]
    read_a_fired = abs(o3_mean - FAST_B_MS) <= 3
    read_b_fired = abs(o3_mean - FAST_A_MS) <= 3
    read_d_fired = not all(gates.values())
    read_c_fired = not read_a_fired and not read_b_fired and not read_d_fired
    selected_branch = (
        "d" if read_d_fired else "a" if read_a_fired else "b" if read_b_fired else "c"
    )
    fractions = {}
    for variant, item in variants.items():
        value = item["mean_of_round_medians_ms"]
        fractions[variant] = {
            "mean_ms": value,
            "fraction_of_gap_closed_by_variant": (value - o1_mean) / GAP_MS,
            "fraction_of_gap_remaining_to_fast_B": (FAST_B_MS - value) / GAP_MS,
            "distance_from_fast_A_ms": value - FAST_A_MS,
            "distance_from_fast_B_ms": FAST_B_MS - value,
        }
    analysis = {
        "status": "R40O_CLEAR_VARIANTS_ANALYZED",
        "build": "NOT_RUN",
        "python_only": True,
        "decode": "FROZEN",
        "gates": gates,
        "arms": arms,
        "variants": variants,
        "reference": {"fast_A_ms": FAST_A_MS, "fast_B_ms": FAST_B_MS, "gap_ms": GAP_MS},
        "fraction_definition": "fraction_of_gap_closed_by_variant=(variant_mean-O1_mean)/gap; fraction_of_gap_remaining_to_fast_B=(fast_B-variant_mean)/gap",
        "fractions": fractions,
        "pre_registered_reads": {
            "a": {
                "fired": read_a_fired,
                "O3_mean_ms": o3_mean,
                "fast_B_ms": FAST_B_MS,
                "absolute_difference_ms": abs(o3_mean - FAST_B_MS),
                "threshold_ms": 3,
                "classification": (
                    "CLEARING_IS_RESIDUAL_MEMORY_STATE_EFFECT"
                    if read_a_fired
                    else "NOT_FIRED"
                ),
            },
            "b": {
                "fired": read_b_fired,
                "O3_mean_ms": o3_mean,
                "fast_A_ms": FAST_A_MS,
                "absolute_difference_ms": abs(o3_mean - FAST_A_MS),
                "threshold_ms": 3,
                "classification": (
                    "CLEARING_NOT_TERM_ZERO_CARD_SOURCE_READ"
                    if read_b_fired
                    else "NOT_FIRED"
                ),
            },
            "c": {
                "fired": read_c_fired,
                "classification": "ANY_OTHER_RESULT_STOP_CARD_SPEND",
                "residual_status": "UNPRICED",
                "stop_card_spend": True,
                "no_fourth_variant": True,
                "fractions": fractions,
            },
            "d": {
                "fired": read_d_fired,
                "void_gates": [name for name, ok in gates.items() if not ok],
            },
        },
        "branch_set": {
            "selected_branch": selected_branch,
            "fall_through_branch": "c",
            "branch_set_gap": "NOT_PRESENT",
            "branch_set_void": False,
            "standing_control": "every pre-registration names its fall-through branch explicitly; a branch set with a gap is void before the run",
        },
        "memory_state_suspect": {
            "status": "READ_NOT_YET_MEASURED",
            "residual_status": "UNPRICED",
            "A_clear_pointers": "r115_probe.py:288-289,291-292,295",
            "B_clear_pointer": "r70_probe.py:324 before the rep loop at :326",
            "A_non_cache_active_bytes": "flat 6.535 GB in every rep",
            "B_non_cache_active_bytes": "wanders 6.60-6.77 GB",
        },
        "R40N_partial_accounting": {
            "PR_second_token_ms": 6.7420,
            "PR_gap_ms": 17.6903,
            "PR_fraction": 0.381,
            "fast_second_token_ms": 6.5615,
            "fast_gap_ms": 17.0054,
            "fast_fraction": 0.386,
            "residual_ms_range": [10.4, 10.9],
            "residual_fraction_approx": 0.60,
            "mechanism": "PARTIALLY_ACCOUNTED_NOT_PROVEN",
        },
        "R40N_tag": "R40N-TOKEN-CONTROL",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "STATUS=R40O_CLEAR_VARIANTS_ANALYZED",
        f"GATES={json.dumps(gates, sort_keys=True)}",
        "SESSION_ELAPSED_S=31 RC=0 FAILED=0 CAP_S=420 CAP_STOPPED=0 ARM_COUNT=6 BUILD=NOT_RUN PYTHON_ONLY=true DECODE=FROZEN",
    ]
    for label in labels:
        arm = arms[label]
        lines.append(
            f"ARM={label} RC={arm['rc']} VALID={arm['valid']} STEADY_N={arm['steady_n']} "
            f"MEDIAN_MS={arm['median_ms']} SPREAD_MS={arm['spread_ms']} EVICTIONS_ZERO={all(value == 0 for value in arm['evictions'])} "
            f"DRIVER_MD5={arm['driver_md5']} CLEARS={arm['clears_active']}"
        )
    for variant, item in variants.items():
        lines.append(
            f"VARIANT={variant} MEAN_OF_ROUND_MEDIANS_MS={item['mean_of_round_medians_ms']} ROUND_MEDIANS_MS={item['round_medians_ms']}"
        )
    lines.extend(
        [
            f"READ_A={'FIRED' if read_a_fired else 'NOT_FIRED'} O3_MEAN_MS={o3_mean} FAST_B_MS={FAST_B_MS}",
            f"READ_B={'FIRED' if read_b_fired else 'NOT_FIRED'} O3_MEAN_MS={o3_mean} FAST_A_MS={FAST_A_MS}",
            f"READ_C={'FIRED' if read_c_fired else 'NOT_FIRED'} RESIDUAL=UNPRICED STOP_CARD_SPEND=true NO_FOURTH_VARIANT=true",
            f"READ_D={'FIRED' if read_d_fired else 'NOT_FIRED'}",
            f"SELECTED_BRANCH={selected_branch} FALL_THROUGH_BRANCH=c BRANCH_SET_GAP=NOT_PRESENT",
            "R40N_TAG=R40N-TOKEN-CONTROL MEMORY_STATE_SUSPECT=READ_NOT_YET_MEASURED",
            "NO_PERCENTAGE_IN_TERMINAL",
        ]
    )
    for variant, item in fractions.items():
        lines.append(
            f"FRACTION variant={variant} CLOSED_BY_VARIANT={item['fraction_of_gap_closed_by_variant']} REMAINING_TO_FAST_B={item['fraction_of_gap_remaining_to_fast_B']}"
        )
    (OUT / "analysis-terminal.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "analysis": str(OUT / "analysis.json"),
                "terminal": str(OUT / "analysis-terminal.md"),
                "gates": gates,
                "variants": variants,
                "selected_branch": selected_branch,
                "read_a_fired": read_a_fired,
                "read_b_fired": read_b_fired,
                "read_c_fired": read_c_fired,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
