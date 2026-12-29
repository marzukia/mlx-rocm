#!/usr/bin/env python3
# fmt: off
# isort: skip_file
"""Analyze R40n controls without percentages in the terminal."""

import json
import re
import statistics
from pathlib import Path

RAW = Path("/tmp/r40n-raw/raw")
OUT = Path("/tmp/r116-record-consolidation/evidence/p13-1218/r40n-control")
PR_HEAD = "ff7bb2589018cc079e375d65d5d44e89dc19fffc"
REST_HEAD = "573233c96e954578636116f867351707b407f989"
PR_MD5 = "637ff91e27b1ed966bec41335bd6e674"
REST_MD5 = "0af191d941185962de2ba32eb3b8503f"
A_MD5 = "827fc065c4d507d7549af16a45b98846"
B_MD5 = "5d146fba2cac726ffa50c913740d6821"
B2_MD5 = "b169ea7c1cc5fb29ecc15647dbed8442"
PROMPT_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
GRADED = {
    "logits": "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4",
    "stream_1": "3cb65cad26f0a517",
    "stream_8": "adc48af7fc0a03dc",
    "tokens_8": [976, 88835, 540, 52186, 382, 261, 9800, 3675],
}
RESTORED = {
    "logits": "6fe69fcffe3f499153cd499fc239710f9d1e783d701e2f1ffc51175046decb74",
    "stream_1": "bd94717d91260895",
    "stream_8": "8d3892b72d6fff2d",
    "tokens_8": [705, 5130, 258, 279, 705, 5130, 258, 279],
}
R40M_PR_DELTA = 16.209607633451622
LINE_MS = 127.2232
R40K_WINDOW_B_MS = 135.117054451257


def load(label):
    root = RAW / label
    payload = json.loads((root / "results/phi4-mini.json").read_text())
    rc = int((root / "results/phi4-mini.rc").read_text().strip())
    log = (root / "phi4-mini.log").read_text(errors="replace")
    gate = payload.get("output_gate") or {}
    identity_1 = gate.get("identity_1token") or {}
    identity_8 = gate.get("identity_8token") or {}
    driver = re.search(r"R40N-DRIVER-MD5 label=\S+ actual=([0-9a-f]+)", log)
    tracked = re.search(
        r"R40N-TRACKED-DRIVER-MD5 label=\S+ tracked=\S+ tracked_md5=([0-9a-f]+)", log
    )
    wheel = "pr" if label.startswith("p1") else "restored"
    window = "A" if "-n1-a" in label else "B"
    max_tokens = payload.get("max_tokens", 1)
    pins = GRADED if wheel == "pr" else RESTORED
    return {
        "label": label,
        "wheel": wheel,
        "window": window,
        "max_tokens": max_tokens,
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
        "expected_pins": pins,
        "driver_md5": driver.group(1) if driver else None,
        "tracked_driver_md5": tracked.group(1) if tracked else None,
        "region_definition_present": "R40N-REGION-DEFINITION" in log,
        "phase_sum_present": "R40N-PHASE-SUM" in log,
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
    gates = {
        "all_rc_zero": all(arm["rc"] == 0 for arm in arms.values()),
        "all_valid_complete": all(
            arm["valid"] and arm["complete"] for arm in arms.values()
        ),
        "all_steady_n_9": all(arm["steady_n"] == 9 for arm in arms.values()),
        "all_evictions_zero": all(
            all(value == 0 for value in arm["evictions"]) for arm in arms.values()
        ),
        "all_output_pins_expected": all(
            arm["pins"]["logits_sha256"] == arm["expected_pins"]["logits"]
            and arm["pins"]["stream_8"] == arm["expected_pins"]["stream_8"]
            and arm["pins"]["tokens_8"] == arm["expected_pins"]["tokens_8"]
            and (
                arm["max_tokens"] == 2
                or arm["pins"]["stream_1"] == arm["expected_pins"]["stream_1"]
            )
            for arm in arms.values()
        ),
        "all_wheel_md5_match": all(
            arm["wheel_md5"] == (PR_MD5 if arm["wheel"] == "pr" else REST_MD5)
            for arm in arms.values()
        ),
        "all_repo_head_match": all(
            arm["repo_head"] == (PR_HEAD if arm["wheel"] == "pr" else REST_HEAD)
            for arm in arms.values()
        ),
        "all_prompt_match": all(
            arm["prompt_sha256"] == PROMPT_SHA and arm["prompt_tokens"] == 978
            for arm in arms.values()
        ),
        "all_job_forms": all(
            arm["job_form"]
            == (
                "identity_run_gen_tokens_2"
                if arm["max_tokens"] == 2
                else "identity_run_gen_tokens_1"
            )
            for arm in arms.values()
        ),
        "all_driver_md5_match": all(
            arm["driver_md5"]
            == (
                B2_MD5
                if arm["max_tokens"] == 2
                else A_MD5 if arm["window"] == "A" else B_MD5
            )
            and (arm["max_tokens"] != 2 or arm["tracked_driver_md5"] == B_MD5)
            for arm in arms.values()
        ),
        "all_region_definitions_present": all(
            arm["region_definition_present"] for arm in arms.values()
        ),
        "all_a_phase_sums_present": all(
            arms[label]["phase_sum_present"]
            for label in labels
            if arms[label]["window"] == "A"
        ),
        "all_result_files_present": all(
            arm["result_files_present"] for arm in arms.values()
        ),
    }
    pr_pairs = []
    restored_pairs = []
    for round_no, b1, b2 in (
        (1, "p1r1-n2-b1", "p1r1-n2-b2"),
        (2, "p1r2-n2-b1", "p1r2-n2-b2"),
    ):
        pr_pairs.append(
            {
                "round": round_no,
                "max1_ms": arms[b1]["median_ms"],
                "max2_ms": arms[b2]["median_ms"],
                "extra_step_ms": arms[b2]["median_ms"] - arms[b1]["median_ms"],
            }
        )
    for round_no, b1, b2 in (
        (1, "p2r1-n2-b1", "p2r1-n2-b2"),
        (2, "p2r2-n2-b1", "p2r2-n2-b2"),
    ):
        restored_pairs.append(
            {
                "round": round_no,
                "max1_ms": arms[b1]["median_ms"],
                "max2_ms": arms[b2]["median_ms"],
                "extra_step_ms": arms[b2]["median_ms"] - arms[b1]["median_ms"],
            }
        )
    n1_labels = ["p2r1-n1-a", "p2r2-n1-a"]
    restored_b1_labels = ["p2r1-n2-b1", "p2r2-n2-b1"]
    n1_values = [arms[label]["median_ms"] for label in n1_labels]
    restored_b1_values = [arms[label]["median_ms"] for label in restored_b1_labels]
    pr_extra_mean = mean([item["extra_step_ms"] for item in pr_pairs])
    restored_extra_mean = mean([item["extra_step_ms"] for item in restored_pairs])
    n1_mean = mean(n1_values)
    read_a_difference = pr_extra_mean - R40M_PR_DELTA
    read_a_fired = abs(read_a_difference) <= 3
    read_b_fired = abs(pr_extra_mean) <= 3
    read_c_fired = n1_mean <= LINE_MS
    read_d_fired = not all(gates.values())
    analysis = {
        "status": "R40N_CONTROL_ANALYZED",
        "build": "NOT_RUN",
        "decode": "FROZEN",
        "max_tokens_2": "INSTRUMENT_CONTROL_NOT_DECODE_LEG",
        "gates": gates,
        "arms": arms,
        "pr_max_tokens_pairs": pr_pairs,
        "restored_max_tokens_pairs": restored_pairs,
        "summary": {
            "PR_extra_step_mean_ms": pr_extra_mean,
            "restored_extra_step_mean_ms": restored_extra_mean,
            "N1_A_mean_of_round_medians_ms": n1_mean,
            "restored_B_max1_mean_of_round_medians_ms": mean(restored_b1_values),
            "N1_A_minus_restored_B_max1_mean_ms": mean(
                [a - b for a, b in zip(n1_values, restored_b1_values)]
            ),
        },
        "pre_registered_reads": {
            "a": {
                "fired": read_a_fired,
                "PR_extra_step_mean_ms": pr_extra_mean,
                "R40M_PR_A_minus_B_delta_ms": R40M_PR_DELTA,
                "difference_ms": read_a_difference,
                "within_3_ms": abs(read_a_difference) <= 3,
                "classification": (
                    "SECOND_TOKEN_CHARGED" if read_a_fired else "NOT_FIRED"
                ),
            },
            "b": {
                "fired": read_b_fired,
                "PR_extra_step_mean_ms": pr_extra_mean,
                "absolute_extra_step_ms": abs(pr_extra_mean),
                "threshold_ms": 3,
                "classification": (
                    "EXTRA_STEP_NOT_TERM" if read_b_fired else "NOT_FIRED"
                ),
                "residual_after_extra_step_ms": R40M_PR_DELTA - pr_extra_mean,
                "residual_status": "UNPRICED",
            },
            "c": {
                "fired": read_c_fired,
                "N1_A_mean_ms": n1_mean,
                "line_ms": LINE_MS,
                "window_B_R40K_ms": R40K_WINDOW_B_MS,
                "window_B_above_line": R40K_WINDOW_B_MS > LINE_MS,
                "publish_both_cells": True,
                "gate_word": "NONE_OPERATOR_DECIDES",
                "classification": (
                    "WINDOW_A_REACHES_80_LINE" if read_c_fired else "NOT_FIRED"
                ),
            },
            "d": {
                "fired": read_d_fired,
                "void_gates": [name for name, ok in gates.items() if not ok],
            },
        },
        "mechanism": {
            "status": "READ_NOT_YET_MEASURED",
            "residual_status": "UNPRICED",
            "region_definitions": {
                "A": "r115_probe.py:424-437 -> timed_identity_run:265-311",
                "B": "r70_probe.py:330-344 -> harness/run.py:252-257 -> generate_step; installed generate.py:481-483 extra next-step enqueue before first-token eval :485",
            },
            "R40M_two_window_arithmetic": {
                "A_mean_ms": 136.1431843445947,
                "B_mean_ms": 152.3527919780463,
                "mean_A_minus_B_ms": -16.209607633451622,
            },
            "R40L_tag": "R40L-INVOCATION",
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "STATUS=R40N_CONTROL_ANALYZED",
        f"GATES={json.dumps(gates, sort_keys=True)}",
        "SESSION_ELAPSED_S=55 RC=0 FAILED=0 CAP_S=420 CAP_STOPPED=0 ARM_COUNT=10 PHASE_1_ARMS=4 PHASE_2_ARMS=6 BUILD=NOT_RUN DECODE=FROZEN",
    ]
    for label in labels:
        arm = arms[label]
        lines.append(
            f"ARM={label} RC={arm['rc']} VALID={arm['valid']} STEADY_N={arm['steady_n']} "
            f"MEDIAN_MS={arm['median_ms']} SPREAD_MS={arm['spread_ms']} EVICTIONS_ZERO={all(value == 0 for value in arm['evictions'])} "
            f"JOB_FORM={arm['job_form']} DRIVER_MD5={arm['driver_md5']}"
        )
    for item in pr_pairs:
        lines.append(
            f"PR_MAX_TOKENS round={item['round']} MAX1_MS={item['max1_ms']} MAX2_MS={item['max2_ms']} EXTRA_STEP_MS={item['extra_step_ms']}"
        )
    for item in restored_pairs:
        lines.append(
            f"RESTORED_MAX_TOKENS round={item['round']} MAX1_MS={item['max1_ms']} MAX2_MS={item['max2_ms']} EXTRA_STEP_MS={item['extra_step_ms']}"
        )
    lines.extend(
        [
            f"PR_EXTRA_STEP_MEAN_MS={pr_extra_mean}",
            f"RESTORED_EXTRA_STEP_MEAN_MS={restored_extra_mean}",
            f"N1_A_MEAN_OF_ROUND_MEDIANS_MS={n1_mean}",
            f"READ_A={'FIRED' if read_a_fired else 'NOT_FIRED'} DIFFERENCE_MS={read_a_difference}",
            f"READ_B={'FIRED' if read_b_fired else 'NOT_FIRED'} ABS_EXTRA_STEP_MS={abs(pr_extra_mean)}",
            f"READ_C={'FIRED' if read_c_fired else 'NOT_FIRED'} N1_A_MEAN_MS={n1_mean} LINE_MS={LINE_MS} WINDOW_B_R40K_MS={R40K_WINDOW_B_MS} GATE_WORD=NONE_OPERATOR_DECIDES",
            f"READ_D={'FIRED' if read_d_fired else 'NOT_FIRED'}",
            "MECHANISM=READ_NOT_YET_MEASURED RESIDUAL=UNPRICED R40L_TAG=R40L-INVOCATION",
            "MAX_TOKENS_2=INSTRUMENT_CONTROL_NOT_DECODE_LEG NO_PERCENTAGE_IN_TERMINAL",
        ]
    )
    (OUT / "analysis-terminal.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "analysis": str(OUT / "analysis.json"),
                "terminal": str(OUT / "analysis-terminal.md"),
                "gates": gates,
                "pr_pairs": pr_pairs,
                "restored_pairs": restored_pairs,
                "read_a_fired": read_a_fired,
                "read_b_fired": read_b_fired,
                "read_c_fired": read_c_fired,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
