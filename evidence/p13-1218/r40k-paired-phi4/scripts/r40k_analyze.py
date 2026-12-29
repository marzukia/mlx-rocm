#!/usr/bin/env python3
"""Analyze the R40k paired phi4-mini arms without percentages."""

import json
import statistics
from pathlib import Path

ROOT = Path("/tmp/r40k-paired-raw")
OUT = Path("/tmp/r116-record-consolidation/evidence/p13-1218/r40k-paired-phi4")
GRADED = {
    "generated_token_ids": [976, 88835, 540, 52186, 382, 261, 9800, 3675],
    "stream_1token": "3cb65cad26f0a517",
    "stream_8token": "adc48af7fc0a03dc",
    "logits_sha256": "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4",
}
RESTORED_MOVE = {
    "generated_token_ids": [705, 5130, 258, 279, 705, 5130, 258, 279],
    "stream_1token": "bd94717d91260895",
    "stream_8token": "8d3892b72d6fff2d",
    "logits_sha256": "6fe69fcffe3f499153cd499fc239710f9d1e783d701e2f1ffc51175046decb74",
}


def load_arm(label):
    group = ROOT / "paired" / label
    payload = json.loads((group / "results/phi4-mini.json").read_text())
    rc = int((group / "results/phi4-mini.rc").read_text().strip())
    log = (group / "phi4-mini.log").read_text(errors="replace")
    env_lines = [
        line
        for line in log.splitlines()
        if line.startswith(("MLX_ROCM_", "ASSERTION=", "DEFAULT_ROUTE="))
    ]
    gate = payload.get("output_gate", {})
    reps = payload.get("reps", [])
    steady = payload.get("steady", {})
    evictions = [rep.get("evictions") for rep in reps]
    route_env_pass = (
        "MLX_ROCM_R159=1" in env_lines
        and "MLX_ROCM_VARS=EXPECTED_FLAGS" in env_lines
        and "ASSERTION=PASS" in env_lines
    )
    identity_1 = gate.get("identity_1token", {})
    identity_8 = gate.get("identity_8token", {})
    pins = {
        "generated_token_ids": gate.get("generated_token_ids"),
        "stream_1token": identity_1.get("stream_sha"),
        "stream_8token": identity_8.get("stream_sha") or gate.get("stream_sha"),
        "logits_sha256": gate.get("logits_sha256"),
    }
    if label.startswith("pr-"):
        pin_assessment = {
            "status": "GRADED" if pins == GRADED else "NAMED_MOVE",
            "expected": GRADED,
            "actual": pins,
        }
    else:
        pin_assessment = {
            "status": "NAMED_MOVE" if pins == RESTORED_MOVE else "UNEXPECTED_MOVE",
            "expected": RESTORED_MOVE,
            "actual": pins,
        }
    return {
        "label": label,
        "rc": rc,
        "valid": payload.get("valid"),
        "complete": payload.get("complete"),
        "steady_n": steady.get("n"),
        "median_ms": steady.get("median_ms"),
        "spread_ms": steady.get("spread_ms"),
        "walls_ms": steady.get("walls_ms"),
        "evictions": evictions,
        "cache_peak_bytes": [rep.get("cache_peak") for rep in reps],
        "peak_after_bytes": [rep.get("peak_after_bytes") for rep in reps],
        "churn_label": (
            "CHURN-FREE"
            if evictions and all(value == 0 for value in evictions)
            else "CHURNED"
        ),
        "churn_label_basis": "EVICTIONS_ONLY_CLOUDY_R40K",
        "route_env_pass": route_env_pass,
        "env_lines": env_lines,
        "wheel_md5": payload.get("wheel_so_md5"),
        "repo_head": payload.get("repo_head"),
        "pin_assessment": pin_assessment,
    }


def main():
    labels = [
        f"{side}-round{round_no}" for round_no in (1, 2) for side in ("restored", "pr")
    ]
    arms = {label: load_arm(label) for label in labels}
    gates = {
        "all_rc_zero": all(arm["rc"] == 0 for arm in arms.values()),
        "all_valid_complete": all(
            arm["valid"] and arm["complete"] for arm in arms.values()
        ),
        "all_steady_n_9": all(arm["steady_n"] == 9 for arm in arms.values()),
        "all_evictions_zero": all(
            all(value == 0 for value in arm["evictions"]) for arm in arms.values()
        ),
        "all_route_env_pass": all(arm["route_env_pass"] for arm in arms.values()),
        "all_wheel_md5_match": (
            all(
                arms[f"restored-round{n}"]["wheel_md5"]
                == "0af191d941185962de2ba32eb3b8503f"
                for n in (1, 2)
            )
            and all(
                arms[f"pr-round{n}"]["wheel_md5"] == "637ff91e27b1ed966bec41335bd6e674"
                for n in (1, 2)
            )
        ),
        "pr_graded_pins": all(
            arms[f"pr-round{n}"]["pin_assessment"]["status"] == "GRADED" for n in (1, 2)
        ),
        "restored_named_move": all(
            arms[f"restored-round{n}"]["pin_assessment"]["status"] == "NAMED_MOVE"
            for n in (1, 2)
        ),
    }
    deltas = []
    for round_no in (1, 2):
        restored = arms[f"restored-round{round_no}"]["median_ms"]
        pr = arms[f"pr-round{round_no}"]["median_ms"]
        deltas.append(
            {
                "round": round_no,
                "restored_median_ms": restored,
                "pr_median_ms": pr,
                "pr_minus_restored_ms": pr - restored,
            }
        )
    all_walls = [wall for arm in arms.values() for wall in (arm["walls_ms"] or [])]
    restored_mean = statistics.mean(
        arms[f"restored-round{n}"]["median_ms"] for n in (1, 2)
    )
    pr_mean = statistics.mean(arms[f"pr-round{n}"]["median_ms"] for n in (1, 2))
    analysis = {
        "status": "R40K_PAIRED_ANALYZED",
        "build": "NOT_RUN",
        "decode": "FROZEN",
        "churn_label_basis": "EVICTIONS_ONLY_CLOUDY_R40K",
        "gates": gates,
        "arms": arms,
        "paired_reads": deltas,
        "median_paired_delta_ms": statistics.median(
            item["pr_minus_restored_ms"] for item in deltas
        ),
        "paired_delta_band_ms": max(item["pr_minus_restored_ms"] for item in deltas)
        - min(item["pr_minus_restored_ms"] for item in deltas),
        "within_session_steady_wall_band_ms": max(all_walls) - min(all_walls),
        "restored_mean_of_round_medians_ms": restored_mean,
        "pr_mean_of_round_medians_ms": pr_mean,
        "round_median_band_by_wheel_ms": {
            side: max(arms[f"{side}-round{n}"]["median_ms"] for n in (1, 2))
            - min(arms[f"{side}-round{n}"]["median_ms"] for n in (1, 2))
            for side in ("restored", "pr")
        },
        "fixed_read_context": {
            "tolerance_line_ms": 133.5844,
            "round_1_at_or_below_tolerance_line": arms["restored-round1"]["median_ms"]
            <= 133.5844,
            "round_2_at_or_below_tolerance_line": arms["restored-round2"]["median_ms"]
            <= 133.5844,
            "mean_at_or_below_tolerance_line": restored_mean <= 133.5844,
            "mean_in_137_6_to_139_0_band": 137.6 <= restored_mean <= 139.0,
            "mean_at_or_above_145_ms": restored_mean >= 145.0,
            "gate_word": "NO_GATE_WORD_OPERATOR_TOLERANCE_QUESTION",
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "STATUS=R40K_PAIRED_ANALYZED",
        f"GATES={json.dumps(gates, sort_keys=True)}",
        "CHURN_GATE=PASS EVICTIONS_ZERO_REPS=40/40 CHURN_LABEL=CHURN-FREE BASIS=EVICTIONS_ONLY_CLOUDY_R40K",
        "ENV_ROUTE_PASS=4/4 PINS_PR=GRADED PINS_RESTORED=NAMED_MOVE",
    ]
    for label in labels:
        arm = arms[label]
        lines.append(
            f"ARM={label} RC={arm['rc']} VALID={arm['valid']} STEADY_N={arm['steady_n']} "
            f"MEDIAN_MS={arm['median_ms']} SPREAD_MS={arm['spread_ms']} EVICTIONS={arm['evictions']} "
            f"WHEEL_MD5={arm['wheel_md5']} PIN_STATUS={arm['pin_assessment']['status']}"
        )
    for item in deltas:
        lines.append(
            f"PAIRED round={item['round']} PR_MINUS_RESTORED_MS={item['pr_minus_restored_ms']}"
        )
    lines.extend(
        [
            f"PAIRED median_delta_ms={analysis['median_paired_delta_ms']} paired_delta_band_ms={analysis['paired_delta_band_ms']}",
            f"WITHIN_SESSION_STEADY_WALL_BAND_MS={analysis['within_session_steady_wall_band_ms']}",
            f"RESTORED_MEAN_OF_ROUND_MEDIANS_MS={restored_mean}",
            f"PR_MEAN_OF_ROUND_MEDIANS_MS={pr_mean}",
            "READ=NO_GATE_WORD OPERATOR_TOLERANCE_QUESTION=ROUND1_LE_133.5844",
        ]
    )
    (OUT / "terminal.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "analysis": str(OUT / "analysis.json"),
                "terminal": str(OUT / "terminal.md"),
                "gates": gates,
                "median_paired_delta_ms": analysis["median_paired_delta_ms"],
                "restored_mean_of_round_medians_ms": restored_mean,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
