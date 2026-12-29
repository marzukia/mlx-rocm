#!/usr/bin/env python3
import json
import statistics
import sys
from pathlib import Path

EXPECTED_HEAD = "3bb833cbf45aa097a0c6d6849f821dfe6e28f4d2"
EXPECTED_WHEEL = "30e465268d539206082cfb8a48d07702"
PHI4_80_LINE_MS = 127.2232
LABELS = ["A1", "B1", "A2", "B2"]
GEN_TOKENS = {"A1": 0, "B1": 1, "A2": 0, "B2": 1}


def main():
    out = Path(sys.argv[1])
    run_rc = int(sys.argv[3])
    elapsed = int(sys.argv[4])
    errors = []
    medians = {}
    for label in LABELS:
        path = out / "phi4-mini" / label / "phi4-mini-unprofiled.json"
        try:
            data = json.loads(path.read_text())
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{label}: {exc}")
            continue
        if data.get("repo_head") != EXPECTED_HEAD:
            errors.append(f"{label}:repo_head")
        if data.get("wheel_so_md5") != EXPECTED_WHEEL:
            errors.append(f"{label}:wheel_so_md5")
        if data.get("prompt_tokens") != 978:
            errors.append(f"{label}:prompt_tokens")
        if not data.get("prompt_sha256"):
            errors.append(f"{label}:prompt_sha256")
        if data.get("job_form") != f"identity_run_gen_tokens_{GEN_TOKENS[label]}":
            errors.append(f"{label}:job_form")
        if not data.get("valid") or not data.get("complete"):
            errors.append(f"{label}:valid_or_complete")
        if data.get("steady", {}).get("n") != 10:
            errors.append(f"{label}:steady_n")
        if data.get("output_gate", {}).get("count") != 8:
            errors.append(f"{label}:output_gate")
        median = data.get("steady", {}).get("median_ms")
        if median is None:
            errors.append(f"{label}:median_missing")
            continue
        medians[label] = median
        gate = "PASS" if median <= PHI4_80_LINE_MS else "FAIL"
        print(
            f"R435_ARM label={label} gen_tokens={GEN_TOKENS[label]} median_ms={median:.9f} steady_n={data['steady']['n']} prompt_tokens={data['prompt_tokens']} prompt_sha256={data['prompt_sha256']} wheel_md5={data['wheel_so_md5']} gate80={gate}"
        )
    readout = "UNRESOLVED"
    if all(label in medians for label in LABELS):
        pair_terms = [medians["B1"] - medians["A1"], medians["B2"] - medians["A2"]]
        a_difference = abs(medians["A1"] - medians["A2"])
        if a_difference <= 2.5:
            readout = "PAIRED_MEASUREMENT"
            mean_term = statistics.mean(pair_terms)
            spread = max(pair_terms) - min(pair_terms)
            print(
                f"R435_REGION readout=PAIRED_MEASUREMENT pair_1_B_minus_A_ms={pair_terms[0]:.9f} pair_2_B_minus_A_ms={pair_terms[1]:.9f} mean_ms={mean_term:.9f} spread_ms={spread:.9f} A_arm_difference_ms={a_difference:.9f}"
            )
        else:
            readout = "RANGE"
            print(
                f"R435_REGION readout=RANGE pair_1_B_minus_A_ms={pair_terms[0]:.9f} pair_2_B_minus_A_ms={pair_terms[1]:.9f} min_ms={min(pair_terms):.9f} max_ms={max(pair_terms):.9f} A_arm_difference_ms={a_difference:.9f} borrowed_band=CORROBORATION"
            )
        graded_values = [medians["B1"], medians["B2"]]
        graded_verdict = (
            "FAIL"
            if any(value > PHI4_80_LINE_MS for value in graded_values)
            else "PASS"
        )
        print(
            f"R435_GRADED_VERDICT={graded_verdict} min_ms={min(graded_values):.9f} max_ms={max(graded_values):.9f} wall_ms={PHI4_80_LINE_MS:.4f}"
        )
    status = "COMPLETE" if run_rc == 0 and not errors and len(medians) == 4 else "FAIL"
    print(
        "R435_COUNT pairs=2 arms=4 processes=4 repetitions_per_arm=11 cold_excluded=1 steady_reps=10 total_repetitions=44"
    )
    print(
        f"R435_STATUS={status} completed_arms={len(medians)} expected_arms=4 processes=4 errors={len(errors)} elapsed_s={elapsed} readout={readout} source_head={EXPECTED_HEAD} wheel_md5={EXPECTED_WHEEL}"
    )
    for error in errors:
        print(f"R435_ERROR {error}")
    return 0 if status == "COMPLETE" else 1


if __name__ == "__main__":
    sys.exit(main())
