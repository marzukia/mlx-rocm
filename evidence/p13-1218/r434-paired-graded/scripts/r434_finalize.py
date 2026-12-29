#!/usr/bin/env python3
import json
import statistics
import sys
from pathlib import Path

EXPECTED_HEAD = "3bb833cbf45aa097a0c6d6849f821dfe6e28f4d2"
EXPECTED_WHEEL = "30e465268d539206082cfb8a48d07702"
LABELS = ["P1A", "P1B", "P2B", "P2A"]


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
        if data.get("job_form") != "identity_run_gen_tokens_1":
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
        print(
            f"R434_ARM label={label} median_ms={median:.9f} steady_n={data['steady']['n']} prompt_tokens={data['prompt_tokens']} prompt_sha256={data['prompt_sha256']} wheel_md5={data['wheel_so_md5']}"
        )
    readout = "UNRESOLVED"
    if all(label in medians for label in LABELS):
        pair1 = [medians["P1A"], medians["P1B"]]
        pair2 = [medians["P2B"], medians["P2A"]]
        spread1 = abs(pair1[0] - pair1[1])
        pair1_median = statistics.median(pair1)
        pair2_median = statistics.median(pair2)
        between = abs(pair1_median - pair2_median)
        threshold = 2 * spread1
        readout = "POINT" if between <= threshold else "RANGE"
        print(
            f"R434_PAIR pair=1 within_pair_spread_ms={spread1:.9f} pair_median_ms={pair1_median:.9f}"
        )
        print(
            f"R434_PAIR pair=2 within_pair_spread_ms={abs(pair2[0] - pair2[1]):.9f} pair_median_ms={pair2_median:.9f}"
        )
        print(
            f"R434_ACCEPTANCE between_pair_difference_ms={between:.9f} threshold_ms={threshold:.9f} readout={readout}"
        )
        if readout == "POINT":
            point = statistics.median([medians[label] for label in LABELS])
            print(f"R434_GRADED readout=POINT median_ms={point:.9f}")
        else:
            values = [medians[label] for label in LABELS]
            print(
                f"R434_GRADED readout=RANGE min_ms={min(values):.9f} max_ms={max(values):.9f}"
            )
    status = "COMPLETE" if run_rc == 0 and not errors and len(medians) == 4 else "FAIL"
    print(
        "R434_COUNT pairs=2 arms=4 processes=4 repetitions_per_arm=11 cold_excluded=1 steady_reps=10 total_repetitions=44"
    )
    print(
        f"R434_STATUS={status} completed_arms={len(medians)} expected_arms=4 processes=4 errors={len(errors)} elapsed_s={elapsed} readout={readout} source_head={EXPECTED_HEAD} wheel_md5={EXPECTED_WHEEL}"
    )
    for error in errors:
        print(f"R434_ERROR {error}")
    return 0 if status == "COMPLETE" else 1


if __name__ == "__main__":
    sys.exit(main())
