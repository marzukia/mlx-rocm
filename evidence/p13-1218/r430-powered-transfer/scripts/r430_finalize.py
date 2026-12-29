#!/usr/bin/env python3
import json
import math
import statistics
import sys
from pathlib import Path

FACES = ("phi4-mini", "llama31-8b", "qwen35-4b", "mistral-7b")
EXPECTED_HEAD = "88bccd9fb5fd575242236bd992eeb91e15114faf"
EXPECTED_WHEEL = "bcef4da3ccaaac8b82aa09d71307c2d0"


def mean_sem(values):
    return statistics.mean(values), statistics.stdev(values) / math.sqrt(len(values))


def trimmed_two_two(values):
    trimmed = list(values)
    for _ in range(2):
        trimmed.remove(max(trimmed))
        trimmed.remove(min(trimmed))
    return trimmed


def main():
    root = Path(sys.argv[1])
    rows = [json.loads(path.read_text()) for path in root.rglob("arm-summary.json")]
    if len(rows) != 64:
        raise SystemExit(f"EXPECTED_64_ARM_SUMMARIES got={len(rows)}")
    by_key = {(row["face"], row["pair"], row["arm"]): row for row in rows}
    results = []
    all_hard_failures = []
    for face in FACES:
        face_failures = []
        pairs = []
        for pair in range(1, 9):
            off = by_key.get((face, pair, "off"))
            on = by_key.get((face, pair, "on"))
            if off is None or on is None:
                face_failures.append(f"missing face={face} pair={pair}")
                continue
            off_walls = off["walls_ms"]
            on_walls = on["walls_ms"]
            if len(off_walls) != 10 or len(on_walls) != 10:
                face_failures.append(f"steady_count face={face} pair={pair}")
                continue
            differences = [a - b for a, b in zip(off_walls, on_walls)]
            trimmed = trimmed_two_two(differences)
            off_gate = off["output_gate"]
            on_gate = on["output_gate"]
            digest_keys = (
                "generated_token_ids",
                "stream_sha",
                "logits_sha256",
                "last_logits_shape",
            )
            digest_match = all(
                off_gate.get(key) == on_gate.get(key) for key in digest_keys
            )
            if not digest_match:
                face_failures.append(f"output_digest_mismatch face={face} pair={pair}")
            if off["prompt_sha256"] != on["prompt_sha256"]:
                face_failures.append(f"prompt_digest_mismatch face={face} pair={pair}")
            pairs.append(
                {
                    "pair": pair,
                    "off_mean_ms": statistics.mean(off_walls),
                    "on_mean_ms": statistics.mean(on_walls),
                    "off_median_ms": statistics.median(off_walls),
                    "on_median_ms": statistics.median(on_walls),
                    "pair_mean_gain_ms": statistics.mean(differences),
                    "pair_median_gain_ms": statistics.median(differences),
                    "pair_trimmed_mean_ms": statistics.mean(trimmed),
                    "trimmed_differences_ms": trimmed,
                    "output_digest_match": digest_match,
                }
            )
        if len(pairs) != 8:
            results.append(
                {"face": face, "status": "INCOMPLETE", "hard_failures": face_failures}
            )
            all_hard_failures.extend(face_failures)
            continue
        trimmed_gains = [pair["pair_trimmed_mean_ms"] for pair in pairs]
        trimmed_gain, pair_sem = mean_sem(trimmed_gains)
        mean_gains = [pair["pair_mean_gain_ms"] for pair in pairs]
        mean_gain, mean_pair_sem = mean_sem(mean_gains)
        median_gains = [pair["pair_median_gain_ms"] for pair in pairs]
        median_gain, median_pair_sem = mean_sem(median_gains)
        off_means = [pair["off_mean_ms"] for pair in pairs]
        _, off_sem = mean_sem(off_means)
        off_medians = [pair["off_median_ms"] for pair in pairs]
        on_medians = [pair["on_median_ms"] for pair in pairs]
        off_median_of_medians = statistics.median(off_medians)
        on_median_of_medians = statistics.median(on_medians)
        treated_minus_control = on_median_of_medians - off_median_of_medians
        positive_pairs = sum(value > 0 for value in trimmed_gains)
        gain_bar = trimmed_gain >= 2.0
        resolution_bar = trimmed_gain >= 3 * pair_sem
        signs_pass = positive_pairs >= 7
        paired_band = 3 * pair_sem
        median_regression = treated_minus_control > paired_band
        trimmed_regression = trimmed_gain < -paired_band
        regression_beyond_band = median_regression or trimmed_regression
        gates_pass = not face_failures
        status = (
            "PASS"
            if all(
                (
                    gain_bar,
                    resolution_bar,
                    signs_pass,
                    not regression_beyond_band,
                    gates_pass,
                )
            )
            else "FAIL"
        )
        results.append(
            {
                "face": face,
                "status": status,
                "trimmed_gain_ms": trimmed_gain,
                "pair_sem_ms": pair_sem,
                "untouched_off_sem_ms": off_sem,
                "gain_ge_2ms": gain_bar,
                "gain_ge_3x_pair_sem": resolution_bar,
                "positive_pairs": positive_pairs,
                "paired_band_ms": paired_band,
                "treated_minus_control_median_of_medians_ms": treated_minus_control,
                "median_regression": median_regression,
                "trimmed_regression": trimmed_regression,
                "regression_beyond_band": regression_beyond_band,
                "mean_gain_ms": mean_gain,
                "mean_pair_sem_ms": mean_pair_sem,
                "median_of_pairs_gain_ms": median_gain,
                "median_pair_sem_ms": median_pair_sem,
                "off_median_of_medians_ms": off_median_of_medians,
                "on_median_of_medians_ms": on_median_of_medians,
                "pairs": pairs,
                "hard_failures": face_failures,
            }
        )
        all_hard_failures.extend(face_failures)
    pass_faces = sum(row["status"] == "PASS" for row in results)
    overall = "PASS" if len(results) == 4 and pass_faces == 4 else "FAIL"
    read = (
        "SHIPS_SECOND_CHANGE_AFTER_PR21" if pass_faces >= 3 else "PHI4_ONLY_BRANCH_ITEM"
    )
    payload = {
        "status": overall,
        "read": read,
        "pass_faces": pass_faces,
        "source_head": EXPECTED_HEAD,
        "wheel_so_md5": EXPECTED_WHEEL,
        "pairs": 32,
        "arms": 64,
        "processes": 64,
        "repetitions_per_arm": 11,
        "steady_reps_per_arm": 10,
        "acceptance_formula": "trimmed 2/2 pair mean >= 2.0 ms AND >= 3 * between-pair SEM AND >= 7/8 positive trimmed pair signs; regression when treated median-of-medians is slower than control by more than 3 * pair SEM; all arm/output gates required",
        "faces": results,
        "hard_failures": all_hard_failures,
    }
    elapsed_path = root / "ELAPSED.txt"
    if elapsed_path.is_file():
        payload["elapsed"] = dict(
            line.split("=", 1)
            for line in elapsed_path.read_text().splitlines()
            if "=" in line
        )
    (root / "RESULTS.json").write_text(json.dumps(payload, indent=2) + "\n")
    lines = []
    for row in results:
        if row["status"] == "INCOMPLETE":
            lines.append(f"R430_FACE face={row['face']} status=INCOMPLETE")
            continue
        lines.append(
            f"R430_FACE face={row['face']} status={row['status']} trimmed_gain_ms={row['trimmed_gain_ms']:.9f} "
            f"pair_sem_ms={row['pair_sem_ms']:.9f} untouched_off_sem_ms={row['untouched_off_sem_ms']:.9f} "
            f"positive_pairs={row['positive_pairs']}/8 paired_band_ms={row['paired_band_ms']:.9f} "
            f"treated_minus_control_median_of_medians_ms={row['treated_minus_control_median_of_medians_ms']:.9f} "
            f"mean_gain_ms={row['mean_gain_ms']:.9f} median_of_pairs_gain_ms={row['median_of_pairs_gain_ms']:.9f}"
        )
    lines.append(
        "R430_COUNT pairs=32 arms=64 processes=64 repetitions_per_arm=11 steady_reps=10"
    )
    lines.append(
        f"R430_STATUS={overall} READ={read} PASS_FACES={pass_faces} ARMS=64 PROCESSES=64 STEADY_REPS_PER_ARM=10 SOURCE_HEAD={EXPECTED_HEAD} WHEEL_MD5={EXPECTED_WHEEL}"
    )
    if "elapsed" in payload:
        lines.append(
            f"R430_ELAPSED start_iso={payload['elapsed']['start_iso']} done_iso={payload['elapsed']['done_iso']} elapsed_s={payload['elapsed']['elapsed_s']}"
        )
    (root / "RESULTS.txt").write_text("\n".join(lines) + "\n")
    terminal = (
        "# R430 powered transfer terminal\n\n"
        + "\n".join(lines)
        + "\n\nNo PR head move, merge, deploy, anchor change, or vLLM touch.\n"
    )
    (root / "TERMINAL.md").write_text(terminal)
    print(
        json.dumps(
            {
                "status": overall,
                "read": read,
                "pass_faces": pass_faces,
                "faces": [
                    {
                        "face": row["face"],
                        "status": row["status"],
                        "trimmed_gain_ms": row.get("trimmed_gain_ms"),
                        "pair_sem_ms": row.get("pair_sem_ms"),
                        "untouched_off_sem_ms": row.get("untouched_off_sem_ms"),
                    }
                    for row in results
                ],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
