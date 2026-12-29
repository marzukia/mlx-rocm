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


def main():
    root = Path(sys.argv[1])
    rows = [json.loads(path.read_text()) for path in root.rglob("arm-summary.json")]
    if len(rows) != 24:
        raise SystemExit(f"EXPECTED_24_ARM_SUMMARIES got={len(rows)}")
    by_key = {(row["face"], row["pair"], row["arm"]): row for row in rows}
    results = []
    all_hard_failures = []
    for face in FACES:
        face_failures = []
        pairs = []
        for pair in (1, 2, 3):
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
                    "pair_mean_gain_ms": statistics.mean(differences),
                    "pair_median_gain_ms": statistics.median(differences),
                    "differences_ms": differences,
                    "output_digest_match": digest_match,
                }
            )
        if len(pairs) != 3:
            results.append(
                {"face": face, "status": "INCOMPLETE", "hard_failures": face_failures}
            )
            all_hard_failures.extend(face_failures)
            continue
        pair_gains = [pair["pair_mean_gain_ms"] for pair in pairs]
        gain, pair_sem = mean_sem(pair_gains)
        off_means = [pair["off_mean_ms"] for pair in pairs]
        _, off_sem = mean_sem(off_means)
        median_gains = [pair["pair_median_gain_ms"] for pair in pairs]
        median_gain, median_pair_sem = mean_sem(median_gains)
        signs = sum(value > 0 for value in pair_gains)
        gain_bar = gain >= 2.0
        untouched_sem_bar = gain >= 3 * off_sem
        signs_pass = signs == 3
        paired_low = gain - 3 * pair_sem
        regression_beyond_band = gain < -3 * pair_sem
        gates_pass = not face_failures
        status = (
            "PASS"
            if all(
                (
                    gain_bar,
                    untouched_sem_bar,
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
                "gain_ms": gain,
                "pair_sem_ms": pair_sem,
                "untouched_off_sem_ms": off_sem,
                "gain_ge_2ms": gain_bar,
                "gain_ge_3x_untouched_sem": untouched_sem_bar,
                "positive_pairs": signs,
                "paired_band_low_ms": paired_low,
                "regression_beyond_band": regression_beyond_band,
                "median_of_pairs_gain_ms": median_gain,
                "median_pair_sem_ms": median_pair_sem,
                "pairs": pairs,
                "hard_failures": face_failures,
            }
        )
        all_hard_failures.extend(face_failures)
    overall = (
        "PASS"
        if len(results) == 4 and all(row["status"] == "PASS" for row in results)
        else "FAIL"
    )
    payload = {
        "status": overall,
        "source_head": EXPECTED_HEAD,
        "wheel_so_md5": EXPECTED_WHEEL,
        "steady_reps_per_arm": 10,
        "timed_runs": 24,
        "acceptance_formula": "gain >= 2.0 ms AND gain >= 3 * untouched OFF between-process SEM AND 3/3 positive pair means AND gain >= -3 * paired SEM; all arm/output gates required",
        "faces": results,
        "hard_failures": all_hard_failures,
    }
    (root / "RESULTS.json").write_text(json.dumps(payload, indent=2) + "\n")
    lines = []
    for row in results:
        if row["status"] == "INCOMPLETE":
            lines.append(f"R428_FACE face={row['face']} status=INCOMPLETE")
            continue
        lines.append(
            f"R428_FACE face={row['face']} status={row['status']} gain_ms={row['gain_ms']:.9f} "
            f"pair_sem_ms={row['pair_sem_ms']:.9f} untouched_off_sem_ms={row['untouched_off_sem_ms']:.9f} "
            f"positive_pairs={row['positive_pairs']}/3 paired_band_low_ms={row['paired_band_low_ms']:.9f} "
            f"median_of_pairs_gain_ms={row['median_of_pairs_gain_ms']:.9f}"
        )
    lines.append(
        f"R428_STATUS={overall} TIMED_RUNS=24 STEADY_REPS_PER_ARM=10 SOURCE_HEAD={EXPECTED_HEAD} WHEEL_MD5={EXPECTED_WHEEL}"
    )
    (root / "RESULTS.txt").write_text("\n".join(lines) + "\n")
    terminal = (
        "# R428 transfer A/B terminal\n\n"
        + "\n".join(lines)
        + "\n\nNo PR head move, merge, deploy, anchor change, or vLLM touch.\n"
    )
    (root / "TERMINAL.md").write_text(terminal)
    print(
        json.dumps(
            {
                "status": overall,
                "faces": [
                    {
                        "face": row["face"],
                        "status": row["status"],
                        "gain_ms": row.get("gain_ms"),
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
