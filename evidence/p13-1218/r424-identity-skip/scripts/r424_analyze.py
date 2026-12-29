#!/usr/bin/env python3
"""Reproduce R424 pair estimators, realized skip counts, gates, and tail read."""

import json
import math
import re
import statistics
from pathlib import Path

B = Path(__file__).resolve().parents[1]
RAW = B / "raw"
EXPECTED_HEAD = "88bccd9fb5fd575242236bd992eeb91e15114faf"
EXPECTED_WHEEL = "bcef4da3ccaaac8b82aa09d71307c2d0"


def load(path):
    return json.loads(path.read_text())


def run_dir(number):
    for arm in ("off", "on"):
        path = RAW / f"run{number}-{arm}"
        if path.exists():
            return arm, path
    raise FileNotFoundError(number)


def load_run(number):
    arm, path = run_dir(number)
    return arm, load(path / "phi4-mini-unprofiled.json")


def mean_sem(values):
    return statistics.mean(values), statistics.stdev(values) / math.sqrt(len(values))


def fisher_two_sided(a, b, c, d):
    n = a + b + c + d
    row1 = a + b
    col1 = a + c
    denominator = math.comb(n, col1)

    def probability(x):
        return math.comb(row1, x) * math.comb(n - row1, col1 - x) / denominator

    observed = probability(a)
    lo = max(0, col1 - (n - row1))
    hi = min(row1, col1)
    return sum(
        probability(x)
        for x in range(lo, hi + 1)
        if probability(x) <= observed * (1 + 1e-12)
    )


def main():
    pairs = []
    for number in range(1, 25, 2):
        arm1, first = load_run(number)
        _arm2, second = load_run(number + 1)
        off, on = (first, second) if arm1 == "off" else (second, first)
        off_walls = off["steady"]["walls_ms"]
        on_walls = on["steady"]["walls_ms"]
        if len(off_walls) != 20 or len(on_walls) != 20:
            raise RuntimeError(f"pair {number} does not have 20 steady reps")
        differences = [a - b for a, b in zip(off_walls, on_walls)]
        trimmed = differences.copy()
        for _ in range(2):
            trimmed.remove(max(trimmed))
            trimmed.remove(min(trimmed))
        pairs.append(
            {
                "pair": number // 2 + 1,
                "off_arm": f"run{number if arm1 == 'off' else number + 1}-off",
                "on_arm": f"run{number if arm1 == 'on' else number + 1}-on",
                "retained_mean_ms": statistics.mean(differences),
                "median_of_pairs_ms": statistics.median(differences),
                "trimmed_mean_ms": statistics.mean(trimmed),
                "differences_ms": differences,
            }
        )
    estimators = {}
    for key in ("retained_mean_ms", "median_of_pairs_ms", "trimmed_mean_ms"):
        values = [pair[key] for pair in pairs]
        mean, sem = mean_sem(values)
        estimators[key] = {
            "mean_ms": mean,
            "pair_sem_ms": sem,
            "sign_agreement": sum(value > 0 for value in values),
            "above_2ms_bar": mean >= 2.0,
            "stop_and_reprice_over_0_5ms_sem": sem > 0.5,
        }
    arms = {}
    tail_rows = []
    on_tail = on_total = off_tail = off_total = 0
    for path in sorted(RAW.glob("run*")):
        if not path.is_dir():
            continue
        data = load(path / "phi4-mini-unprofiled.json")
        walls = data["steady"]["walls_ms"]
        median = data["steady"]["median_ms"]
        threshold = median + 20
        count = sum(wall > threshold for wall in walls)
        arm = path.name
        arms[arm] = {
            "n": len(walls),
            "mean_ms": statistics.mean(walls),
            "median_ms": median,
            "min_ms": min(walls),
            "max_ms": max(walls),
            "top3_ms": sorted(walls, reverse=True)[:3],
            "valid": data.get("valid"),
            "complete": data.get("complete"),
            "stream_stable": data.get("stream_stable"),
            "counter_layout_valid": data.get("counter_layout_valid"),
            "repo_head": data.get("repo_head"),
            "wheel_so_md5": data.get("wheel_so_md5"),
        }
        tail_rows.append(
            {
                "arm": arm,
                "n": len(walls),
                "threshold_ms": threshold,
                "tail_count": count,
                "max_wall_ms": max(walls),
            }
        )
        if arm.endswith("-on"):
            on_tail += count
            on_total += len(walls)
        else:
            off_tail += count
            off_total += len(walls)
    skip_rows = []
    pattern = re.compile(
        r"\[identity-skip-summary\].*?skipped=(\d+) executed=(\d+) total=(\d+) realized_fraction=([0-9.]+)"
    )
    for path in sorted(RAW.glob("run*")):
        if not path.is_dir():
            continue
        text = (path / "log").read_text(errors="replace")
        rows = pattern.findall(text)
        if not rows:
            raise RuntimeError(f"no identity skip summary in {path}")
        skipped = sum(int(row[0]) for row in rows)
        executed = sum(int(row[1]) for row in rows)
        total = sum(int(row[2]) for row in rows)
        if total == 0 or skipped + executed != total:
            raise RuntimeError(f"bad skip counts in {path}")
        skip_rows.append(
            {
                "arm": path.name,
                "skipped": skipped,
                "executed": executed,
                "total": total,
                "realized_fraction": skipped / total,
            }
        )
    on_skips = [row for row in skip_rows if row["arm"].endswith("-on")]
    off_skips = [row for row in skip_rows if row["arm"].endswith("-off")]
    on_skipped = sum(row["skipped"] for row in on_skips)
    on_total_chunks = sum(row["total"] for row in on_skips)
    off_skipped = sum(row["skipped"] for row in off_skips)
    off_total_chunks = sum(row["total"] for row in off_skips)
    shipped = load(B / "shipped-control/phi4-mini-unprofiled.json")
    output_failures = []
    for path in sorted(RAW.glob("run*")):
        if not path.is_dir():
            continue
        data = load(path / "phi4-mini-unprofiled.json")
        gate = data.get("output_gate", {})
        if (
            gate.get("logits_sha256") != shipped["output_gate"]["logits_sha256"]
            or gate.get("stream_sha") != shipped["output_gate"]["stream_sha"]
        ):
            output_failures.append(path.name)
    flag_lines = (RAW / "FLAG-TRUTH.txt").read_text().splitlines()
    layout_lines = (RAW / "LAYOUT-CHECK.txt").read_text().splitlines()
    build = {}
    for line in (B / "build-attempt3.env").read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            build[key] = value
    analysis = {
        "source": {"head": EXPECTED_HEAD, "wheel_md5": EXPECTED_WHEEL, "build": build},
        "protocol": {
            "pairs": 12,
            "steady_repetitions_per_arm": 20,
            "retained_mean": "mean of repetition-matched OFF-ON differences",
            "median_of_pairs": "median of repetition-matched OFF-ON differences per pair",
            "trimmed_mean": "mean after removing two lowest and two highest repetition-matched differences per pair",
            "pair_sem": "sample SEM across 12 pair estimates",
            "power_rule": "stop and re-price when observed pair SEM exceeds 0.5 ms at 12 pairs",
        },
        "pairs": pairs,
        "estimators": estimators,
        "ordered_primary_verdict": (
            "PASS"
            if not estimators["median_of_pairs_ms"]["stop_and_reprice_over_0_5ms_sem"]
            and not estimators["trimmed_mean_ms"]["stop_and_reprice_over_0_5ms_sem"]
            and estimators["median_of_pairs_ms"]["above_2ms_bar"]
            and estimators["trimmed_mean_ms"]["above_2ms_bar"]
            else "RE_PRICE_REQUIRED"
        ),
        "retained_mean_note": "Retained-mean SEM exceeds 0.5 ms; it is preserved as context and is not hidden by the ordered primary estimators.",
        "distribution_summary": arms,
        "cost_ratios": {
            "r420_mean_ms": 3.6900006234645844,
            "r420_median_ms": 4.242616007104516,
            "over_r420_mean": {
                key: value["mean_ms"] / 3.6900006234645844
                for key, value in estimators.items()
            },
            "over_r420_median": {
                key: value["mean_ms"] / 4.242616007104516
                for key, value in estimators.items()
            },
            "corrected_opportunity_fraction": 0.820871,
            "realized_fraction_over_corrected_opportunity": (
                on_skipped / on_total_chunks
            )
            / 0.820871,
        },
        "skip_counts": {
            "rows": skip_rows,
            "on": {
                "skipped": on_skipped,
                "total": on_total_chunks,
                "realized_fraction": on_skipped / on_total_chunks,
            },
            "off": {
                "skipped": off_skipped,
                "total": off_total_chunks,
                "realized_fraction": (
                    off_skipped / off_total_chunks if off_total_chunks else 0.0
                ),
            },
        },
        "output_gate": {
            "failures": output_failures,
            "pass": not output_failures,
            "expected_logits_sha256": shipped["output_gate"]["logits_sha256"],
            "expected_stream_sha": shipped["output_gate"]["stream_sha"],
        },
        "flag_truth": flag_lines,
        "layout_check": layout_lines,
        "tail": {
            "rows": tail_rows,
            "on_tail": on_tail,
            "on_total": on_total,
            "off_tail": off_tail,
            "off_total": off_total,
            "fisher_two_sided_p": fisher_two_sided(
                on_tail, on_total - on_tail, off_tail, off_total - off_tail
            ),
        },
        "stamps": (RAW / "STAMPS.txt").read_text().splitlines(),
        "attempts": {
            "attempt1": (B / "attempt1-raw/RESULTS.txt").read_text().splitlines(),
            "attempt2": (B / "attempt2-raw/RESULTS.txt").read_text().splitlines(),
            "attempt3": (RAW / "RESULTS.txt").read_text().splitlines(),
        },
    }
    (B / "ANALYSIS.json").write_text(json.dumps(analysis, indent=2) + "\n")
    (B / "TAIL.json").write_text(json.dumps(analysis["tail"], indent=2) + "\n")
    (B / "TAIL.txt").write_text(
        "\n".join(
            f"{row['arm']} threshold_ms={row['threshold_ms']} tail_count={row['tail_count']} max_wall_ms={row['max_wall_ms']}"
            for row in tail_rows
        )
        + f"\nFISHER_TWO_SIDED_P={analysis['tail']['fisher_two_sided_p']}\n"
    )
    (B / "RESULTS.txt").write_text(
        f"R424_ORDERED_PRIMARY_VERDICT={analysis['ordered_primary_verdict']}\n"
        + "\n".join(
            f"R424_ESTIMATOR {key} mean_ms={value['mean_ms']} pair_sem_ms={value['pair_sem_ms']} sign_agreement={value['sign_agreement']} stop_and_reprice={value['stop_and_reprice_over_0_5ms_sem']}"
            for key, value in estimators.items()
        )
        + f"\nR424_SKIP on_skipped={on_skipped} on_total={on_total_chunks} realized_fraction={on_skipped / on_total_chunks}\n"
        + f"R424_OUTPUT_GATE pass={not output_failures} failures={len(output_failures)}\n"
        + f"R424_TAIL on={on_tail}/{on_total} off={off_tail}/{off_total} fisher_p={analysis['tail']['fisher_two_sided_p']}\n"
    )
    print(
        json.dumps(
            {
                "ordered_primary_verdict": analysis["ordered_primary_verdict"],
                "estimators": estimators,
                "on_realized_fraction": on_skipped / on_total_chunks,
                "output_gate_failures": output_failures,
                "fisher_p": analysis["tail"]["fisher_two_sided_p"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
