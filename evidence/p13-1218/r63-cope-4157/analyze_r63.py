#!/usr/bin/env python3
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(os.environ.get("R63_ROOT", "<JIMMY_HOME>/work/r63-staging"))
SPECS = []
for binary in ("board", "rollback"):
    for process in (1, 2):
        SPECS.append(
            (
                "phi4-mini",
                binary,
                process,
                "attempt1",
                ROOT
                / f"attempt1/phi4-mini-{binary}-process{process}-raw/phi4-mini-unprofiled.json",
                ROOT / f"attempt1/phi4-mini-{binary}-process{process}-run.log",
            )
        )
for attempt in ("attempt2", "attempt4"):
    for binary in ("board", "rollback"):
        for process in (1, 2):
            SPECS.append(
                (
                    "mistral-7b",
                    binary,
                    process,
                    attempt,
                    ROOT
                    / f"{attempt}/mistral-7b-{binary}-process{process}-raw/mistral-7b-unprofiled.json",
                    ROOT / f"{attempt}/mistral-7b-{binary}-process{process}-run.log",
                )
            )
for process in (1, 2):
    SPECS.append(
        (
            "mistral-7b",
            "rollback",
            process,
            "attempt3",
            ROOT
            / f"attempt3/mistral-7b-rollback-process{process}-raw/mistral-7b-unprofiled.json",
            ROOT / f"attempt3/mistral-7b-rollback-process{process}-run.log",
        )
    )

FROZEN = {
    "phi4-mini": {
        "accepted_ms": 155.2205,
        "band_ms": 5.45,
        "prompt_tokens": 978,
        "anchor_tok_s": 9609.1,
    },
    "mistral-7b": {"line_ms": 321.2916, "prompt_tokens": 1079, "pin_tok_s": 4197.9},
}


def sem(values):
    return statistics.stdev(values) / (len(values) ** 0.5) if len(values) > 1 else None


def summarize_run(face, binary, process, attempt, json_path, log_path):
    payload = json.loads(json_path.read_text())
    reps = payload["reps"]
    steady = payload["steady"]
    walls = steady["walls_ms"]
    errors = [rep.get("error") for rep in reps if rep.get("error")]
    return {
        "face": face,
        "binary": binary,
        "process": process,
        "attempt": attempt,
        "complete": payload["complete"],
        "valid": payload["valid"],
        "steady_n": steady["n"],
        "median_ms": steady["median_ms"],
        "spread_ms": steady["spread_ms"],
        "sem_within_process_ms": sem(walls),
        "walls_ms": walls,
        "hits": [rep.get("hits") for rep in reps],
        "inserts": [rep.get("inserts") for rep in reps],
        "evictions": [rep.get("evictions") for rep in reps],
        "cache_peak_cold": reps[0].get("cache_peak"),
        "stream_sha": reps[0].get("stream_sha"),
        "dcache_stats_present": "[qmm-dcache-stats]" in log_path.read_text(),
        "errors": errors,
        "scope": payload["scope"],
    }


def main():
    runs = [summarize_run(*spec) for spec in SPECS]
    grouped = defaultdict(list)
    for run in runs:
        grouped[(run["face"], run["binary"])].append(run)
    result = {
        "protocol": "10 reps per process; steady n=9; per-position means across valid processes; frozen denominators only",
        "frozen": FROZEN,
        "attempt_windows": {
            "attempt1": "2026-12-20T03:01:46Z/2026-12-20T03:02:11Z (aborted on mistral HBM failure)",
            "attempt2": "2026-12-20T03:02:42Z/2026-12-20T03:03:05Z",
            "attempt3": "2026-12-20T03:03:39Z/2026-12-20T03:03:51Z (copied session label says attempt 2; directory and timestamps identify attempt 3)",
            "attempt4": "2026-12-20T03:04:21Z/2026-12-20T03:04:43Z",
        },
        "runs": runs,
        "groups": {},
    }
    for (face, binary), group_runs in sorted(grouped.items()):
        valid = [
            run
            for run in group_runs
            if run["complete"] and run["steady_n"] == 9 and not run["errors"]
        ]
        invalid = [run for run in group_runs if run not in valid]
        entry = {
            "processes": group_runs,
            "valid_process_count": len(valid),
            "invalid_processes_named": [
                f"{run['attempt']} {run['binary']} process {run['process']}"
                for run in invalid
            ],
        }
        if valid:
            # Re-read raw reps for position means; run summaries intentionally keep walls only.
            raw_runs = []
            for run in valid:
                attempt = run["attempt"]
                process = run["process"]
                if face == "phi4-mini":
                    path = (
                        ROOT
                        / f"{attempt}/phi4-mini-{binary}-process{process}-raw/phi4-mini-unprofiled.json"
                    )
                else:
                    path = (
                        ROOT
                        / f"{attempt}/mistral-7b-{binary}-process{process}-raw/mistral-7b-unprofiled.json"
                    )
                raw_runs.append(json.loads(path.read_text())["reps"])
            position_means = [
                statistics.mean(reps[rep_index]["wall_ms"] for reps in raw_runs)
                for rep_index in range(10)
            ]
            steady_position_means = position_means[1:]
            group_median = statistics.median(steady_position_means)
            process_medians = [run["median_ms"] for run in valid]
            median_of_process_medians = statistics.median(process_medians)
            entry.update(
                {
                    "per_position_means_ms": position_means,
                    "steady_position_means_ms": steady_position_means,
                    "group_median_ms": group_median,
                    "median_of_process_medians_ms": median_of_process_medians,
                    "process_medians_ms": process_medians,
                    "sem_between_process_medians_ms": sem(process_medians),
                    "valid_process_labels": [
                        f"{run['attempt']} {run['binary']} process {run['process']}"
                        for run in valid
                    ],
                }
            )
            config = FROZEN[face]
            if face == "phi4-mini":
                tok_s = config["prompt_tokens"] / (median_of_process_medians / 1000)
                entry["speed"] = {
                    "tok_s": tok_s,
                    "pct_anchor": tok_s / config["anchor_tok_s"] * 100,
                }
                entry["frozen_band_pass"] = (
                    abs(median_of_process_medians - config["accepted_ms"])
                    <= config["band_ms"]
                )
                entry["route_gate_pass"] = all(
                    run["hits"] == [0, 125, 125, 125, 125, 125, 125, 125, 125, 125]
                    and run["inserts"] == [125, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                    and run["cache_peak_cold"] == 6272581632
                    and run["stream_sha"] == "3cb65cad26f0a517"
                    and run["dcache_stats_present"]
                    for run in valid
                ) and len(valid) == len(group_runs)
            else:
                tok_s = config["prompt_tokens"] / (median_of_process_medians / 1000)
                entry["speed"] = {
                    "tok_s": tok_s,
                    "pct_pin": tok_s / config["pin_tok_s"] * 100,
                }
                delta = median_of_process_medians - config["line_ms"]
                entry["delta_from_frozen_line_ms"] = delta
                if len(valid) < 2:
                    entry["floor_verdict"] = "PENDING_MORE_PROCESSES_REQUIRED"
                else:
                    sem_between = entry["sem_between_process_medians_ms"]
                    if delta < -3 * sem_between:
                        entry["floor_verdict"] = "MET"
                    elif delta > 3 * sem_between:
                        entry["floor_verdict"] = "NOT_MET"
                    else:
                        entry["floor_verdict"] = "PENDING_MORE_PROCESSES_NAMED"
                entry["churn_state_label"] = True
                entry["route_counters_printed"] = all(
                    run["dcache_stats_present"] for run in valid
                )
        result["groups"][f"{face}/{binary}"] = entry
    result["scope"] = {
        "pr": "NONE",
        "answer_key_change": "NONE",
        "candidate_work_after_figures": "RECORD_ONLY",
    }
    output = ROOT / "r63-analysis.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(output)
    for key, entry in result["groups"].items():
        print(
            key,
            "valid",
            entry["valid_process_count"],
            "median",
            entry.get("group_median_ms"),
            "verdict",
            entry.get("floor_verdict", entry.get("frozen_band_pass")),
        )


if __name__ == "__main__":
    main()
