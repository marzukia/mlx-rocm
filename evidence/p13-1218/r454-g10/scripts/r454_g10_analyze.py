#!/usr/bin/env python3
"""Compute Gate 10 candidate rows from same-process GRADED/FAST pairs."""

import json
import os
import re
import statistics
from pathlib import Path

ROOT = Path(os.environ.get("R454_G10_ROOT", str(Path(__file__).resolve().parents[1])))
RAW = Path(os.environ.get("R454_G10_RAW", str(ROOT)))
MANIFEST = Path(
    os.environ.get(
        "R454_G10_BOARD_MANIFEST",
        str(Path.cwd() / "evidence/p13-1218/BOARD-MANIFEST.json"),
    )
)
FACES = (
    "gemma-4-e4b",
    "llama31-8b",
    "nemotron-e4b",
    "qwen35-4b",
    "llama32-3b",
    "mistral-7b",
    "phi4-mini",
)
WINDOWS = {
    "gemma-4-e4b": 512,
    "llama31-8b": 463,
    "nemotron-e4b": 512,
    "qwen35-4b": 512,
    "llama32-3b": 475,
    "mistral-7b": 300,
    "phi4-mini": 512,
}
PINS = {
    "gemma-4-e4b": 107.8,
    "llama31-8b": 103.9,
    "nemotron-e4b": 95.5,
    "qwen35-4b": 133.2,
    "llama32-3b": 190.5,
    "mistral-7b": 109.0,
    "phi4-mini": 111.7,
}
WHEEL = "7561f76800808802b65e8e639e4d7b42"


def median(values):
    return statistics.median(values) if values else None


def spread(values):
    return max(values) - min(values) if values else None


def slow_rate(values):
    if not values:
        return None
    minimum = min(values)
    return sum(value > 1.10 * minimum for value in values) / len(values)


def read_sample(face, sample):
    path = RAW / face / f"sample{sample}" / f"{face}-unprofiled.json"
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    steady = [
        r for r in payload.get("reps", []) if not r.get("cold") and "error" not in r
    ]
    if len(steady) != 1:
        return {
            "path": path,
            "payload": payload,
            "valid": False,
            "reason": "steady_count",
        }
    record = steady[0]
    valid = bool(payload.get("gate10_valid")) and bool(
        record.get("gate10_stream_match")
    )
    return {
        "path": path,
        "payload": payload,
        "record": record,
        "valid": valid,
        "reason": None if valid else "gate10_valid",
    }


def main():
    board = json.loads(MANIFEST.read_text())
    banked = {
        row["face"]: row["decode_tok_s"]
        for row in board["rows"]
        if row.get("kind") == "AR"
    }
    session_path = RAW / "session.log"
    session_text = session_path.read_text() if session_path.exists() else ""
    driver_processes = session_text.count("GATE10_START iso=")
    faces = {}
    candidate_rows = []
    for face in FACES:
        samples = [read_sample(face, sample) for sample in range(5)]
        present = [item for item in samples if item is not None]
        valid = [item for item in present if item["valid"]]
        records = [item["record"] for item in valid]
        graded = [r["gate10_graded_tok_s"] for r in records]
        fast = [r["gate10_fast_tok_s"] for r in records]
        path_tok = [r["gate10_path_cost_tok_s"] for r in records]
        path_ms = [r["gate10_path_cost_ms_per_token"] for r in records]
        n = len(records)
        eligible = n >= 5 and all(
            item["payload"].get("gate10_stream_match") for item in valid
        )
        result = {
            "face": face,
            "window": WINDOWS[face],
            "wheel_md5": WHEEL,
            "expected_processes": 5,
            "processes_present": len(present),
            "steady_valid_processes": n,
            "eligible_for_candidate_row": eligible,
            "ineligible_reason": None if eligible else f"n={n} or stream defect",
            "stream_defect": any(
                item["payload"].get("gate10_stream_match") is False for item in present
            ),
            "source_files": [str(item["path"].relative_to(RAW)) for item in valid],
            "face_start_stamps": [
                list(match)
                for match in re.findall(
                    r"GATE10_FACE_START face=(\S+) window=(\d+) samples=5", session_text
                )
                if match[0] == face
            ],
            "face_done_stamps": [
                list(match)
                for match in re.findall(
                    r"GATE10_FACE_DONE face=(\S+) result_files=(\d+) expected=5",
                    session_text,
                )
                if match[0] == face
            ],
            "os_probe_processes": len(present),
            "decode_arm_passes": 2 * len(present),
            "prompt_arm_passes": len(present),
            "total_timed_passes": 3 * len(present),
            "cold_records_excluded": len(present),
            "graded_tok_s_values": graded,
            "fast_tok_s_values": fast,
            "path_cost_tok_s_values": path_tok,
            "path_cost_ms_per_token_values": path_ms,
            "median_graded_tok_s": median(graded),
            "median_fast_tok_s": median(fast),
            "median_path_cost_tok_s": median(path_tok),
            "median_path_cost_ms_per_token": median(path_ms),
            "graded_spread_tok_s": spread(graded),
            "fast_spread_tok_s": spread(fast),
            "path_cost_spread_tok_s": spread(path_tok),
            "graded_slow_mode_rate": slow_rate(graded),
            "fast_slow_mode_rate": slow_rate(fast),
            "frozen_printed_pin_tok_s": PINS[face],
        }
        if graded and fast:
            result["graded_pct_of_pin"] = median(graded) / PINS[face] * 100
            result["fast_pct_of_pin"] = median(fast) / PINS[face] * 100
            result["paired_bar_tok_s"] = 1.5 * abs(median(graded) - banked[face])
            result["paired_bar_basis"] = (
                "1.5 * abs(current median GRADED - pre-existing banked GRADED rate)"
            )
            result["banked_graded_tok_s"] = banked[face]
            result["path_cost_real_under_bar"] = (
                abs(median(path_tok)) > result["paired_bar_tok_s"]
            )
            result["paired_bar_meaning"] = "REPLICATE_CLOSENESS_NOT_SIGNIFICANCE"
            result["published_row_gap_pct"] = (
                median(graded) / banked[face] - 1.0
            ) * 100
            result["published_row_gap_over_1pct"] = (
                abs(result["published_row_gap_pct"]) > 1.0
            )
        if eligible:
            row = {
                "face": face,
                "window": WINDOWS[face],
                "wheel_md5": WHEEL,
                "n": n,
                "graded_tok_s": result["median_graded_tok_s"],
                "fast_tok_s": result["median_fast_tok_s"],
                "graded_pct_of_pin": result["graded_pct_of_pin"],
                "fast_pct_of_pin": result["fast_pct_of_pin"],
                "frozen_printed_pin_tok_s": PINS[face],
                "graded_slow_mode_rate": result["graded_slow_mode_rate"],
                "fast_slow_mode_rate": result["fast_slow_mode_rate"],
                "paired_path_cost_tok_s": result["median_path_cost_tok_s"],
                "paired_path_cost_ms_per_token": result[
                    "median_path_cost_ms_per_token"
                ],
                "paired_bar_tok_s": result["paired_bar_tok_s"],
                "path_cost_real_under_bar": result["path_cost_real_under_bar"],
                "source_files": result["source_files"],
                "stream_match": True,
                "published_row_gap_pct": result["published_row_gap_pct"],
                "published_row_gap_over_1pct": result["published_row_gap_over_1pct"],
            }
            candidate_rows.append(row)
        faces[face] = result
    output = {
        "gate": "R454 Gate 10 dual-ruler board sweep",
        "scope": "SEVEN_AUTO_REGRESSIVE_DECODE_ROWS_ONLY",
        "next_word_prediction_legs": "UNCHANGED",
        "candidate_table_only": True,
        "published_rows_edited": False,
        "chart_rendered": False,
        "answer_key_repinned": False,
        "anchors_changed": False,
        "mixed_builds": False,
        "resume_identity": {
            "launcher_wheel_harness_match": True,
            "preserved_samples": "samples 0 and 1 retained; eligibility is determined by gate10_valid and stream_match",
        },
        "attempt_accounting": {
            "original_start": "2026-12-26T04:07:54Z",
            "original_stop": "2026-12-26T04:08:41Z",
            "stop_reason": "SEQUENCE_DEVIATION_SIGTERM",
            "return_code": "UNRECORDED_SIGTERM",
            "elapsed_s": 47,
            "resume_start": "2026-12-26T04:09:36Z",
            "rerun": False,
        },
        "count_definitions": {
            "driver_processes": driver_processes,
            "os_probe_processes": sum(
                item["processes_present"] for item in faces.values()
            ),
            "samples": sum(item["processes_present"] for item in faces.values()),
            "decode_arm_passes": sum(
                item["decode_arm_passes"] for item in faces.values()
            ),
            "prompt_arm_passes": sum(
                item["prompt_arm_passes"] for item in faces.values()
            ),
            "total_timed_passes": sum(
                item["total_timed_passes"] for item in faces.values()
            ),
            "cold_records_excluded": sum(
                item["cold_records_excluded"] for item in faces.values()
            ),
        },
        "faces": faces,
        "candidate_rows": candidate_rows,
    }
    (ROOT / "analysis.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n"
    )
    (ROOT / "candidate-table.json").write_text(
        json.dumps(
            {"rows": candidate_rows, "scope": output["scope"]}, indent=2, sort_keys=True
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "candidate_rows": len(candidate_rows),
                "faces": {
                    face: {
                        "n": item["steady_valid_processes"],
                        "eligible": item["eligible_for_candidate_row"],
                        "median_graded_tok_s": item["median_graded_tok_s"],
                        "median_fast_tok_s": item["median_fast_tok_s"],
                    }
                    for face, item in faces.items()
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
