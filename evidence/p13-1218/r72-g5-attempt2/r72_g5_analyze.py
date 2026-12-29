#!/usr/bin/env python3
"""R72 G5 graded-shape wall, identity, death-rate, and bar analyzer."""

import json
import statistics
import sys
from pathlib import Path

from r72_g4_analyze import analyze_arm, read_arm
from r72_g5_pair_analyze import (
    ARMS,
    FACES,
    IDENTITY_FIELDS,
    identity_dead,
    load_process,
    output_summary,
)

PROCESSES = range(1, 3)
PHI4_BAND_MS = 5.45
SHAPE_MIN_MS = 152.4
SHAPE_MAX_MS = 157.8
SHAPE_SCATTER_MAX_MS = 5.5


def process_wall_medians(root, face, arm):
    values = []
    errors = []
    for process in PROCESSES:
        try:
            record = read_arm(root, face, arm, process)
            walls = [
                wall
                for _, wall in record.get("surviving_walls", [])
                if isinstance(wall, (int, float))
            ]
            values.append(statistics.median(walls) if walls else None)
        except Exception as exc:  # noqa: BLE001
            values.append(None)
            errors.append(f"process{process}: {type(exc).__name__}: {exc}")
    return values, errors


def full_analysis(root):
    result = {
        "battery": "R72_G5",
        "wall_scored": False,
        "speed_sentence": "NONE",
        "processes_per_arm": 2,
        "reps_per_process": 10,
        "phi4_neutral_band_ms": PHI4_BAND_MS,
        "shape_gate": {
            "status": "NOT_EVALUATED",
            "median_min_ms": SHAPE_MIN_MS,
            "median_max_ms": SHAPE_MAX_MS,
            "cross_process_scatter_max_ms": SHAPE_SCATTER_MAX_MS,
        },
        "faces": {},
        "errors": [],
    }
    candidate_allocation_failures = 0
    for face in FACES:
        face_result = {
            "arms": {},
            "identity_mismatches": [],
            "identity_load_errors": [],
            "no_board_baseline": [],
            "no_candidate_baseline": [],
            "complete_identity_pairs": 0,
        }
        for arm in ARMS:
            arm_result = analyze_arm(root, face, arm)
            face_result["arms"][arm] = arm_result
            result["errors"].extend(
                f"{face}_{arm}_{error}" for error in arm_result["errors"]
            )
            if arm == "candidate":
                candidate_allocation_failures += (
                    arm_result["failed_reps"] + arm_result["failed_processes"]
                )
        for process in PROCESSES:
            try:
                board, _, board_rc = load_process(root, face, "board", process)
                candidate, _, candidate_rc = load_process(
                    root, face, "candidate", process
                )
            except Exception as exc:  # noqa: BLE001
                face_result["identity_load_errors"].append(f"process{process}: {exc}")
                continue
            bo = output_summary(board, board_rc)
            co = output_summary(candidate, candidate_rc)
            if identity_dead(bo):
                face_result["no_board_baseline"].append(process)
                continue
            if identity_dead(co):
                face_result["no_candidate_baseline"].append(process)
                continue
            face_result["complete_identity_pairs"] += 1
            for field in IDENTITY_FIELDS:
                if bo[field] != co[field]:
                    face_result["identity_mismatches"].append(
                        f"process{process}: {field}"
                    )
        if face_result["complete_identity_pairs"] == 0:
            result["errors"].append(f"{face}: no complete identity pair")
        board_wall = face_result["arms"]["board"]["wall"]
        candidate_wall = face_result["arms"]["candidate"]["wall"]
        if (
            board_wall["median_ms"] is not None
            and candidate_wall["median_ms"] is not None
        ):
            delta = candidate_wall["median_ms"] - board_wall["median_ms"]
            face_result["phi4_paired_delta_ms"] = delta if face == "phi4-mini" else None
            face_result["phi4_abs_delta_ms"] = (
                abs(delta) if face == "phi4-mini" else None
            )
            face_result["phi4_band_pass"] = (
                abs(delta) <= PHI4_BAND_MS if face == "phi4-mini" else None
            )
        else:
            face_result["phi4_paired_delta_ms"] = None
            face_result["phi4_abs_delta_ms"] = None
            face_result["phi4_band_pass"] = None
        face_result["candidate_wall_present"] = candidate_wall[
            "median_ms"
        ] is not None and bool(candidate_wall["matched_positions"])
        if face == "phi4-mini":
            process_medians, shape_errors = process_wall_medians(root, face, "board")
            median = board_wall["median_ms"]
            scatter = (
                max(process_medians) - min(process_medians)
                if all(value is not None for value in process_medians)
                else None
            )
            shape_pass = bool(
                median is not None
                and scatter is not None
                and SHAPE_MIN_MS <= median <= SHAPE_MAX_MS
                and scatter <= SHAPE_SCATTER_MAX_MS
            )
            face_result["shape_gate"] = {
                "status": "PASS" if shape_pass else "FAIL",
                "median_ms": median,
                "process_medians_ms": process_medians,
                "cross_process_scatter_ms": scatter,
                "median_min_ms": SHAPE_MIN_MS,
                "median_max_ms": SHAPE_MAX_MS,
                "cross_process_scatter_max_ms": SHAPE_SCATTER_MAX_MS,
                "errors": shape_errors,
            }
            result["shape_gate"] = face_result["shape_gate"]
        result["faces"][face] = face_result
    incomplete = bool(result["errors"]) or any(
        face["identity_load_errors"]
        or face["complete_identity_pairs"] == 0
        or any(arm["process_count"] != 2 for arm in face["arms"].values())
        for face in result["faces"].values()
    )
    mismatched = any(face["identity_mismatches"] for face in result["faces"].values())
    phi4 = result["faces"]["phi4-mini"]
    phi4_band_pass = phi4["phi4_band_pass"] is True
    shape_pass = result["shape_gate"].get("status") == "PASS"
    overcap_walls_present = all(
        result["faces"][face]["candidate_wall_present"]
        for face in ("mistral-7b", "llama31-8b")
    )
    if mismatched:
        status = "FAIL_G1_EXTENDED"
    elif candidate_allocation_failures:
        status = "FAIL_DEATH_RATE_GATE"
    elif incomplete:
        status = "INCOMPLETE_OR_G1_EXTENDED_FAIL"
    elif not shape_pass:
        status = "SHAPE_NON_GRADED"
    elif not phi4_band_pass:
        status = "FAIL_PHI4_WALL_BAND"
    elif not overcap_walls_present:
        status = "FAIL_WALL_ABSENT"
    else:
        status = "G5_GRADED_SHAPE_PASS"
    result["status"] = status
    result["wall_scored"] = status == "G5_GRADED_SHAPE_PASS"
    result["shape_non_graded"] = status == "SHAPE_NON_GRADED"
    result["no_board_rows"] = status == "SHAPE_NON_GRADED"
    result["candidate_allocation_failures"] = candidate_allocation_failures
    result["phi4_gate"] = {
        "band_ms": PHI4_BAND_MS,
        "delta_ms": phi4["phi4_paired_delta_ms"],
        "abs_delta_ms": phi4["phi4_abs_delta_ms"],
        "pass": phi4_band_pass,
    }
    result["overcap_walls_present"] = overcap_walls_present
    result["board_rows"] = (
        {}
        if result["no_board_rows"]
        else {
            face: {arm: face_result["arms"][arm]["bars"] for arm in ARMS}
            for face, face_result in result["faces"].items()
        }
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if status == "G5_GRADED_SHAPE_PASS" else 1


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: r72_g5_analyze.py ROOT")
    try:
        return full_analysis(Path(sys.argv[1]))
    except Exception as exc:  # noqa: BLE001
        print(
            json.dumps(
                {
                    "status": "ANALYZER_ERROR",
                    "errors": [f"{type(exc).__name__}: {exc}"],
                },
                indent=2,
            )
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
