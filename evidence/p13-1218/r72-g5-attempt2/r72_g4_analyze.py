#!/usr/bin/env python3
"""R72 G4 matched-position wall and death-rate analyzer."""

import json
import statistics
import sys
from pathlib import Path

from r72_g3_analyze import (
    ARMS,
    FACES,
    IDENTITY_FIELDS,
    allocation_error,
    identity_dead,
    load_process,
    output_summary,
)

PROCESSES = range(1, 3)
PHI4_BAND_MS = 5.45
REFERENCE_TOK_S = {
    "mistral-7b": 4197.9,
    "llama31-8b": 2879.7,
    "phi4-mini": 9609.1,
}


def read_arm(root, face, arm, process):
    payload, log, rc = load_process(root, face, arm, process)
    binary_source = str(payload.get("binary_source") or "")
    if binary_source and f"_{arm}_" not in binary_source:
        raise RuntimeError(
            f"arm stamp mismatch for {face} {arm} process {process}: {binary_source}"
        )
    reps = payload.get("reps", []) or []
    allocation_reps = [rep for rep in reps if allocation_error(rep.get("error"))]
    top_error = payload.get("error") or payload.get("identity_error")
    process_allocation = bool(allocation_reps) or allocation_error(top_error)
    if rc not in (0, None) and not reps and allocation_error(log):
        process_allocation = True
    walls = [
        (rep.get("rep"), rep.get("wall_ms"))
        for rep in reps
        if not rep.get("cold") and isinstance(rep.get("wall_ms"), (int, float))
    ]
    surviving_walls = [
        (rep.get("rep"), rep.get("wall_ms"))
        for rep in reps
        if not rep.get("cold")
        and not rep.get("error")
        and isinstance(rep.get("wall_ms"), (int, float))
    ]
    summary = output_summary(payload, rc)
    summary.update(
        {
            "process": process,
            "allocation_failure": process_allocation,
            "attempted_reps": len(reps),
            "failed_reps": len(allocation_reps),
            "errors": [rep.get("error") for rep in reps if rep.get("error")],
        }
    )
    return {
        "payload": payload,
        "log": log,
        "rc": rc,
        "summary": summary,
        "walls": walls,
        "surviving_walls": surviving_walls,
        "allocation_failure": process_allocation,
        "attempted_reps": len(reps),
        "failed_reps": len(allocation_reps),
    }


def matched_wall_stats(records):
    by_process = {}
    for record in records:
        by_process[record["summary"]["process"]] = dict(record["surviving_walls"])
    positions = sorted({rep for walls in by_process.values() for rep in walls})
    position_means = []
    matched_positions = []
    for rep in positions:
        values = [walls[rep] for walls in by_process.values() if rep in walls]
        if len(values) >= 2:
            matched_positions.append(rep)
            position_means.append(statistics.mean(values))
    pooled = [wall for record in records for _, wall in record["walls"]]
    surviving_pooled = [
        wall for record in records for _, wall in record["surviving_walls"]
    ]
    return {
        "matched_positions": matched_positions,
        "position_means_ms": position_means,
        "position_median_ms": (
            statistics.median(position_means) if position_means else None
        ),
        "position_spread_ms": (
            (max(position_means) - min(position_means)) if position_means else None
        ),
        "median_ms": statistics.median(pooled) if pooled else None,
        "spread_ms": (max(pooled) - min(pooled)) if pooled else None,
        "pooled_median_ms": statistics.median(pooled) if pooled else None,
        "pooled_spread_ms": (max(pooled) - min(pooled)) if pooled else None,
        "surviving_reps": len(surviving_pooled),
        "wall_reps": len(pooled),
        "walls_ms": pooled,
        "surviving_walls_ms": surviving_pooled,
    }


def bars_for(arm, face):
    wall = arm["wall"]
    median = wall["median_ms"]
    prompt_tokens = arm.get("prompt_tokens")
    reference = REFERENCE_TOK_S[face]
    if median is None or not isinstance(prompt_tokens, int):
        return {"status": "WALL_ABSENT"}
    parity_ms = prompt_tokens / reference * 1000
    minimum_ms = parity_ms / 0.8
    return {
        "status": "WALL_PRESENT",
        "prompt_tokens": prompt_tokens,
        "reference_pin_tok_s": reference,
        "minimum_80_percent_ms": minimum_ms,
        "parity_100_percent_ms": parity_ms,
        "gap_to_minimum_ms": median - minimum_ms,
        "gap_to_reference_ms": median - parity_ms,
        "minimum_verdict": (
            "MEETS_MINIMUM" if median <= minimum_ms else "DOES-NOT-MEET_MINIMUM"
        ),
        "reference_verdict": "BEATS" if median < parity_ms else "DOES-NOT-BEAT",
    }


def analyze_arm(root, face, arm):
    records = []
    errors = []
    for process in PROCESSES:
        try:
            records.append(read_arm(root, face, arm, process))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"process{process}: {type(exc).__name__}: {exc}")
    total_reps = sum(record["attempted_reps"] for record in records)
    failed_reps = sum(record["failed_reps"] for record in records)
    allocation_processes = sum(int(record["allocation_failure"]) for record in records)
    first_payload = records[0]["payload"] if records else {}
    result = {
        "processes": [record["summary"] for record in records],
        "process_count": len(records),
        "planned_processes": 2,
        "failed_processes": allocation_processes,
        "failed_processes_over_processes": f"{allocation_processes}/{len(records)}",
        "nonzero_rc_processes": sum(
            record["rc"] not in (0, None) for record in records
        ),
        "failed_reps": failed_reps,
        "total_reps": total_reps,
        "failed_reps_over_total_reps": f"{failed_reps}/{total_reps}",
        "planned_reps": len(records) * 10,
        "prompt_tokens": first_payload.get("prompt_tokens"),
        "source_arm": arm,
        "arm_stamp": first_payload.get("binary_source"),
        "wheel_md5": first_payload.get("wheel_so_md5"),
        "repo_head": first_payload.get("repo_head"),
        "output_digests": [
            {
                key: record["summary"].get(key)
                for key in ("process", "rc", "one_stream", "stream", "logits")
            }
            for record in records
        ],
        "errors": errors,
        "wall": matched_wall_stats(records),
    }
    result["bars"] = bars_for(result, face)
    return result


def full_analysis(root):
    result = {
        "battery": "R72_G4",
        "wall_scored": False,
        "speed_sentence": "NONE",
        "processes_per_arm": 2,
        "reps_per_process": 10,
        "phi4_neutral_band_ms": PHI4_BAND_MS,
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
    elif not phi4_band_pass:
        status = "FAIL_PHI4_WALL_BAND"
    elif not overcap_walls_present:
        status = "FAIL_WALL_ABSENT"
    else:
        status = "G4_WALL_GATE_PASS"
    result["status"] = status
    result["wall_scored"] = status == "G4_WALL_GATE_PASS"
    result["candidate_allocation_failures"] = candidate_allocation_failures
    result["phi4_gate"] = {
        "band_ms": PHI4_BAND_MS,
        "delta_ms": phi4["phi4_paired_delta_ms"],
        "abs_delta_ms": phi4["phi4_abs_delta_ms"],
        "pass": phi4_band_pass,
    }
    result["overcap_walls_present"] = overcap_walls_present
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if status == "G4_WALL_GATE_PASS" else 1


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: r72_g4_analyze.py ROOT")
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
