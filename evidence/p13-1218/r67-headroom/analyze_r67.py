#!/usr/bin/env python3
"""Reproduce the corrected R67 gate analysis from raw arm records."""

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "attempt2"
MISTRAL_STREAM = "48af26beb80f0b14"
PHI4_STREAM = "3cb65cad26f0a517"
FROZEN_MISTRAL_MS = 321.2916
PHI4_ACCEPTED_MS = 155.2205
PHI4_BAND_MS = 5.45
PHI4_ANCHOR_TOK_S = 9609.1


def load(face, arm, process):
    path = ROOT / f"{face}-{arm}-process{process}-raw" / f"{face}-unprofiled.json"
    return json.loads(path.read_text())


def errors(payload):
    return [
        {
            "rep": record.get("rep"),
            "error": record.get("error"),
        }
        for record in payload.get("reps", [])
        if record.get("error")
    ]


def stream_match(payload, expected):
    successful = [r for r in payload.get("reps", []) if not r.get("error")]
    return bool(successful) and all(r.get("stream_sha") == expected for r in successful)


def main():
    candidate = [load("mistral-7b", "candidate", n) for n in (1, 2)]
    board = [load("mistral-7b", "board", n) for n in (1, 2)]
    candidate_output = load("mistral-7b", "candidate-output", 1)
    board_output = load("mistral-7b", "board-output", 1)
    phi_candidate = [load("phi4-mini", "candidate", n) for n in (1, 2)]
    phi_board = [load("phi4-mini", "board", n) for n in (1, 2)]
    cold = [p["reps"][0] for p in candidate]
    phi_c_walls = [p["steady"]["walls_ms"] for p in phi_candidate]
    phi_b_walls = [p["steady"]["walls_ms"] for p in phi_board]
    phi_c_means = [statistics.mean(values) for values in zip(*phi_c_walls)]
    phi_b_means = [statistics.mean(values) for values in zip(*phi_b_walls)]
    phi_deltas = [c - b for c, b in zip(phi_c_means, phi_b_means)]
    phi_c_median = statistics.median(phi_c_means)
    phi_b_median = statistics.median(phi_b_means)
    phi_c_tok_s = 978 / (phi_c_median / 1000)
    phi_b_tok_s = 978 / (phi_b_median / 1000)
    phi_max_abs = max(abs(value) for value in phi_deltas)
    phi_complete = all(
        p.get("complete") and p.get("valid") for p in phi_candidate + phi_board
    )
    phi_stream = all(stream_match(p, PHI4_STREAM) for p in phi_candidate + phi_board)
    phi_pass = phi_complete and phi_stream and phi_max_abs <= PHI4_BAND_MS
    allocation_failures = []
    for arm, payloads in (
        ("candidate", candidate),
        ("board", board),
        ("candidate-output", [candidate_output]),
        ("board-output", [board_output]),
    ):
        for process, payload in enumerate(payloads, 1):
            for error in errors(payload):
                allocation_failures.append({"arm": arm, "process": process, **error})
    analysis = {
        "verdict": "R67_G4_FAIL_PACKED_READ_MANDATORY",
        "r65_g1_disposition": "VOID_SUPERSEDED_BY_CLOUDY_CORRECTION",
        "gates": {
            "G1": {
                "status": "NOT_GRADED_INCOMPLETE",
                "amended_rule": "steady hits within 5 of 167; inserts and evictions within 5 of 52; resident_bytes <= 7516192768; target 1073741824",
                "cold_route": cold,
                "cold_route_prediction_match": all(
                    record.get("inserts") == 219
                    and record.get("evictions") == 52
                    and record.get("resident_entries") == 167
                    and record.get("resident_bytes") == 7432306688
                    and record.get("residency_headroom_target") == 1073741824
                    for record in cold
                ),
                "predicted_steady": {
                    "hits": 167,
                    "inserts": 52,
                    "evictions": 52,
                },
                "flag_absent": False,
                "whole_set_drain": None,
                "reason": "Both candidate processes died before a steady rep; no sub-200 R65 gate is filed.",
            },
            "G2": {
                "status": "NOT_GRADED_ALLOCATION_FAILURE",
                "stream_digest_match": all(
                    stream_match(p, MISTRAL_STREAM)
                    for p in candidate + board + [candidate_output, board_output]
                ),
                "logits_checksum_match": None,
                "candidate_output_gate": candidate_output.get("output_gate"),
                "board_output_gate": board_output.get("output_gate"),
            },
            "G3": {
                "status": "NOT_GRADED_INCOMPLETE",
                "frozen_line_ms": FROZEN_MISTRAL_MS,
                "candidate_steady_n": [p["steady"]["n"] for p in candidate],
                "board_steady_n": [p["steady"]["n"] for p in board],
                "median_ms": None,
                "sem_ms": None,
                "percentage": None,
                "reason": "A full 9-rep steady median from two fresh processes is unavailable.",
            },
            "G4": {
                "status": "FAIL",
                "zero_allocation_failures": False,
                "allocation_failures": allocation_failures,
            },
            "G5": {
                "status": "PASS" if phi_pass else "FAIL",
                "complete_and_valid": phi_complete,
                "stream_digest_match": phi_stream,
                "candidate_position_means_ms": phi_c_means,
                "board_position_means_ms": phi_b_means,
                "paired_deltas_ms": phi_deltas,
                "candidate_median_position_mean_ms": phi_c_median,
                "board_median_position_mean_ms": phi_b_median,
                "paired_median_delta_ms": statistics.median(phi_deltas),
                "paired_mean_delta_ms": statistics.mean(phi_deltas),
                "paired_sem_ms": statistics.stdev(phi_deltas)
                / math.sqrt(len(phi_deltas)),
                "max_abs_paired_delta_ms": phi_max_abs,
                "band_ms": PHI4_BAND_MS,
                "frozen_accepted_ms": PHI4_ACCEPTED_MS,
                "candidate_within_frozen_band": abs(phi_c_median - PHI4_ACCEPTED_MS)
                <= PHI4_BAND_MS,
                "board_within_frozen_band": abs(phi_b_median - PHI4_ACCEPTED_MS)
                <= PHI4_BAND_MS,
                "speed": {
                    "post_tok_s": phi_c_tok_s,
                    "post_percent_of_anchor": phi_c_tok_s / PHI4_ANCHOR_TOK_S * 100,
                    "pre_control_tok_s": phi_b_tok_s,
                    "pre_control_percent_of_anchor": phi_b_tok_s
                    / PHI4_ANCHOR_TOK_S
                    * 100,
                    "anchor_tok_s": PHI4_ANCHOR_TOK_S,
                },
            },
        },
        "packed_model_bytes": {
            "mistral_tensor_data_bytes": candidate[0].get("packed_model_file_bytes"),
            "mistral_container_file_bytes": candidate[0].get(
                "packed_container_file_bytes"
            ),
            "phi4_tensor_data_bytes": phi_candidate[0].get("packed_model_file_bytes"),
            "phi4_container_file_bytes": phi_candidate[0].get(
                "packed_container_file_bytes"
            ),
        },
        "scope": {
            "pr": "NONE",
            "answer_key_change": "NONE",
            "precision_move": "NONE",
            "candidate_merged": "NONE",
            "attempt": 2,
            "cap": "4 attempts x 120 s",
        },
    }
    (ROOT.parent / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n")
    print(
        json.dumps(
            {
                "verdict": analysis["verdict"],
                "G4": analysis["gates"]["G4"],
                "G5": analysis["gates"]["G5"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
