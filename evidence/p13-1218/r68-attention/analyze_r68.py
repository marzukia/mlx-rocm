#!/usr/bin/env python3
"""Reproduce R68 G0-G2 and the stop-at-G2 disposition."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "attempt1"


def load(name):
    return json.loads((ROOT / name).read_text())


def main():
    route = load("phi4-mini-candidate-process1-raw/phi4-mini-unprofiled.json")
    candidate_output = load(
        "phi4-mini-candidate-output-process1-raw/phi4-mini-unprofiled.json"
    )
    board_output = load("phi4-mini-board-output-process1-raw/phi4-mini-unprofiled.json")
    run_log = (ROOT / "phi4-mini-candidate-process1-run.log").read_text()
    build_log = (ROOT / "candidate-build.log").read_text()
    md5 = (ROOT / "candidate.so.md5").read_text().split()[0]
    reps = route.get("reps", [])
    cold = reps[0] if reps else {}
    steady = reps[1:]
    g0_pass = (
        "R68-BUILD-DONE" in (ROOT / "session.log").read_text()
        and "R68-SMOKE 12" in build_log
        and md5 == "cc416e73da8901f89c5cf23ae3395d8f"
    )
    g1_pass = bool(
        route.get("complete")
        and route.get("valid")
        and cold.get("inserts") == 125
        and steady
        and all(record.get("hits") == 125 for record in steady)
        and all(record.get("cache_peak") == 6272581632 for record in reps)
        and "[wmma-config] block_m=32" in run_log
    )
    candidate_gate = candidate_output.get("output_gate", {})
    board_gate = board_output.get("output_gate", {})
    token_match = candidate_gate.get("generated_token_ids") == board_gate.get(
        "generated_token_ids"
    )
    logits_match = candidate_gate.get("logits_sha256") == board_gate.get(
        "logits_sha256"
    )
    analysis = {
        "verdict": "R68_G2_FAIL_OPERATOR_QUESTION",
        "gates": {
            "G0": {"status": "PASS" if g0_pass else "FAIL", "wheel_so_md5": md5},
            "G1": {
                "status": "PASS" if g1_pass else "FAIL",
                "cold_inserts": cold.get("inserts"),
                "steady_hits": sorted({record.get("hits") for record in steady}),
                "cache_bytes_peak": sorted(
                    {record.get("cache_peak") for record in reps}
                ),
                "wmma_config_printed": "[wmma-config] block_m=32" in run_log,
                "complete": route.get("complete"),
                "valid": route.get("valid"),
            },
            "G2": {
                "status": (
                    "FAIL_OPERATOR_QUESTION"
                    if not (token_match and logits_match)
                    else "PASS"
                ),
                "token_stream_match": token_match,
                "logits_checksum_match": logits_match,
                "candidate": candidate_gate,
                "board": board_gate,
                "banked_phi4_stream": "3cb65cad26f0a517",
                "candidate_per_rep_stream_match": route.get("stream_bank_match"),
            },
            "G3": {"status": "NOT_RUN_AFTER_G2_FAILURE"},
            "G4": {"status": "NOT_RUN_AFTER_G2_FAILURE", "wall_scored": False},
            "G5": {"status": "NOT_RUN_AFTER_G2_FAILURE"},
        },
        "operator_question": {
            "reason": "BM=32 changes the token stream and logits checksum; the run stops before wall scoring.",
            "candidate_generated_token_ids": candidate_gate.get("generated_token_ids"),
            "board_generated_token_ids": board_gate.get("generated_token_ids"),
            "candidate_logits_sha256": candidate_gate.get("logits_sha256"),
            "board_logits_sha256": board_gate.get("logits_sha256"),
        },
        "scope": {
            "config": "MLX_ROCM_WMMA_BLOCK_M=32 for candidate; 64 for board",
            "precision_move": "NONE",
            "dtype_change": "NONE",
            "answer_key_change": "NONE",
            "pr": "NONE",
            "attempt": 1,
            "cap": "4 attempts x 120 s",
        },
    }
    (ROOT.parent / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n")
    print(json.dumps(analysis, indent=2))


if __name__ == "__main__":
    main()
