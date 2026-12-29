#!/usr/bin/env python3
"""Add Gate 10 paired-ruler fields to one process result."""

import json
import re
import sys
from pathlib import Path

DECIDE = re.compile(
    r"\[gemm-decide\] M=(\d+) N=(\d+) K=(\d+) dt=(\d+) batch=(\d+) path=(\S+) algo=([0-9a-f]+)"
)


def main():
    if len(sys.argv) != 7:
        raise SystemExit(
            "usage: r454_g10_finalize.py RESULT_JSON LOG_FILE SESSION_LOG FACE SAMPLE WINDOW"
        )
    result_path, log_path, session_path = map(Path, sys.argv[1:4])
    face, sample, window = sys.argv[4:]
    payload = json.loads(result_path.read_text())
    text = log_path.read_text() if log_path.exists() else ""
    observations = []
    seen = set()
    for match in DECIDE.finditer(text):
        item = {
            "M": match.group(1),
            "N": match.group(2),
            "K": match.group(3),
            "dt": match.group(4),
            "batch": match.group(5),
            "path": match.group(6),
            "algo": match.group(7),
        }
        key = tuple(item.values())
        if key not in seen:
            seen.add(key)
            observations.append(item)
    steps = int(window) - 1
    stream_matches = []
    for record in payload.get("reps", []):
        graded = record.get("decode_wall_ms")
        fast = record.get("direct_decode_wall_ms")
        prompt = record.get("prefill_wall_ms")
        record["gate10_graded_wall_ms"] = graded
        record["gate10_fast_wall_ms"] = fast
        record["gate10_prompt_wall_ms"] = prompt
        record["gate10_graded_ms_per_token"] = (
            graded / steps if graded is not None else None
        )
        record["gate10_fast_ms_per_token"] = fast / steps if fast is not None else None
        record["gate10_graded_tok_s"] = 1000 * steps / graded if graded else None
        record["gate10_fast_tok_s"] = 1000 * steps / fast if fast else None
        record["gate10_path_cost_ms_per_token"] = (
            record["gate10_graded_ms_per_token"] - record["gate10_fast_ms_per_token"]
            if record["gate10_graded_ms_per_token"] is not None
            and record["gate10_fast_ms_per_token"] is not None
            else None
        )
        record["gate10_path_cost_tok_s"] = (
            record["gate10_fast_tok_s"] - record["gate10_graded_tok_s"]
            if record["gate10_fast_tok_s"] is not None
            and record["gate10_graded_tok_s"] is not None
            else None
        )
        match = bool(
            record.get("generated_token_ids") is not None
            and record.get("direct_generated_token_ids") is not None
            and record["generated_token_ids"] == record["direct_generated_token_ids"]
            and record.get("stream_sha") == record.get("direct_stream_sha")
        )
        record["gate10_stream_match"] = match
        stream_matches.append(match)
    steady = [
        r for r in payload.get("reps", []) if not r.get("cold") and "error" not in r
    ]
    required = ("gate10_graded_wall_ms", "gate10_fast_wall_ms", "gate10_prompt_wall_ms")
    valid = bool(
        payload.get("valid")
        and len(steady) == 1
        and all(steady[0].get(key) is not None for key in required)
        and all(stream_matches)
    )
    payload["gate10_valid"] = valid
    payload["gate10_stream_match"] = all(stream_matches)
    payload["gate10_face"] = face
    payload["gate10_sample"] = int(sample)
    payload["gate10_window"] = int(window)
    payload["gate10_recipe"] = "rocblas_f32_solution_index_0"
    payload["gate10_algorithm_observations"] = observations
    payload["gate10_decode_algorithm_observations"] = sum(
        item.get("M") == "1" for item in observations
    )
    result_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    with session_path.open("a") as handle:
        steady_record = steady[0] if steady else {}
        handle.write(
            "GATE13_FINAL face={} sample={} window={} valid={} stream_match={} graded_tok_s={} fast_tok_s={} path_cost_tok_s={}\n".format(
                face,
                sample,
                window,
                valid,
                payload["gate10_stream_match"],
                steady_record.get("gate10_graded_tok_s"),
                steady_record.get("gate10_fast_tok_s"),
                steady_record.get("gate10_path_cost_tok_s"),
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
