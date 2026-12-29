#!/usr/bin/env python3
"""Add Gate 8 algorithm, recipe, and output-gate records to one result."""

import json
import re
import sys
from pathlib import Path

DECIDE = re.compile(
    r"\[gemm-decide\] M=(\d+) N=(\d+) K=(\d+) dt=(\d+) batch=(\d+) path=(\S+) algo=([0-9a-f]+)"
)


def main():
    if len(sys.argv) != 8:
        raise SystemExit(
            "usage: r454_g8_finalize.py RESULT_JSON LOG_FILE SESSION_LOG FACE WINDOW REP PINS"
        )
    result_path, log_path, session_path = map(Path, sys.argv[1:4])
    face, window, rep, pins_path = sys.argv[4:]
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
    prompt_tokens = str(payload.get("prompt_tokens", ""))
    selected = next(
        (
            item
            for item in observations
            if item["dt"] == "0" and item["N"] == prompt_tokens
        ),
        None,
    )
    if selected is None:
        selected = next((item for item in observations if item["dt"] == "0"), None)
    payload["run_id"] = f"{face}-window{window}-rep{rep}"
    payload["generation_window_tokens"] = int(window)
    payload["process_index"] = int(rep)
    payload["algorithm_observations"] = observations
    payload["algorithm_blob"] = selected["algo"] if selected else None
    payload["selected_algorithm_blob"] = selected["algo"] if selected else None
    payload["selected_algorithm_shape"] = (
        {key: selected[key] for key in ("M", "N", "K", "dt", "batch", "path")}
        if selected
        else None
    )
    payload["algorithm_blob_status"] = "observed" if selected else "not_logged"
    payload["batched_recipe"] = "rocblas_f32_solution_index_0"
    payload["rocblas_f32_solution_index"] = 0
    payload["rocblas_f32_batched_solution_index"] = 0
    payload["recipe_match_key"] = "rocblas_f32_solution_index_0"
    pins = json.loads(Path(pins_path).read_text())[face]["pr"]
    output = payload.get("output_gate", {})
    checks = {
        "stream_match": output.get("stream_sha") == pins["stream_8"],
        "tokens_match": output.get("generated_token_ids") == pins["tokens_8"],
        "logits_match_pin": output.get("logits_sha256") == pins["logits_sha256"],
    }
    payload["gate8_output_checks"] = checks
    payload["gate8_valid"] = (
        bool(payload.get("valid")) and checks["stream_match"] and checks["tokens_match"]
    )
    if not payload["gate8_valid"]:
        payload["valid"] = False
    result_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    with session_path.open("a") as handle:
        handle.write(
            "R454_G8_ALGORITHM run=%s face=%s window=%s rep=%s selected=%s status=%s observations=%d recipe=%s\n"  # noqa: UP031
            % (
                payload["run_id"],
                face,
                window,
                rep,
                selected["algo"] if selected else "NOT_LOGGED",
                payload["algorithm_blob_status"],
                len(observations),
                payload["batched_recipe"],
            )
        )
        handle.write(
            "R454_G8_OUTPUT run={} stream_match={} tokens_match={} logits_match_pin={} gate8_valid={}\n".format(
                payload["run_id"],
                checks["stream_match"],
                checks["tokens_match"],
                checks["logits_match_pin"],
                payload["gate8_valid"],
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
