#!/usr/bin/env python3
"""Write the three same-process Gate 8B arm records from one probe result."""

import copy
import json
import re
import shutil
import sys
from pathlib import Path

DECIDE = re.compile(
    r"\[gemm-decide\] M=(\d+) N=(\d+) K=(\d+) dt=(\d+) batch=(\d+) path=(\S+) algo=([0-9a-f]+)"
)
ARMS = ("SUB", "DB", "M1")


def main():
    if len(sys.argv) != 9:
        raise SystemExit(
            "usage: r454_g8b_finalize.py RESULT_JSON LOG_FILE SESSION_LOG ROOT FACE WINDOW REP PINS"
        )
    result_path, log_path, session_path, root = map(Path, sys.argv[1:5])
    face, window, rep, pins_path = sys.argv[5:]
    base = json.loads(result_path.read_text())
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
    prompt_tokens = str(base.get("prompt_tokens", ""))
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
    pins = json.loads(Path(pins_path).read_text())[face]["pr"]
    output = base.get("output_gate", {})
    checks = {
        "stream_match": output.get("stream_sha") == pins["stream_8"],
        "tokens_match": output.get("generated_token_ids") == pins["tokens_8"],
        "logits_match_pin": output.get("logits_sha256") == pins["logits_sha256"],
    }
    all_valid = True
    for arm in ARMS:
        payload = copy.deepcopy(base)
        payload["arm"] = arm
        payload["gate8b_arm"] = arm
        payload["run_id"] = f"{face}-window{window}-{arm}-rep{rep}"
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
        payload["gate8b_output_checks"] = checks
        wall_key = {
            "SUB": "decode_wall_ms",
            "DB": "board_direct_decode_wall_ms",
            "M1": "direct_decode_wall_ms",
        }[arm]
        for record in payload.get("reps", []):
            record["gate8b_wall_ms"] = record.get(wall_key)
        steady = [
            r for r in payload.get("reps", []) if not r.get("cold") and "error" not in r
        ]
        arm_valid = bool(
            base.get("valid")
            and checks["stream_match"]
            and checks["tokens_match"]
            and len(steady) == 1
            and steady[0].get("gate8b_wall_ms") is not None
        )
        payload["gate8b_valid"] = arm_valid
        if not arm_valid:
            payload["valid"] = False
        all_valid = all_valid and arm_valid
        directory = root / face / f"window{window}" / arm / f"rep{rep}"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{face}-unprofiled.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n"
        )
        shutil.copyfile(log_path, directory / "log")
        with session_path.open("a") as handle:
            handle.write(
                "R454_G8B_ARM run={} face={} window={} arm={} rep={} valid={} wall_key={}\n".format(
                    payload["run_id"], face, window, arm, rep, arm_valid, wall_key
                )
            )
            handle.write(
                "R454_G8B_OUTPUT run={} stream_match={} tokens_match={} logits_match_pin={}\n".format(
                    payload["run_id"],
                    checks["stream_match"],
                    checks["tokens_match"],
                    checks["logits_match_pin"],
                )
            )
            handle.write(
                "R454_G8B_ALGORITHM run=%s selected=%s status=%s observations=%d recipe=%s\n"  # noqa: UP031
                % (
                    payload["run_id"],
                    selected["algo"] if selected else "NOT_LOGGED",
                    payload["algorithm_blob_status"],
                    len(observations),
                    payload["batched_recipe"],
                )
            )
    return 0 if all_valid else 2


if __name__ == "__main__":
    sys.exit(main())
