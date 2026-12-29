#!/usr/bin/env python3
"""Add the selected engine algorithm blob to one Gate 6b result file."""

import json
import re
import sys
from pathlib import Path

DECIDE = re.compile(
    r"\[gemm-decide\] M=(\d+) N=(\d+) K=(\d+) dt=(\d+) batch=(\d+) path=(\S+) algo=([0-9a-f]+)"
)


def main():
    if len(sys.argv) != 4:
        raise SystemExit(
            "usage: r454_g6cr_finalize.py RESULT_JSON LOG_FILE SESSION_LOG"
        )
    result_path, log_path, session_path = map(Path, sys.argv[1:])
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
    word = [
        item for item in observations if item["dt"] == "0" and int(item["M"]) > 100000
    ]
    selected = word[0] if word else None
    prompt_tokens = str(payload.get("prompt_tokens", ""))
    common = [
        item
        for item in observations
        if item["dt"] == "14"
        and item["N"] == prompt_tokens
        and item["M"] == "5120"
        and item["K"] == "3072"
    ]
    if not common:
        common = [
            item
            for item in observations
            if item["dt"] == "14" and item["N"] == prompt_tokens
        ]
    common_item = common[0] if common else None
    payload["algorithm_observations"] = observations
    payload["algorithm_blob"] = selected["algo"] if selected else None
    payload["selected_algorithm_blob"] = selected["algo"] if selected else None
    payload["selected_algorithm_shape"] = (
        {key: selected[key] for key in ("M", "N", "K", "dt", "batch", "path")}
        if selected
        else None
    )
    payload["common_dense_algorithm_blob"] = (
        common_item["algo"] if common_item else None
    )
    payload["common_dense_algorithm_shape"] = (
        {key: common_item[key] for key in ("M", "N", "K", "dt", "batch", "path")}
        if common_item
        else None
    )
    payload["algorithm_blob_status"] = (
        "observed" if selected else "not_logged_rocblas_recipe_pinned"
    )
    payload["batched_recipe"] = "rocblas_f32_solution_index_0"
    payload["rocblas_f32_solution_index"] = 0
    payload["rocblas_f32_batched_solution_index"] = 0
    payload["recipe_match_key"] = "rocblas_f32_solution_index_0"
    result_path.write_text(json.dumps(payload, indent=2) + "\n")
    with session_path.open("a") as handle:
        handle.write(
            "R454_G6CR_ALGORITHM run=%s face=%s arm=%s selected=%s common_dense=%s status=%s observations=%d\n"  # noqa: UP031
            % (
                payload.get("run_id", "unknown"),
                payload.get("face", "unknown"),
                payload.get("arm", "unknown"),
                selected["algo"] if selected else "NOT_LOGGED",
                common_item["algo"] if common_item else "NOT_LOGGED",
                payload["algorithm_blob_status"],
                len(observations),
            )
        )
    with session_path.open("a") as handle:
        handle.write(
            "R454_G6CR_RECIPE run={} face={} arm={} recipe={} single_index={} batched_index={}\n".format(
                payload.get("run_id", "unknown"),
                payload.get("face", "unknown"),
                payload.get("arm", "unknown"),
                payload["batched_recipe"],
                payload["rocblas_f32_solution_index"],
                payload["rocblas_f32_batched_solution_index"],
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
