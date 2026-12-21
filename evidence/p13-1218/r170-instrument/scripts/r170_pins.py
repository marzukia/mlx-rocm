#!/usr/bin/env python3
"""Bank output pins for the five faces that lacked rig pins on both wheels."""

import argparse
import json
from pathlib import Path

WHEEL_3C = "3c4975f2878b4c9d4e5cfd0b78f4a7b8"
WHEEL_D = "d673edeaeae294fa9144e516dd30063d"
FACES = ("llama31-8b", "gemma-4-e4b", "nemotron-e4b", "qwen35-4b", "llama32-3b")
SOURCES = {
    WHEEL_3C: {
        "llama31-8b": "r164-battery/main/results/llama31-8b.json",
        "gemma-4-e4b": "r164-battery/main/results/gemma-4-e4b.json",
        "nemotron-e4b": "r164-battery/main/results/nemotron-e4b.json",
        "qwen35-4b": "r164-battery/main/results/qwen35-4b.json",
        "llama32-3b": "r164-battery/llama32-attempt3/result.json",
    },
    WHEEL_D: {face: f"r168b-battery/results/{face}.json" for face in FACES},
}


def load(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    repo = Path(args.repo)
    evidence = Path(args.evidence)
    wheels = {}
    for wheel, sources in SOURCES.items():
        wheels[wheel] = {}
        for face in FACES:
            relative = sources[face]
            payload = load(evidence / relative)
            if payload.get("wheel_so_md5") != wheel:
                raise SystemExit(f"wheel mismatch: {relative}")
            gate = payload.get("output_gate") or {}
            accepted = load(repo / "harness" / "pins" / f"{face}.idfull.json")
            accepted128 = load(repo / "harness" / "pins" / f"{face}.id128.json")
            observed = gate.get("generated_token_ids") or []
            clean = bool(
                payload.get("valid")
                and payload.get("complete")
                and not payload.get("error")
            )
            wheels[wheel][face] = {
                "source": relative,
                "clean_process_run": clean,
                "process_valid": payload.get("valid"),
                "complete": payload.get("complete"),
                "error": payload.get("error"),
                "accepted_idfull_match": observed == accepted.get("tokens", [])[:8],
                "accepted_id128_match": observed == accepted128.get("tokens", [])[:8],
                "prompt_identity_match": payload.get("prompt_tokens")
                == accepted.get("prompt_tokens"),
                "prompt_tokens": payload.get("prompt_tokens"),
                "generated_token_ids": observed,
                "stream_sha": (gate.get("identity_1token") or {}).get("stream_sha"),
                "eight_token_stream_sha": (gate.get("identity_8token") or {}).get(
                    "stream_sha"
                ),
                "logits_sha256": (gate.get("identity_8token") or {}).get(
                    "logits_sha256"
                ),
            }
    payload = {
        "method": "content-only output-pin bank from clean per-face processes; accepted-class fields remain visible",
        "wheels": wheels,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    clean_count = sum(
        record["clean_process_run"]
        for wheel in wheels.values()
        for record in wheel.values()
    )
    print(
        json.dumps(
            {"output": str(output), "clean_process_runs": clean_count}, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
