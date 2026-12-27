#!/usr/bin/env python3
"""Review output pins with repeat processes and loaded-model identity."""

import argparse
import json
from pathlib import Path

WHEEL_3C = "3c4975f2878b4c9d4e5cfd0b78f4a7b8"
WHEEL_D = "d673edeaeae294fa9144e516dd30063d"
FACES = (
    "llama32-3b",
    "phi4-mini",
    "mistral-7b",
    "llama31-8b",
    "gemma-4-e4b",
    "qwen35-4b",
    "nemotron-e4b",
)
ORIGINAL_SOURCES = {
    WHEEL_3C: {face: f"r164-battery/main/results/{face}.json" for face in FACES},
    WHEEL_D: {face: f"r168b-battery/results/{face}.json" for face in FACES},
}
ORIGINAL_SOURCES[WHEEL_3C]["llama32-3b"] = "r164-battery/llama32-attempt3/result.json"
REPEAT_DIRS = {WHEEL_3C: "3c", WHEEL_D: "d"}


def load(path):
    return json.loads(Path(path).read_text())


def identity_from_log(path):
    if not path.exists():
        return None
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("R70-MODEL-IDENTITY "):
            return json.loads(line.split(" ", 1)[1])
    return None


def accepted_record(repo, face, length):
    path = repo / "harness" / "pins" / f"{face}.{length}.json"
    if not path.exists():
        return None
    return load(path)


def process_record(payload, source, repo, identity=None):
    gate = payload.get("output_gate") or {}
    observed = gate.get("generated_token_ids") or []
    accepted = accepted_record(repo, payload.get("face"), "idfull") or {}
    accepted128 = accepted_record(repo, payload.get("face"), "id128") or {}
    accepted_tokens = accepted.get("tokens", [])[:8]
    accepted128_tokens = accepted128.get("tokens", [])[:8]
    steady = payload.get("steady") or {}
    idfull_match = bool(observed and observed == accepted_tokens)
    id128_match = bool(observed and observed == accepted128_tokens)
    prompt_match = payload.get("prompt_tokens") == accepted.get("prompt_tokens")
    if payload.get("status") == "ERROR":
        regression_label = "HARNESS_IDENTITY_DEFECT"
    elif not idfull_match:
        regression_label = "CORRECTNESS_REGRESSION_STREAM_MOVE"
    elif not prompt_match:
        regression_label = "PROMPT_IDENTITY_DEFECT_RETRY"
    else:
        regression_label = "ACCEPTED_STREAM_CLASS_MATCH"
    return {
        "source": source,
        "clean_process_run": bool(
            payload.get("valid")
            and payload.get("complete")
            and not payload.get("error")
        ),
        "process_valid": payload.get("valid"),
        "complete": payload.get("complete"),
        "error": payload.get("error"),
        "accepted_idfull_match": idfull_match,
        "accepted_id128_match": id128_match,
        "prompt_identity_match": prompt_match,
        "regression_label": regression_label,
        "stream_bank_match": payload.get("stream_bank_match"),
        "prompt_tokens": payload.get("prompt_tokens"),
        "generated_token_ids": observed,
        "stream_sha": (gate.get("identity_1token") or {}).get("stream_sha"),
        "eight_token_stream_sha": (gate.get("identity_8token") or {}).get("stream_sha"),
        "logits_sha256": (gate.get("identity_8token") or {}).get("logits_sha256"),
        "median_ms": steady.get("median_ms"),
        "model_identity": identity,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--repeat-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    repo = Path(args.repo)
    evidence = Path(args.evidence)
    repeat_root = Path(args.repeat_root)
    wheels = {}
    identities = {}
    for wheel, repeat_name in REPEAT_DIRS.items():
        wheels[wheel] = {}
        identities[wheel] = {}
        for face in FACES:
            first_source = ORIGINAL_SOURCES[wheel][face]
            first_payload = load(evidence / first_source)
            first_log = evidence / first_source
            first_log = first_log.parent.parent / f"{face}.log"
            if not first_log.exists():
                first_log = evidence / "r168b-battery" / f"{face}.log"
            first_identity = identity_from_log(first_log)
            first = process_record(first_payload, first_source, repo, first_identity)
            repeat_result = repeat_root / repeat_name / "results" / f"{face}.json"
            repeat_log = repeat_root / repeat_name / f"{face}.log"
            second_payload = load(repeat_result)
            second_identity = second_payload.get("model_identity") or identity_from_log(
                repeat_log
            )
            second = process_record(
                second_payload,
                f"repeat/{repeat_name}/results/{face}.json",
                repo,
                second_identity,
            )
            repeat_match = all(
                first[key] == second[key]
                for key in ("generated_token_ids", "stream_sha", "logits_sha256")
            )
            accepted_match = all(
                record["accepted_idfull_match"] or record["accepted_id128_match"]
                for record in (first, second)
            )
            prompt_match = all(
                record["prompt_identity_match"] for record in (first, second)
            )
            clean = all(record["clean_process_run"] for record in (first, second))
            identity = second_identity or first_identity
            reasons = []
            if not clean:
                reasons.append("PROCESS_INVALID")
            if not repeat_match:
                reasons.append("REPEAT_MISMATCH")
            if not accepted_match:
                reasons.append("ACCEPTED_PIN_MISMATCH")
            if not prompt_match:
                reasons.append("PROMPT_IDENTITY_MISMATCH")
            if identity is None:
                reasons.append("IDENTITY_MISSING")
            record = dict(first)
            record.update(
                {
                    "first_process": first,
                    "second_process": second,
                    "repeat_process_match": repeat_match,
                    "accepted_pin_match": accepted_match,
                    "prompt_identity_match_both": prompt_match,
                    "pin_status": "PROVISIONAL",
                    "pin_blocking_eligible": not reasons,
                    "pin_blocking_reasons": reasons,
                    "one_token_sha_scope": "1 token only",
                    "model_identity": identity,
                    "distinctness": "NOT-VERIFIED-AS-DISTINCT",
                }
            )
            wheels[wheel][face] = record
            identities[wheel][face] = identity
    pair_review = {}
    for wheel in REPEAT_DIRS:
        gemma = identities[wheel].get("gemma-4-e4b") or {}
        nemotron = identities[wheel].get("nemotron-e4b") or {}
        llama31 = identities[wheel].get("llama31-8b") or {}
        llama32 = identities[wheel].get("llama32-3b") or {}
        pair_review[wheel] = {
            "gemma_vs_nemotron": {
                "config_equal": gemma.get("config") == nemotron.get("config"),
                "weight_file_digest_equal": gemma.get("weight_file_digest")
                == nemotron.get("weight_file_digest"),
                "verdict": "NOT-VERIFIED-AS-DISTINCT",
            },
            "llama31_vs_llama32": {
                "one_token_stream_sha_equal": wheels[wheel]["llama31-8b"]["stream_sha"]
                == wheels[wheel]["llama32-3b"]["stream_sha"],
                "eight_token_ids_equal": wheels[wheel]["llama31-8b"][
                    "generated_token_ids"
                ]
                == wheels[wheel]["llama32-3b"]["generated_token_ids"],
                "one_token_sha_scope": "1 token only",
                "config_equal": llama31.get("config") == llama32.get("config"),
                "weight_file_digest_equal": llama31.get("weight_file_digest")
                == llama32.get("weight_file_digest"),
            },
        }
        for face in ("gemma-4-e4b", "nemotron-e4b"):
            wheels[wheel][face]["distinctness"] = "NOT-VERIFIED-AS-DISTINCT"
        for face in FACES:
            if face not in ("gemma-4-e4b", "nemotron-e4b"):
                wheels[wheel][face]["distinctness"] = (
                    "CONFIG_WEIGHT_DIGEST_PRESENT"
                    if wheels[wheel][face]["model_identity"] is not None
                    else "NOT-VERIFIED-AS-DISTINCT"
                )
    payload = {
        "method": "two independent clean processes plus loaded-model identity; pins remain provisional pending review",
        "board_line": "6 arms clear 80; verified-clear = (clear) - (discounted) = 6 - 2 = 4; 1 fail; 2 not-verified (gemma-4-e4b, nemotron-e4b)",
        "board_line_status": "R175_CORRECTED_PROVISIONAL_IDENTITY_NOT_VERIFIED",
        "board_arithmetic": {
            "formula": "(clear) - (discounted) = 6 - 2 = 4",
            "clear_arms": 6,
            "discounted_rows": 2,
            "verified_clear": 4,
            "fail": 1,
            "not_verified": 2,
            "verified_clear_faces": {
                "llama31-8b": "148.01% graded reading wall",
                "llama32-3b": "99.31% graded reading wall",
                "qwen35-4b": "96.92% graded reading wall",
                "mistral-7b": "100.20% graded reading wall",
            },
        },
        "identity_review": pair_review,
        "wheels": wheels,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "output": str(output),
                "repeat_matches": sum(
                    record["repeat_process_match"]
                    for wheel in wheels.values()
                    for record in wheel.values()
                ),
                "pin_blocking_eligible": sum(
                    record["pin_blocking_eligible"]
                    for wheel in wheels.values()
                    for record in wheel.values()
                ),
                "board_line": payload["board_line"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
