#!/usr/bin/env python3
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
PIN = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "answer-key-pin.json"


def load(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def first_difference(left, right):
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    if len(left) != len(right):
        return min(len(left), len(right))
    return None


control = load("control-both")
candidate = load("candidate-both")
pin = json.loads(PIN.read_text())
pin_tokens = pin["tokens"]
control_tokens = control["reps"][0]["generated_token_ids"]
candidate_tokens = candidate["reps"][0]["generated_token_ids"]
control_gate = control["output_gate"]
candidate_gate = candidate["output_gate"]
installed = []
log_path = ROOT / "installed-code-control.log"
if log_path.exists():
    for line in log_path.read_text(errors="replace").splitlines():
        if line.startswith("R153-INSTALLED-CHECK "):
            installed.append(json.loads(line.split(" ", 1)[1]))
result = {
    "status": "EXACTNESS_BLOCKED",
    "route_label": "ROUTE_FUSED_UNPACK",
    "graded_shape": {"prompt_tokens": control["prompt_tokens"], "mrun": 977},
    "flag0_flag1": {
        "eight_token_stream_match": control_gate["generated_token_ids"]
        == candidate_gate["generated_token_ids"]
        and control_gate["stream_sha"] == candidate_gate["stream_sha"],
        "eight_token_logits_digest_match": control_gate["logits_sha256"]
        == candidate_gate["logits_sha256"],
        "control_logits_sha256": control_gate["logits_sha256"],
        "candidate_logits_sha256": candidate_gate["logits_sha256"],
        "512_token_stream_match": control_tokens == candidate_tokens,
        "control_stream_sha": control["reps"][0]["stream_sha"],
        "candidate_stream_sha": candidate["reps"][0]["stream_sha"],
    },
    "answer_key_rows": [
        {
            "pin": PIN.name,
            "pin_tokens": len(pin_tokens),
            "control_tokens": len(control_tokens),
            "candidate_tokens": len(candidate_tokens),
            "control_match": control_tokens == pin_tokens,
            "candidate_match": candidate_tokens == pin_tokens,
            "control_first_difference": first_difference(control_tokens, pin_tokens),
            "candidate_first_difference": first_difference(
                candidate_tokens, pin_tokens
            ),
        }
    ],
    "installed_code_control": installed,
    "wall_disposition": "CONTEXT_ONLY_EXACTNESS_BLOCKED; no percentage",
}
result["exactness_blocked"] = not result["flag0_flag1"][
    "eight_token_logits_digest_match"
]
(ROOT / "exactness-addendum.json").write_text(
    json.dumps(result, indent=2, sort_keys=True) + "\n"
)
print("R153-EXACTNESS " + json.dumps(result, sort_keys=True))
