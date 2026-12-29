#!/usr/bin/env python3
import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
face = sys.argv[2]
prefix = sys.argv[3]
expected_md5 = sys.argv[4]
expected_head = sys.argv[5]
layers = int(sys.argv[6])
phi4_gate = sys.argv[7] == "1"
control_root = root / f"{prefix}-control"
candidate_root = root / f"{prefix}-candidate"
control = json.loads((control_root / "analysis.json").read_text())
candidate = json.loads((candidate_root / "analysis.json").read_text())
errors = []
for label, analysis in (("control", control), ("candidate", candidate)):
    if analysis.get("status") != "PARTITION":
        errors.append(f"{label}:STATUS_{analysis.get('status')}")
    if analysis.get("errors"):
        errors.extend(f"{label}:{error}" for error in analysis["errors"])


def raw(arm, mode):
    return json.loads((root / "results" / f"{prefix}-{arm}-{mode}.json").read_text())


def output_records(arm):
    records = []
    for mode in ("unprofiled", "profiled"):
        payload = raw(arm, mode)
        if payload.get("wheel_so_md5") != expected_md5:
            errors.append(f"{arm}:{mode}:WHEEL_MD5")
        if payload.get("repo_head") != expected_head:
            errors.append(f"{arm}:{mode}:HEAD")
        if payload.get("scope", {}).get("answer_key_change") != "NONE":
            errors.append(f"{arm}:{mode}:ANSWER_KEY")
        if not payload.get("valid") or not payload.get("complete"):
            errors.append(f"{arm}:{mode}:ARM_INVALID")
        if payload.get("steady", {}).get("n") != 9:
            errors.append(f"{arm}:{mode}:STEADY_COUNT")
        records.append(payload)
    return records


control_payloads = output_records("control")
candidate_payloads = output_records("candidate")


def output_gate(payloads):
    gates = [payload.get("output_gate", {}) for payload in payloads]
    if any(gate.get("count") != 8 for gate in gates):
        errors.append("OUTPUT_GATE_COUNT")
    return gates


control_gates = output_gate(control_payloads)
candidate_gates = output_gate(candidate_payloads)
for index, (left, right) in enumerate(zip(control_gates, candidate_gates)):
    for key in ("identity_1token", "identity_8token"):
        a = left.get(key, {})
        b = right.get(key, {})
        for field in ("generated_token_ids", "stream_sha"):
            if a.get(field) != b.get(field):
                errors.append(f"OUTPUT_MISMATCH_{key}_{field}")
    if left.get("identity_8token", {}).get("logits_sha256") != right.get(
        "identity_8token", {}
    ).get("logits_sha256"):
        errors.append("LOGITS_DIGEST_MISMATCH")
    if left.get("identity_8token", {}).get("last_logits_shape") != right.get(
        "identity_8token", {}
    ).get("last_logits_shape"):
        errors.append("LOGITS_SHAPE_MISMATCH")
for mode_index, mode in enumerate(("unprofiled", "profiled")):
    left_reps = [
        rep
        for rep in control_payloads[mode_index].get("reps", [])
        if "error" not in rep
    ]
    right_reps = [
        rep
        for rep in candidate_payloads[mode_index].get("reps", [])
        if "error" not in rep
    ]
    left_tokens = [rep.get("generated_token_ids") for rep in left_reps]
    right_tokens = [rep.get("generated_token_ids") for rep in right_reps]
    if left_tokens != right_tokens:
        errors.append(f"REP_TOKEN_STREAM_MISMATCH_{mode}")


def attention_row(analysis):
    for row in analysis.get("class_rollup", []):
        if row.get("key") == "attention":
            return row
    return None


control_attention = attention_row(control)
candidate_attention = attention_row(candidate)
if not control_attention or not candidate_attention:
    errors.append("ATTENTION_CLASS_ROW_MISSING")
else:
    for field in ("median_gpu_ms", "ms_per_layer"):
        if not (candidate_attention.get(field) < control_attention.get(field)):
            errors.append(f"ATTENTION_NOT_FALLING_{field}")


def median_total(analysis):
    values = [
        rep.get("gpu_ms")
        for rep in analysis.get("per_rep", [])
        if rep.get("gpu_ms") is not None
    ]
    return statistics.median(values) if values else None


control_total = median_total(control)
candidate_total = median_total(candidate)
control_wall = control_payloads[0].get("steady", {}).get("median_ms")
candidate_wall = candidate_payloads[0].get("steady", {}).get("median_ms")
wall_gate = None
if phi4_gate:
    wall_gate = {
        "min_ms": 152.378,
        "max_ms": 157.832,
        "candidate_median_ms": candidate_wall,
    }
    if candidate_wall is None or not 152.378 <= candidate_wall <= 157.832:
        errors.append("PHI4_WALL_OUTSIDE_ACCEPTED_RANGE")
result = {
    "status": "PASS" if not errors else "FAIL",
    "face": face,
    "prefix": prefix,
    "wheel_md5": expected_md5,
    "source_head": expected_head,
    "layers": layers,
    "errors": sorted(set(errors)),
    "attention": {
        "control": control_attention,
        "candidate": candidate_attention,
        "control_total_gpu_ms_per_pass": control_total,
        "candidate_total_gpu_ms_per_pass": candidate_total,
        "gate": "candidate_attention_ms_per_layer_and_class_total_must_fall",
    },
    "phi4_wall_gate": wall_gate,
    "control_wall_median_ms": control_wall,
    "candidate_wall_median_ms": candidate_wall,
    "output_gates": {"control": control_gates, "candidate": candidate_gates},
    "route_counters": {
        "control": [rep.get("route_counters") for rep in control.get("per_rep", [])],
        "candidate": [
            rep.get("route_counters") for rep in candidate.get("per_rep", [])
        ],
    },
    "scope": {
        "build": True,
        "product_change": "R159_GATED",
        "vllm": "UNTOUCHED",
        "pr": "NONE",
        "merge": "NONE",
    },
}
(root / f"{prefix}-comparison.json").write_text(
    json.dumps(result, indent=2, sort_keys=True) + "\n"
)
lines = [
    f"STATUS: {result['status']}; FACE={face}; WHEEL_MD5={expected_md5}; HEAD={expected_head}",
    "FORM control=identity_run_gen_tokens_1 candidate=identity_run_gen_tokens_1 label=prefill+1 decode step",
    f"GATE2 attention_ms_per_layer control={control_attention.get('ms_per_layer') if control_attention else None} candidate={candidate_attention.get('ms_per_layer') if candidate_attention else None}",
    f"GATE2 attention_class_total_gpu_ms control={control_attention.get('median_gpu_ms') if control_attention else None} candidate={candidate_attention.get('median_gpu_ms') if candidate_attention else None}",
    f"CONTEXT all_class_total_gpu_ms control={control_total} candidate={candidate_total}",
    f"GATE3 token_stream_and_logits_digest_identical={str(not any(error.startswith(('OUTPUT_MISMATCH', 'LOGITS_', 'REP_TOKEN_STREAM_MISMATCH')) for error in errors)).lower()}",
]
if wall_gate:
    lines.append(
        f"GATE2 phi4_wall_accepted_range=152.378-157.832 candidate_median_ms={candidate_wall} control_median_ms={control_wall}"
    )
lines.append(f"ERRORS {json.dumps(result['errors'], sort_keys=True)}")
(root / f"{prefix}-terminal.md").write_text("\n".join(lines) + "\n")
for line in lines:
    print(line)
raise SystemExit(0 if not errors else 1)
