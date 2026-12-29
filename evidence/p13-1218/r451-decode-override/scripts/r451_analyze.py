import json
import math
import re
import statistics
import sys
from pathlib import Path

remote = (
    Path(sys.argv[1]) if len(sys.argv) > 1 else Path("<LOCAL>/projects/r451-remote")
)
out_root = remote / "r451-output-attempt2"
records = {}
for path in sorted(out_root.rglob("*-unprofiled.json")):
    rel = path.relative_to(out_root)
    face, pair_dir, arm_dir = rel.parts[:3]
    pair = int(pair_dir.removeprefix("pair"))
    data = json.loads(path.read_text())
    env = data["instrument_provenance"]["env_knobs"]
    steady = data["steady"]
    gate = data["output_gate"]
    gen_tokens = int(env["R70_GEN_TOKENS"])
    median_decode = steady["median_decode_ms"]
    records[(face, pair, arm_dir)] = {
        "path": str(path.relative_to(out_root)),
        "face": face,
        "valid": data["valid"],
        "complete": data["complete"],
        "dependency_provenance": data["instrument_provenance"]["status"],
        "wheel_md5": data["wheel_so_md5"],
        "repo_head": data["repo_head"],
        "override": env["MLX_ROCM_F32_LOGITS"],
        "gen_tokens": gen_tokens,
        "steady_n": steady["n"],
        "median_decode_ms": median_decode,
        "median_decode_ms_per_step": median_decode / (gen_tokens - 1),
        "decode_tok_s": steady["decode_tok_s"],
        "steady_spread_ms": steady["spread_ms"],
        "output_stream_sha": gate.get("stream_sha"),
        "output_logits_sha256": gate.get("logits_sha256"),
        "output_logits_dtype": gate.get("logits_dtype"),
        "output_logits_hash_dtype": gate.get("logits_hash_dtype"),
        "steady_stream_shas": sorted(
            {r.get("stream_sha") for r in data["reps"] if r.get("stream_sha")}
        ),
    }

order = {}
for line in (out_root / "session.log").read_text(errors="replace").splitlines():
    match = re.search(
        r"R451_ARM_START face=(\S+) pair=(\d+) arm=(\S+) override=(\d+)", line
    )
    if match:
        face, pair, arm, flag = match.groups()
        order.setdefault((face, int(pair)), []).append(arm)

faces = {}
for face in ("phi4-mini", "mistral-7b"):
    pairs = {}
    for pair in (0, 1, 2):
        off = records[(face, pair, "off")]
        on = records[(face, pair, "on")]
        pairs[pair] = {
            "off": off,
            "on": on,
            "delta_on_minus_off_ms_per_step": on["median_decode_ms_per_step"]
            - off["median_decode_ms_per_step"],
            "output_stream_match": off["output_stream_sha"] == on["output_stream_sha"],
            "output_score_match": off["output_logits_sha256"]
            == on["output_logits_sha256"],
            "order": order.get((face, pair), []),
        }
    off_values = [pairs[p]["off"]["median_decode_ms_per_step"] for p in pairs]
    on_values = [pairs[p]["on"]["median_decode_ms_per_step"] for p in pairs]
    deltas = [pairs[p]["delta_on_minus_off_ms_per_step"] for p in pairs]
    off_sem = (
        statistics.stdev(off_values) / math.sqrt(len(off_values))
        if len(off_values) > 1
        else None
    )
    mean_delta = statistics.mean(deltas)
    off_first = [
        pairs[p]["delta_on_minus_off_ms_per_step"]
        for p in pairs
        if pairs[p]["order"] and pairs[p]["order"][0] == "off"
    ]
    on_first = [
        pairs[p]["delta_on_minus_off_ms_per_step"]
        for p in pairs
        if pairs[p]["order"] and pairs[p]["order"][0] == "on"
    ]
    faces[face] = {
        "pairs": pairs,
        "off_between_process_sem_ms_per_step": off_sem,
        "three_off_sem_threshold_ms_per_step": (
            3 * off_sem if off_sem is not None else None
        ),
        "mean_paired_delta_on_minus_off_ms_per_step": mean_delta,
        "absolute_mean_delta_exceeds_three_off_sem": (
            abs(mean_delta) > 3 * off_sem if off_sem is not None else None
        ),
        "sign_agreement": all(d > 0 for d in deltas) or all(d < 0 for d in deltas),
        "off_first_mean_delta_ms_per_step": (
            statistics.mean(off_first) if off_first else None
        ),
        "on_first_mean_delta_ms_per_step": (
            statistics.mean(on_first) if on_first else None
        ),
        "order_term_diagnostic_ms_per_step": (
            statistics.mean(off_first) - statistics.mean(on_first)
            if off_first and on_first
            else None
        ),
        "all_processes_valid": all(
            r["valid"] and r["complete"] for r in records.values() if r["face"] == face
        ),
        "all_dependency_provenance_proven": all(
            r["dependency_provenance"] == "PROVEN"
            for r in records.values()
            if r["face"] == face
        ),
        "one_wheel": len(
            {r["wheel_md5"] for r in records.values() if r["face"] == face}
        )
        == 1,
        "five_steady_reps_per_process": all(
            r["steady_n"] == 5 for r in records.values() if r["face"] == face
        ),
    }

attempts = []
for attempt in (1, 2):
    root = remote / f"r451-output-attempt{attempt}"
    text = (root / "session.log").read_text(errors="replace")
    start = re.search(r"R451_START iso=(\S+)", text)
    done = re.search(
        r"R451_DONE iso=(\S+) elapsed_s=(\d+) rc=(\d+) result_files=(\d+)", text
    )
    attempts.append(
        {
            "attempt": attempt,
            "start_iso": start.group(1) if start else None,
            "done_iso": done.group(1) if done else None,
            "elapsed_s": int(done.group(2)) if done else None,
            "rc": int(done.group(3)) if done else None,
            "result_files": int(done.group(4)) if done else None,
            "output_gate_error": "bfloat16 NumPy conversion" if attempt == 1 else None,
        }
    )
analysis = {
    "status": (
        "COMPLETE"
        if all(f["all_processes_valid"] for f in faces.values())
        else "PARTIAL"
    ),
    "wheel_md5": "7561f76800808802b65e8e639e4d7b42",
    "result_files": len(records),
    "expected_result_files": 12,
    "attempts": attempts,
    "total_round_elapsed_s": sum(a["elapsed_s"] or 0 for a in attempts),
    "hard_stop_s": 600,
    "within_hard_stop": sum(a["elapsed_s"] or 0 for a in attempts) <= 600,
    "faces": faces,
    "percentage_claim": "NONE",
}
print(json.dumps(analysis, indent=2, sort_keys=True))
