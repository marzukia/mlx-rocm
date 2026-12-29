import json
import math
import re
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
records = {}
for path in sorted(root.rglob("*-unprofiled.json")):
    rel = path.relative_to(root)
    if len(rel.parts) < 4:
        continue
    face, pair_dir, arm = rel.parts[:3]
    if face not in ("phi4-mini", "mistral-7b") or not pair_dir.startswith("pair"):
        continue
    data = json.loads(path.read_text())
    if "instrument_provenance" not in data or "steady" not in data:
        continue
    env = data["instrument_provenance"]["env_knobs"]
    steady = data["steady"]
    gen_tokens = int(env["R70_GEN_TOKENS"])
    median_decode = steady["median_decode_ms"]
    records[(face, int(pair_dir.removeprefix("pair")), arm)] = {
        "path": rel.as_posix(),
        "valid": data["valid"],
        "complete": data["complete"],
        "dependency_provenance": data["instrument_provenance"]["status"],
        "wheel_md5": data["wheel_so_md5"],
        "repo_head": data["repo_head"],
        "prompt_sha256": data["prompt_sha256"],
        "override": env["MLX_ROCM_F32_LOGITS"],
        "gen_tokens": gen_tokens,
        "steady_n": steady["n"],
        "median_decode_ms_per_step": median_decode / (gen_tokens - 1),
        "decode_tok_s": steady["decode_tok_s"],
        "stream_shas": sorted(
            {r.get("stream_sha") for r in data["reps"] if r.get("stream_sha")}
            | {data["output_gate"].get("stream_sha")}
        ),
    }

expected_prompt = {
    "phi4-mini": "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da",
    "mistral-7b": "69095c639045b164f4e2e1cc7b82f050c28bf1057d9dc847abfadebeba38378e",
}
pin_lines = {"phi4-mini": 89.36, "mistral-7b": 87.2}
short_window = {"phi4-mini": 2.756120772251199, "mistral-7b": 0.7444429136211834}
faces = {}
for face in ("phi4-mini", "mistral-7b"):
    face_records = {key: value for key, value in records.items() if key[0] == face}
    pairs = {}
    for pair in (0, 1, 2):
        if (face, pair, "off") not in records or (face, pair, "on") not in records:
            continue
        off = records[(face, pair, "off")]
        on = records[(face, pair, "on")]
        pairs[pair] = {
            "off": off,
            "on": on,
            "delta_on_minus_off_ms_per_step": on["median_decode_ms_per_step"]
            - off["median_decode_ms_per_step"],
            "stream_match": off["stream_shas"] == on["stream_shas"],
        }
    if not pairs:
        faces[face] = {"status": "NO_COMPLETE_PAIRS"}
        continue
    off_values = [p["off"]["median_decode_ms_per_step"] for p in pairs.values()]
    deltas = [p["delta_on_minus_off_ms_per_step"] for p in pairs.values()]
    off_sem = (
        statistics.stdev(off_values) / math.sqrt(len(off_values))
        if len(off_values) > 1
        else None
    )
    mean_delta = statistics.mean(deltas)
    pair_spread = max(deltas) - min(deltas)
    shrink = short_window[face] - mean_delta
    transfer = (
        "REPRODUCES_WITHIN_SPREAD" if shrink <= pair_spread else "DOES_NOT_TRANSFER"
    )
    class_price = (
        min(short_window[face], mean_delta)
        if transfer == "DOES_NOT_TRANSFER"
        else mean_delta
    )
    off_mean_tok_s = statistics.mean(p["off"]["decode_tok_s"] for p in pairs.values())
    stream_sets = {tuple(r["stream_shas"]) for r in face_records.values()}
    faces[face] = {
        "pairs": pairs,
        "processes": len(face_records),
        "all_processes_valid": all(
            r["valid"] and r["complete"] for r in face_records.values()
        ),
        "all_dependency_provenance_proven": all(
            r["dependency_provenance"] == "PROVEN" for r in face_records.values()
        ),
        "one_wheel": len({r["wheel_md5"] for r in face_records.values()}) == 1,
        "one_prompt_sha": {r["prompt_sha256"] for r in face_records.values()}
        == {expected_prompt[face]},
        "one_generation_length": len({r["gen_tokens"] for r in face_records.values()})
        == 1,
        "five_steady_reps_per_process": all(
            r["steady_n"] == 5 for r in face_records.values()
        ),
        "determinism_gate": "PASS" if len(stream_sets) == 1 else "FAIL_STREAM_MOVE",
        "off_between_process_sem_ms_per_step": off_sem,
        "three_off_sem_threshold_ms_per_step": (
            3 * off_sem if off_sem is not None else None
        ),
        "mean_paired_delta_on_minus_off_ms_per_step": mean_delta,
        "treated_level_contrast_resolved": (
            abs(mean_delta) > 3 * off_sem if off_sem is not None else None
        ),
        "round_sign_agreement": all(d > 0 for d in deltas)
        or all(d < 0 for d in deltas),
        "pair_delta_spread_ms_per_step": pair_spread,
        "short_window_delta_ms_per_token": short_window[face],
        "short_window_shrink_ms_per_token": shrink,
        "short_window_transfer": transfer,
        "class_price_ms_per_token": class_price,
        "off_mean_decode_tok_s": off_mean_tok_s,
        "off_reaches_80_line": off_mean_tok_s >= pin_lines[face],
        "pin_80_line_tok_s": pin_lines[face],
    }

text = (
    (root / "session.log").read_text(errors="replace")
    if (root / "session.log").exists()
    else ""
)
done = re.search(
    r"R452_DONE iso=(\S+) elapsed_s=(\d+) rc=(\d+) result_files=(\d+)", text
)
analysis = {
    "status": (
        "COMPLETE"
        if len(records) == 12
        and all(
            f.get("all_processes_valid") and f.get("determinism_gate") == "PASS"
            for f in faces.values()
        )
        else "PARTIAL_OR_GATE_FAILURE"
    ),
    "result_files": len(records),
    "expected_result_files": 12,
    "elapsed_s": int(done.group(2)) if done else None,
    "rc": int(done.group(3)) if done else None,
    "within_hard_stop": int(done.group(2)) <= 600 if done else None,
    "faces": faces,
    "pre_registered_reads": {
        "treated_level_contrast": "absolute mean paired delta greater than three times the OFF between-process SEM",
        "short_window_transfer": "R451 delta minus R452 delta compared with the R452 pair-delta spread; smaller class price when shrink exceeds spread",
        "round_sign_agreement": "all pair deltas have the same nonzero sign",
        "determinism": "identical rep-plus-output-gate digest set across every process in each face",
        "off_arm_line": "mean OFF decode tok/s compared with the frozen 80 percent pin line; boolean only",
    },
    "percentage_claim": "NONE",
}
print(json.dumps(analysis, indent=2, sort_keys=True))
