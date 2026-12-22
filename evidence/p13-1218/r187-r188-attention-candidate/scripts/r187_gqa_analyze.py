#!/usr/bin/env python3
"""Independent RULING 4285 evidence analyzer and scrub packager."""
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ruling-4285"
RAW = Path(os.environ.get("R187_RAW", "/tmp/r187-gqa-ruling4285-remote"))
PROMPT_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
EXPECTED_STREAM = "adc48af7fc0a03dc"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def scrub(data):
    text = data.decode("utf-8")
    replacements = []
    for original, replacement, label in (
        ("/home/" + "and" + "ryo", "<HOME>", "private_operational_identifier"),
        ("and" + "ryo" + "@", "<OPERATOR>@", "operator_identity"),
        ("and" + "ryo", "<OPERATOR>", "operator_identity"),
        ("marzuki-" + "neon", "<HOST>", "hostname"),
        ("/mnt/" + "models", "<MODELS>", "guest_models_path"),
    ):
        if original in text:
            replacements.append(label)
            text = text.replace(original, replacement)
    return text.encode(), replacements


def metrics(control, candidate):
    control = control.astype(np.float64)
    candidate = candidate.astype(np.float64)
    delta = np.abs(control - candidate)
    magnitude = np.abs(control)
    relative = np.divide(delta, magnitude, out=np.zeros_like(delta), where=magnitude > 0)
    steps = relative * 256.0
    worst = int(np.argmax(steps))
    return {
        "changed_element_count": int(np.count_nonzero(delta > 0)),
        "total_element_count": int(delta.size),
        "max_abs_delta": float(np.max(delta)),
        "mean_abs_delta": float(np.mean(delta)),
        "mean_relative": float(np.mean(relative)),
        "mean_bfloat16_steps": float(np.mean(steps)),
        "worst_bfloat16_steps": float(np.max(steps)),
        "worst_step_abs_delta": float(delta.flat[worst]),
        "elements_above_8_steps": int(np.count_nonzero(steps > 8)),
    }


def route_evidence(log_text):
    required = ("kv_heads=8", "head_slots=3", "derived_slots=3", "slots_x_kv_heads=24",
                "query_heads=24", "exact_pairing=true", "clamp_can_fire=false")
    lines = [line for line in log_text.splitlines() if "[attention-reference-partition]" in line]
    matching = [line for line in lines if all(field in line for field in required)]
    return (bool(matching), matching[0] if matching else (lines[0] if lines else "MISSING"))


def main():
    if OUT.exists():
        raise SystemExit(f"R187-ABORT existing_output={OUT}")
    (OUT / "raw").mkdir(parents=True)
    manifest = {"scope": "text logs and JSON scrubbed; npy arrays copied byte-for-byte", "files": []}
    for source in sorted(RAW.rglob("*")):
        if not source.is_file():
            continue
        relative = source.relative_to(RAW)
        target = OUT / "raw" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.suffix == ".npy":
            shutil.copyfile(source, target)
            manifest["files"].append({"path": str(relative), "sha256": sha(source), "replacements": []})
        else:
            original = source.read_bytes()
            cleaned, replacements = scrub(original)
            target.write_bytes(cleaned)
            manifest["files"].append({"path": str(relative), "original_sha256": hashlib.sha256(original).hexdigest(),
                                      "scrubbed_sha256": sha(target), "replacements": replacements})
    write_json(OUT / "scrub-manifest.json", manifest)
    decision = json.loads((OUT / "raw/results/screen-decision.json").read_text())
    summary = json.loads((OUT / "raw/results/driver-summary.json").read_text())
    labels = list(summary.get("screen", {})) + list(summary.get("card", {}))
    records = {}
    for label in labels:
        path = OUT / "raw/results" / f"{label}.json"
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        log_path = OUT / "raw/logs" / f"{label}.log"
        records[label] = {
            "complete": record.get("complete"), "driver_rc": record.get("driver_rc"),
            "output_gate": record.get("output_gate", {}), "reps": record.get("reps", []),
            "median_ms": record.get("median_ms"), "cold_excluded_median_ms": record.get("cold_excluded_median_ms"),
            "prompt_tokens": record.get("prompt_tokens"), "prompt_sha256": record.get("prompt_sha256"),
            "log": log_path.read_text(errors="replace") if log_path.exists() else "",
        }
    control = records.get("01-control", {})
    candidate = records.get("02-gqa", {})
    control_gate = control.get("output_gate", {})
    candidate_gate = candidate.get("output_gate", {})
    words_match = (control_gate.get("generated_token_ids") == candidate_gate.get("generated_token_ids")
                   and control_gate.get("stream_sha") == EXPECTED_STREAM
                   and candidate_gate.get("stream_sha") == EXPECTED_STREAM)
    route_ok, route_line = route_evidence(candidate.get("log", ""))
    if route_ok != (decision.get("route_proof") == "PASS") or words_match != decision.get("words_match"):
        raise RuntimeError("R187 analyzer disagrees with driver gate decision")
    control_path = OUT / "raw/results/logits_01-control.npy"
    candidate_path = OUT / "raw/results/logits_02-gqa.npy"
    if control_path.exists() and candidate_path.exists():
        control_array = np.load(control_path, allow_pickle=False)
        candidate_array = np.load(candidate_path, allow_pickle=False)
        board = metrics(control_array, candidate_array)
        bad = control_array.copy()
        bad[0, 0] += 1.0
        firing = metrics(control_array, bad)
        if firing["changed_element_count"] != 1:
            raise RuntimeError("R187 analyzer bad case did not fire")
        analyzer_firing = "PASS"
    else:
        board = {"error": "MISSING_SCREEN_ARRAYS"}
        firing = {"changed_element_count": 0}
        analyzer_firing = "NOT_FIRED"
    r197 = json.loads((ROOT.parent / "r197-accumulation-order" / "analysis.json").read_text())
    token_gate = "PASS" if records and all(r["prompt_tokens"] == 978 and r["prompt_sha256"] == PROMPT_SHA for r in records.values()) else "FAIL"
    card_labels = list(summary.get("card", {}))
    card_completed = sum(bool(records.get(label, {}).get("complete")) for label in card_labels)
    screen_completed_count = sum(bool(records.get(label, {}).get("complete")) for label in ("01-control", "02-gqa"))
    screen_complete = screen_completed_count == 2
    if not screen_complete or (decision.get("card_allowed") and card_completed < 8):
        status = "CRASH_TIMEOUT"
    elif decision.get("route_proof") != "PASS":
        status = "ROUTE_PROOF_FAIL"
    elif not words_match:
        status = "WORDS_DIFFER_BUILT_NEGATIVE"
    elif decision.get("card_allowed") and card_completed == 8:
        status = "SCREEN_WORDS_MATCH_CARD_COMPLETE"
    else:
        status = "SCREEN_WORDS_MATCH_CARD_NOT_RUN"
    per_run = {}
    for label, record in records.items():
        walls = [r.get("wall_ms") for r in record["reps"] if r.get("wall_ms") is not None]
        per_run[label] = {"complete": record["complete"], "driver_rc": record["driver_rc"],
                          "output_gate": record["output_gate"].get("status"), "walls_ms": walls,
                          "median_ms": record["median_ms"], "cold_excluded_median_ms": record["cold_excluded_median_ms"]}
    screen_labels = list(summary.get("screen", {}))
    screen_per_run = {label: per_run[label] for label in screen_labels if label in per_run}
    card_per_run = {label: per_run[label] for label in card_labels if label in per_run}
    analysis = {
        "status": status, "ruling": "RULING 4285", "source_head": "1a939edcfeaee69ad7102d653fd9e8dc806983f8",
        "wheel_md5": decision.get("wheel_md5") or json.loads((OUT / "raw/results/01-control.json").read_text()).get("wheel_md5"),
        "route_proof": "PASS" if route_ok else "FAIL", "route_evidence": route_line,
        "words_match": words_match, "expected_stream": EXPECTED_STREAM,
        "screen": {"driver_decision": decision, "delta_board": board, "word_gate": "PASS" if words_match else "FAIL", "per_run": screen_per_run},
        "card": {"allowed": decision.get("card_allowed"), "requested": 8 if decision.get("card_allowed") else 0,
                 "completed": card_completed, "order": card_labels, "per_run": card_per_run},
        "reads": {
            "a": "FIRED" if words_match else "NOT_FIRED",
            "b": "FIRED_BUILT_NEGATIVE" if screen_complete and route_ok and not words_match else "NOT_FIRED",
            "c": "FIRED_INSTRUMENT_FAILURE" if not route_ok else "NOT_FIRED",
            "d": "FIRED" if status == "CRASH_TIMEOUT" else "NOT_FIRED",
        },
        "gates": {"token_identity": token_gate, "route_proof": "PASS" if route_ok else "FAIL",
                  "words": "PASS" if words_match else "FAIL", "delta_board": "REPORTED",
                  "analyzer_firing": analyzer_firing, "analyzer_bad_case_changed_count": firing["changed_element_count"],
                  "payload_floor": r197["gates"]["payload_floor"], "carried_analyzer_firing": r197["gates"]["analyzer_firing"]["status"]},
        "scope": {"build": "VERIFIED", "card": status, "decode": "FROZEN", "pr": "NONE", "merge": "NONE",
                  "anchor": "UNCHANGED", "board_relabel": "NONE", "vllm": "UNTOUCHED", "speed_sentence": "NONE", "anchor_percentage": "NONE"},
        "no_speed_sentence": True,
    }
    write_json(OUT / "analysis.json", analysis)
    if "error" in board:
        delta_line = f"DELTA_BOARD=ERROR {board['error']}"
    else:
        delta_line = f"DELTA_BOARD changed={board['changed_element_count']}/{board['total_element_count']}; mean_bf16_steps={board['mean_bfloat16_steps']}; worst_bf16_steps={board['worst_bfloat16_steps']}; above8={board['elements_above_8_steps']}; max_abs={board['max_abs_delta']}; worst_step_abs={board['worst_step_abs_delta']}."
    lines = [
        "# R187/R188 RULING 4285 terminal",
        "",
        f"STATUS={status}; SCREEN={screen_completed_count}/2; CARD={card_completed}/8; BUILD=VERIFIED; DECODE=FROZEN; NO_SPEED_SENTENCE.",
        f"WHEEL={analysis['wheel_md5']}; SOURCE=1a939edcfeaee69ad7102d653fd9e8dc806983f8.",
        f"ROUTE_PROOF={'PASS' if route_ok else 'FAIL'}; EVIDENCE={route_line}.",
        f"WORD_GATE={'PASS' if words_match else 'FAIL'}; EXPECTED_STREAM={EXPECTED_STREAM}; CONTROL_STREAM={control_gate.get('stream_sha')}; CANDIDATE_STREAM={candidate_gate.get('stream_sha')}.",
        delta_line,
        f"CARD_ALLOWED={str(decision.get('card_allowed')).lower()}; CARD_COMPLETED={card_completed}/8; PER_RUN_WALLS=RECORDED.",
        f"READ_A={analysis['reads']['a']}; READ_B={analysis['reads']['b']}; READ_C={analysis['reads']['c']}; READ_D={analysis['reads']['d']}.",
        f"GATE_TOKEN_IDENTITY={token_gate}; GATE_ROUTE_PROOF={'PASS' if route_ok else 'FAIL'}; GATE_WORDS={'PASS' if words_match else 'FAIL'}; GATE_DELTA_BOARD={'ERROR' if 'error' in board else 'REPORTED'}; GATE_ANALYZER_FIRING={analyzer_firing}; GATE_PAYLOAD_FLOOR={r197['gates']['payload_floor']}.",
        "SCOPE=build=VERIFIED; decode=FROZEN; pr=NONE; merge=NONE; anchor=UNCHANGED; board_relabel=NONE; vllm=UNTOUCHED; anchor_percentage=NONE.",
        "NO_SPEED_SENTENCE; Cloudy computes every percentage.",
    ]
    for label, item in per_run.items():
        lines.append(f"RUN={label}; COMPLETE={item['complete']}; OUTPUT_GATE={item['output_gate']}; MEDIAN_MS={item['median_ms']}; COLD_EXCLUDED_MEDIAN_MS={item['cold_excluded_median_ms']}; WALLS_MS={json.dumps(item['walls_ms'])}.")
    (OUT / "terminal.md").write_text("\n".join(lines) + "\n")
    (OUT / "PROVENANCE.md").write_text("""# RULING 4285 evidence provenance

RAW_SOURCE=/var/tmp/r187-gqa-ruling4285-1a939edc; FETCHED_COPY=/tmp/r187-gqa-ruling4285-remote.
SOURCE_HEAD=1a939edcfeaee69ad7102d653fd9e8dc806983f8; BUILD_TIME=LOGGED_SEPARATELY; CARD_HARD_STOP_S=150.
DRIVER=evidence/p13-1218/r187-r188-attention-candidate/scripts/r187_gqa_driver.py; PROBE=evidence/p13-1218/r198-k8192-candidate/scripts/r198_score_probe_live.py; ANALYZER=evidence/p13-1218/r187-r188-attention-candidate/scripts/r187_gqa_analyze.py.
Text logs and JSON are scrubbed; npy arrays are byte-for-byte copies. Git authorship is unchanged. The recombine formula was not changed by the GQA geometry fix.
""")
    print(f"R187_GQA_ANALYSIS=COMPLETE status={status} words_match={words_match} route_proof={'PASS' if route_ok else 'FAIL'} card={card_completed}/8")


if __name__ == "__main__":
    main()
