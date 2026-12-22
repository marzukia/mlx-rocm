#!/usr/bin/env python3
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "score-screen"
RAW = Path(os.environ.get("R187_SCORE_RAW", "/tmp/r187-attention-score-remote"))
PROMPT_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def scrub(data):
    text = data.decode("utf-8")
    replacements = []
    for original, replacement, label in (("/home/" + "and" + "ryo", "<HOME>", "private_operational_identifier"),
                                         ("and" + "ryo" + "@", "<OPERATOR>@", "operator_identity"),
                                         ("and" + "ryo", "<OPERATOR>", "operator_identity"),
                                         ("marzuki-" + "neon", "<HOST>", "hostname"),
                                         ("/mnt/" + "models", "<MODELS>", "guest_models_path")):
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
    return {"changed_element_count": int(np.count_nonzero(delta > 0)), "total_element_count": int(delta.size),
            "max_abs_delta": float(np.max(delta)), "mean_abs_delta": float(np.mean(delta)),
            "mean_bfloat16_steps": float(np.mean(steps)), "worst_bfloat16_steps": float(np.max(steps)),
            "elements_above_8_steps": int(np.count_nonzero(steps > 8))}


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
    records = {}
    route_lines = []
    for label in ("01-control", "02-reference"):
        record = json.loads((OUT / "raw/results" / f"{label}.json").read_text())
        log_text = (OUT / "raw/logs" / f"{label}.log").read_text(errors="replace")
        route = [line for line in log_text.splitlines() if "attention-reference-partition" in line]
        route_lines.extend(route)
        records[label] = {
            "complete": record.get("complete"), "output_gate": record.get("output_gate"),
            "median_ms": record.get("median_ms"), "cold_excluded_median_ms": record.get("cold_excluded_median_ms"),
            "reps": record.get("reps"), "route_lines": route,
            "token_identity_gate": "PASS" if record.get("prompt_tokens") == 978 and record.get("prompt_sha256") == PROMPT_SHA else "FAIL",
        }
    control_array = np.load(OUT / "raw/results/logits_01-control.npy", allow_pickle=False)
    reference_array = np.load(OUT / "raw/results/logits_02-reference.npy", allow_pickle=False)
    pair = metrics(control_array, reference_array)
    bad = control_array.copy()
    bad[0, 0] += 1.0
    firing = metrics(control_array, bad)
    if firing["changed_element_count"] != 1:
        raise RuntimeError("R187 analyzer bad case did not fire")
    words_identical = records["01-control"]["output_gate"]["generated_token_ids"] == records["02-reference"]["output_gate"]["generated_token_ids"]
    expected_route = "expected_output_tiles=496 grid_workgroups=496 allocated_rows=31744"
    route_proof = "PASS" if any(expected_route in line for line in route_lines) else "FAIL"
    # The carried payload/analyzer state comes from the accepted R197 bank.
    r197_analysis = json.loads((ROOT.parent / "r197-accumulation-order" / "analysis.json").read_text())
    analysis = {
        "status": "SCORE_SCREEN_COMPLETE_WORDS_DIFFER_DEFECT_STOP", "ruling": "RULING 4282",
        "wheel_md5": "7f2307f91ce1b7ab9e02ce4a401631f0", "source_head": "f740ae3db9cf2b1d207fe7d6d6037859cfd103a1",
        "records": records, "route_proof": route_proof, "route_evidence": route_lines[:1],
        "words_identical": words_identical, "pair": pair,
        "reads": {"a": "NOT_EVALUATED_WORDS_DIFFER", "b": "NOT_EVALUATED", "c": "NOT_EVALUATED", "d": "DEFECT_STOP", "e": "NOT_APPLICABLE_ROUTE_TAKEN"},
        "gates": {"token_identity": "PASS" if all(r["token_identity_gate"] == "PASS" for r in records.values()) else "FAIL",
                  "words": "FAIL", "route_proof": route_proof, "payload_floor": r197_analysis["gates"]["payload_floor"],
                  "analyzer_firing": "PASS", "analyzer_bad_case_changed_count": firing["changed_element_count"],
                  "carried_analyzer_firing": r197_analysis["gates"]["analyzer_firing"]["status"]},
        "card": "NOT_RUN_WORDS_DIFFER",
        "scope": {"build": "VERIFIED", "decode": "FROZEN", "pr": "NONE", "merge": "NONE", "anchor": "UNCHANGED", "vllm": "UNTOUCHED", "speed_sentence": "NONE", "anchor_percentage": "NONE"},
        "no_speed_sentence": True,
    }
    write_json(OUT / "analysis.json", analysis)
    lines = [
        "# R187/R188 attention score-screen terminal",
        "",
        "STATUS=SCORE_SCREEN_COMPLETE_WORDS_DIFFER_DEFECT_STOP; RUNS=2/2; BUILD=VERIFIED; CARD=NOT_RUN; DECODE=FROZEN; NO_SPEED_SENTENCE.",
        "WHEEL=7f2307f91ce1b7ab9e02ce4a401631f0; SOURCE=f740ae3db9cf2b1d207fe7d6d6037859cfd103a1.",
        f"ROUTE_PROOF={route_proof}; EVIDENCE={route_lines[0] if route_lines else 'MISSING'}.",
        f"RUN=01-control; COMPLETE={records['01-control']['complete']}; OUTPUT_GATE={records['01-control']['output_gate']['status']}; MEDIAN_MS={records['01-control']['median_ms']}; COLD_EXCLUDED_MEDIAN_MS={records['01-control']['cold_excluded_median_ms']}; TOKEN_IDENTITY={records['01-control']['token_identity_gate']}.",
        f"RUN=02-reference; COMPLETE={records['02-reference']['complete']}; OUTPUT_GATE={records['02-reference']['output_gate']['status']}; MEDIAN_MS={records['02-reference']['median_ms']}; COLD_EXCLUDED_MEDIAN_MS={records['02-reference']['cold_excluded_median_ms']}; TOKEN_IDENTITY={records['02-reference']['token_identity_gate']}.",
        f"WORDS_IDENTICAL={words_identical}; CHANGED_ELEMENTS={pair['changed_element_count']}/{pair['total_element_count']}; MAX_ABS={pair['max_abs_delta']}; MEAN_ABS={pair['mean_abs_delta']}; MEAN_BF16_STEPS={pair['mean_bfloat16_steps']}; WORST_BF16_STEPS={pair['worst_bfloat16_steps']}; ABOVE_8={pair['elements_above_8_steps']}.",
        "READ_D=DEFECT_STOP; TIMED_CARD=NOT_RUN; ANCHOR_PERCENTAGE=NONE.",
        f"GATE_TOKEN_IDENTITY={analysis['gates']['token_identity']}; GATE_WORDS=FAIL; GATE_ROUTE_PROOF={route_proof}; GATE_PAYLOAD_FLOOR={analysis['gates']['payload_floor']}; GATE_ANALYZER_FIRING=PASS.",
        "SCOPE=build=VERIFIED; card=NOT_RUN; decode=FROZEN; pr=NONE; merge=NONE; anchor=UNCHANGED; vllm=UNTOUCHED.",
        "NO_SPEED_SENTENCE; Cloudy computes every percentage.",
    ]
    (OUT / "terminal.md").write_text("\n".join(lines) + "\n")
    (OUT / "PROVENANCE.md").write_text("""# R187/R188 attention score-screen provenance

RAW_SOURCE=/var/tmp/r187-attention-score on Neon; fetched copy=/tmp/r187-attention-score-remote.
WHEEL_MD5=7f2307f91ce1b7ab9e02ce4a401631f0; PRODUCT_HEAD=f740ae3db9cf2b1d207fe7d6d6037859cfd103a1; RECORD_HEAD=b8027e5c48911e4ee0f1b64e7625db9784466d76.
DRIVER=evidence/p13-1218/r187-r188-attention-candidate/scripts/r187_attention_driver.py; LIVE_PROBE=evidence/p13-1218/r198-k8192-candidate/scripts/r198_score_probe_live.py; ANALYZER=evidence/p13-1218/r187-r188-attention-candidate/scripts/r187_attention_analyze.py.
Both runs completed in 4.025 s and 4.223 s. The control output gate passed; the reference output gate failed and words differ. Text logs and JSON are scrubbed; npy arrays are byte-for-byte copies. Git authorship is unchanged.
""")
    print(f"R187_ATTENTION_ANALYSIS=COMPLETE words_identical={words_identical} route_proof={route_proof} changed={pair['changed_element_count']}")


if __name__ == "__main__":
    main()
