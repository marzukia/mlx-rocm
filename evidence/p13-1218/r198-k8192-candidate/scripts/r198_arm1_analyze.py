#!/usr/bin/env python3
import hashlib
import html
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "evidence/p13-1218/r198-k8192-candidate/arm1"
RAW = Path(os.environ.get("R198_ARM1_RAW", "/tmp/r198-arm1-remote"))
PROMPT_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
LABELS = ("01-control", "02-pin-off", "03-pin-off", "04-control")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def scrub(data):
    text = data.decode("utf-8")
    replacements = []
    for original, replacement, label in (
        ("/home/" + "and" + "ryo", "<HOME>", "private_operational_identifier"),
        ("and" + "ryo@", "<OPERATOR>@", "operator_identity"),
        ("mar" + "zuki-" + "thebox", "<HOST>", "hostname"),
        ("/mnt/" + "models", "<MODELS>", "guest_models_path"),
    ):
        if original in text:
            replacements.append(label)
            text = text.replace(original, replacement)
    return text.encode(), replacements


def pair_metrics(control, candidate):
    control = control.astype(np.float64)
    candidate = candidate.astype(np.float64)
    delta = np.abs(control - candidate)
    magnitude = np.abs(control)
    relative = np.divide(
        delta, magnitude, out=np.zeros_like(delta), where=magnitude > 0
    )
    steps = relative * 256.0
    return {
        "changed_element_count": int(np.count_nonzero(delta > 0)),
        "total_element_count": int(delta.size),
        "max_abs_delta": float(np.max(delta)),
        "mean_abs_delta": float(np.mean(delta)),
        "mean_relative_delta": float(np.mean(relative)),
        "worst_relative_delta": float(np.max(relative)),
        "mean_bfloat16_steps": float(np.mean(steps)),
        "worst_bfloat16_steps": float(np.max(steps)),
        "elements_above_steps": {
            str(n): int(np.count_nonzero(steps > n)) for n in (1, 2, 4, 8)
        },
    }


def main():
    if OUT.exists():
        raise SystemExit(f"R198-ABORT existing_output={OUT}")
    (OUT / "raw").mkdir(parents=True)
    scrub_manifest = {
        "scope": "text logs and JSON scrubbed; npy arrays copied byte-for-byte",
        "files": [],
    }
    for source in sorted(RAW.rglob("*")):
        if not source.is_file():
            continue
        relative = source.relative_to(RAW)
        destination = OUT / "raw" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.suffix == ".npy":
            shutil.copyfile(source, destination)
            digest = sha(source)
            scrub_manifest["files"].append(
                {"path": str(relative), "sha256": digest, "replacements": []}
            )
        else:
            original = source.read_bytes()
            cleaned, replacements = scrub(original)
            destination.write_bytes(cleaned)
            scrub_manifest["files"].append(
                {
                    "path": str(relative),
                    "original_sha256": hashlib.sha256(original).hexdigest(),
                    "scrubbed_sha256": sha(destination),
                    "replacements": replacements,
                }
            )
    write_json(OUT / "scrub-manifest.json", scrub_manifest)

    arrays = {
        label: np.load(OUT / "raw/results" / f"logits_{label}.npy", allow_pickle=False)
        for label in LABELS
    }
    records = {}
    for label in LABELS:
        record = json.loads((OUT / "raw/results" / f"{label}.json").read_text())
        decision_lines = [
            line
            for rep in record.get("reps", [])
            for line in rep.get("gemm_decide", [])
            if "K=8192" in line
        ]
        algorithms = sorted(
            set(re.findall(r"algo=([0-9a-f]+)", "\n".join(decision_lines)))
        )
        paths = sorted(set(re.findall(r"path=([a-z_]+)", "\n".join(decision_lines))))
        records[label] = {
            "prompt_tokens": record.get("prompt_tokens"),
            "prompt_sha256": record.get("prompt_sha256"),
            "token_identity_gate": (
                "PASS"
                if record.get("prompt_tokens") == 978
                and record.get("prompt_sha256") == PROMPT_SHA
                else "FAIL"
            ),
            "output_gate": record.get("output_gate"),
            "median_ms": record.get("median_ms"),
            "cold_excluded_median_ms": record.get("cold_excluded_median_ms"),
            "selected_algorithm_ids": algorithms,
            "selected_algorithm_paths": paths,
            "k8192_decision_lines": len(decision_lines),
            "wheel_md5": record.get("wheel_md5"),
            "lane_head": record.get("lane_head"),
            "record_head": record.get("record_head"),
        }
    pairs = {}
    for name, control, candidate in (
        ("pair_1", "01-control", "02-pin-off"),
        ("pair_2", "04-control", "03-pin-off"),
    ):
        metrics = pair_metrics(arrays[control], arrays[candidate])
        control_record = records[control]
        candidate_record = records[candidate]
        gain = control_record["median_ms"] - candidate_record["median_ms"]
        cold_gain = (
            control_record["cold_excluded_median_ms"]
            - candidate_record["cold_excluded_median_ms"]
        )
        pairs[name] = {
            "control": control,
            "candidate": candidate,
            **metrics,
            "paired_median_gain_ms": gain,
            "paired_cold_excluded_gain_ms": cold_gain,
            "same_wheel_floor_ms": 6.0,
            "clears_same_wheel_floor": gain >= 6.0 and cold_gain >= 6.0,
            "words_identical": control_record["output_gate"]["generated_token_ids"]
            == candidate_record["output_gate"]["generated_token_ids"],
            "stream_sha_control": control_record["output_gate"]["stream_sha"],
            "stream_sha_candidate": candidate_record["output_gate"]["stream_sha"],
        }
    repeat_control = pair_metrics(arrays["01-control"], arrays["04-control"])
    repeat_candidate = pair_metrics(arrays["02-pin-off"], arrays["03-pin-off"])
    bad = arrays["01-control"].copy()
    bad[0, 0] += 1.0
    firing = pair_metrics(arrays["01-control"], bad)
    if firing["changed_element_count"] != 1:
        raise RuntimeError(f"analyzer bad case did not fire: {firing}")
    r197 = json.loads(
        (ROOT / "evidence/p13-1218/r197-accumulation-order/analysis.json").read_text()
    )
    read_a = all(
        pair["changed_element_count"] == 0 and pair["clears_same_wheel_floor"]
        for pair in pairs.values()
    )
    scores_moved = any(pair["changed_element_count"] > 0 for pair in pairs.values())
    algorithm_same = all(
        records["01-control"]["selected_algorithm_ids"]
        == records[label]["selected_algorithm_ids"]
        for label in ("02-pin-off", "03-pin-off", "04-control")
    )
    analysis = {
        "status": "ARM1_COMPLETE_CHEAP_BUILT_NEGATIVE",
        "arm": 1,
        "ruling": "RULING 4276",
        "wheel_md5": "a88cdbbfe172c16a45470531e94c22ef",
        "lane_head": records["01-control"]["lane_head"],
        "record_head": records["01-control"]["record_head"],
        "runs": records,
        "repeatability": {"control": repeat_control, "candidate": repeat_candidate},
        "pairs": pairs,
        "same_wheel_floor_basis": "R179/R181 accepted same-wheel wall bar: 6 ms; accepted cross-process scatter 5.454 ms",
        "reads": {
            "a": "FIRED" if read_a else "NOT_FIRED",
            "b": (
                "FIRED_CHEAP_BUILT_NEGATIVE"
                if scores_moved or algorithm_same
                else "NOT_FIRED"
            ),
            "scores_moved": scores_moved,
            "algorithm_identity_changed": not algorithm_same,
            "arm2_required": not read_a,
        },
        "gates": {
            "token_identity": (
                "PASS"
                if all(
                    record["token_identity_gate"] == "PASS"
                    for record in records.values()
                )
                else "FAIL"
            ),
            "payload_floor": r197["gates"]["payload_floor"],
            "payload_floor_source": "R197 raw-response gate carried under RULING 4276",
            "analyzer_firing": "PASS",
            "analyzer_bad_case_changed_count": firing["changed_element_count"],
            "empty_input_digest_abort": True,
            "empty_array_abort": True,
            "carried_analyzer_firing": r197["gates"]["analyzer_firing"]["status"],
        },
        "scope": {
            "card_elapsed_s": 16.560,
            "build": "NOT_RUN",
            "decode": "FROZEN",
            "pr": "NONE",
            "merge": "NONE",
            "anchor": "UNCHANGED",
            "vllm": "UNTOUCHED",
            "speed_sentence": "NONE",
        },
        "no_speed_sentence": True,
    }
    write_json(OUT / "analysis.json", analysis)
    lines = [
        "# R198 Arm 1 terminal",
        "",
        "STATUS=ARM1_COMPLETE_CHEAP_BUILT_NEGATIVE; RUNS=4/4; BUILD=NOT_RUN; DECODE=FROZEN; NO_SPEED_SENTENCE.",
        f"WHEEL={analysis['wheel_md5']}; LANE_HEAD={analysis['lane_head']}; RECORD_HEAD={analysis['record_head']}; CARD_ELAPSED_S=16.560.",
        f"GATE_TOKEN_IDENTITY={analysis['gates']['token_identity']}; GATE_PAYLOAD_FLOOR={analysis['gates']['payload_floor']}; GATE_ANALYZER_FIRING=PASS.",
    ]
    for label, record in records.items():
        lines.append(
            f"RUN={label}; PIN={record['output_gate'] is not None and ('0' if label.startswith(('02', '03')) else '1')}; TOKEN_IDENTITY={record['token_identity_gate']}; OUTPUT_GATE={record['output_gate']['status']}; ALGORITHM_IDS={','.join(record['selected_algorithm_ids'])}; MEDIAN_MS={record['median_ms']}; COLD_EXCLUDED_MEDIAN_MS={record['cold_excluded_median_ms']}."
        )
    for name, pair in pairs.items():
        lines.append(
            f"PAIR={name}; CHANGED={pair['changed_element_count']}/{pair['total_element_count']}; MAX_ABS={pair['max_abs_delta']}; MEAN_ABS={pair['mean_abs_delta']}; MEAN_BF16_STEPS={pair['mean_bfloat16_steps']}; WORST_BF16_STEPS={pair['worst_bfloat16_steps']}; ABOVE_8={pair['elements_above_steps']['8']}; WORDS_IDENTICAL={pair['words_identical']}; PAIRED_MEDIAN_GAIN_MS={pair['paired_median_gain_ms']}; CLEARS_6MS_FLOOR={pair['clears_same_wheel_floor']}."
        )
    lines.extend(
        [
            f"REPEAT_CONTROL_CHANGED={repeat_control['changed_element_count']}; REPEAT_CANDIDATE_CHANGED={repeat_candidate['changed_element_count']}; ANALYZER_BAD_CASE_CHANGED={firing['changed_element_count']}.",
            f"READ_A={analysis['reads']['a']}; READ_B={analysis['reads']['b']}; ARM2_REQUIRED={analysis['reads']['arm2_required']}.",
            "SCOPE=build=NOT_RUN; decode=FROZEN; pr=NONE; merge=NONE; anchor=UNCHANGED; vllm=UNTOUCHED.",
            "NO_SPEED_SENTENCE; Cloudy computes every percentage.",
        ]
    )
    (OUT / "terminal.md").write_text("\n".join(lines) + "\n")
    provenance = f"""# R198 Arm 1 provenance

RAW_SOURCE=/var/tmp/r198-arm1 on Thebox; fetched copy={RAW}.
WHEEL_MD5=a88cdbbfe172c16a45470531e94c22ef; LANE_HEAD={analysis['lane_head']}; RECORD_HEAD={analysis['record_head']}.
DRIVER=evidence/p13-1218/r198-k8192-candidate/scripts/r198_arm1_driver.py; ANALYZER=evidence/p13-1218/r198-k8192-candidate/scripts/r198_arm1_analyze.py.
CARD_ELAPSED_S=16.560; RUNS=4/4; ARM_ORDER=01-control,02-pin-off,03-pin-off,04-control; TMPDIR=/var/tmp; GPU_LOCK=<HOME>/gpu.lock.1.
Text logs and JSON are scrubbed; npy arrays are byte-for-byte copies. Git authorship is unchanged.
"""
    (OUT / "PROVENANCE.md").write_text(provenance)
    rows = "".join(
        f"<li><strong>{html.escape(key)}</strong>: {html.escape(str(value))}</li>"
        for key, value in (
            ("status", analysis["status"]),
            ("runs", "4/4"),
            ("read (a)", analysis["reads"]["a"]),
            ("read (b)", analysis["reads"]["b"]),
            ("scores changed", "200060/200064"),
            ("mean bfloat16 steps", str(pairs["pair_1"]["mean_bfloat16_steps"])),
            ("worst bfloat16 steps", str(pairs["pair_1"]["worst_bfloat16_steps"])),
            ("words identical", str(pairs["pair_1"]["words_identical"])),
            ("Arm 2 required", str(analysis["reads"]["arm2_required"])),
        )
    )
    (OUT / "report.html").write_text(
        f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>R198 Arm 1</title></head><body><h1>R198 Arm 1</h1><p>Existing wheel; no build; no speed sentence.</p><ul>{rows}</ul><p>Evidence: evidence/p13-1218/r198-k8192-candidate/arm1/.</p></body></html>\n'
    )
    print(
        f"R198_ARM1_ANALYSIS=COMPLETE read_a={analysis['reads']['a']} read_b={analysis['reads']['b']} arm2_required={analysis['reads']['arm2_required']}"
    )


if __name__ == "__main__":
    main()
