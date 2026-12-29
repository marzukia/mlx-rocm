#!/usr/bin/env python3
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "evidence/p13-1218/r198-k8192-candidate/arm2-score-screen"
RAW = Path(os.environ.get("R198_SCORE_RAW", "/tmp/r198-score-remote"))
PROMPT_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"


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


def metrics(control, candidate):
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
        "mean_bfloat16_steps": float(np.mean(steps)),
        "worst_bfloat16_steps": float(np.max(steps)),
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
            scrub_manifest["files"].append(
                {"path": str(relative), "sha256": sha(source), "replacements": []}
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
    records = {}
    for label in ("01-flag-off", "02-flag-on"):
        result_path = OUT / "raw/results" / f"{label}.json"
        record = (
            json.loads(result_path.read_text())
            if result_path.exists()
            else {"status": "ERROR", "error": "missing result file"}
        )
        env_path = OUT / "raw/results" / f"{label}.env"
        env = (
            dict(
                line.split("=", 1)
                for line in env_path.read_text().splitlines()
                if "=" in line
            )
            if env_path.exists()
            else {}
        )
        log_path = OUT / "raw/logs" / f"{label}.log"
        log_text = log_path.read_text(errors="replace") if log_path.exists() else ""
        launch_lines = record.get("launch_lines", [])
        if not launch_lines:
            launch_lines = [
                line.removeprefix("R198-LAUNCH ")
                for line in log_text.splitlines()
                if "[gemm-k-split]" in line
            ]
        required = (
            "env=",
            "requested=",
            "path=",
            "algo=",
            "ws_required=",
            "ws_granted=",
        )
        records[label] = {
            "status": record.get("status"),
            "complete": record.get("complete"),
            "driver_rc": record.get("driver_rc"),
            "error": record.get("error"),
            "run_env": env,
            "output_gate": record.get("output_gate"),
            "prompt_tokens": record.get("prompt_tokens"),
            "prompt_sha256": record.get("prompt_sha256"),
            "median_ms": record.get("median_ms"),
            "launch_lines": launch_lines,
            "launch_print_gate": (
                "PASS"
                if any(
                    all(field in line for field in required) for line in launch_lines
                )
                else "FAIL"
            ),
            "token_identity_gate": (
                "PASS"
                if record.get("prompt_tokens") == 978
                and record.get("prompt_sha256") == PROMPT_SHA
                else ("NOT_RUN" if not record.get("prompt_tokens") else "FAIL")
            ),
        }
    array = np.load(OUT / "raw/results/logits_01-flag-off.npy", allow_pickle=False)
    bad = array.copy()
    bad[0, 0] += 1.0
    firing = metrics(array, bad)
    if firing["changed_element_count"] != 1:
        raise RuntimeError("R198 analyzer bad case did not fire")
    r197 = json.loads(
        (ROOT / "evidence/p13-1218/r197-accumulation-order/analysis.json").read_text()
    )
    off = records["01-flag-off"]
    on = records["02-flag-on"]
    analysis = {
        "status": "SCORE_SCREEN_INCOMPLETE",
        "ruling": "RULING 4278",
        "runs_completed": 1,
        "runs_requested": 2,
        "wheel_md5": "580f4f22adc7f4ba0b07ee2f1421de08",
        "records": records,
        "words_identical": "NOT_MEASURABLE_FLAG_ON_PAYLOAD_MISSING",
        "flag_off_words_match_reference": bool(
            off.get("output_gate", {}).get("token_stream_match")
        ),
        "per_element_deltas": "NOT_MEASURABLE_FLAG_ON_PAYLOAD_MISSING",
        "pre_registered_reads": {
            "identical_algorithm_and_workspace": "NOT_EVALUABLE_FLAG_ON_NO_LAUNCH_PRINT",
            "extension_path": "FLAG_OFF_FALLBACK; FLAG_ON_NO_PRINT_TIMEOUT",
            "read_d_built_negative": "NOT_EVALUABLE",
        },
        "launch_print_gate": "FAIL",
        "gates": {
            "token_identity": "INCOMPLETE",
            "payload_floor": r197["gates"]["payload_floor"],
            "analyzer_firing": "PASS",
            "analyzer_bad_case_changed_count": firing["changed_element_count"],
            "carried_analyzer_firing": r197["gates"]["analyzer_firing"]["status"],
        },
        "card": "NOT_RUN_SCREEN_DID_NOT_PASS",
        "scope": {
            "score_screen_elapsed_s": 119.439,
            "build": "VERIFIED",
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
        "# R198 Arm 2 score-screen terminal",
        "",
        "STATUS=SCORE_SCREEN_INCOMPLETE; RUNS=1/2; BUILD=VERIFIED; CARD=NOT_RUN; DECODE=FROZEN; NO_SPEED_SENTENCE.",
        "WHEEL=580f4f22adc7f4ba0b07ee2f1421de08; SCORE_SCREEN_ELAPSED_S=119.439.",
        f"RUN=01-flag-off; COMPLETE={off['complete']}; DRIVER_RC={off['driver_rc']}; OUTPUT_GATE={off['output_gate']['status']}; TOKEN_IDENTITY={off['token_identity_gate']}; MEDIAN_MS={off['median_ms']}; LAUNCH_PRINT_GATE={off['launch_print_gate']}.",
        f"RUN=02-flag-on; COMPLETE={on['complete']}; DRIVER_RC={on['driver_rc']}; ERROR={on['error']}; LAUNCH_PRINT_GATE={on['launch_print_gate']}; K_SPLIT={on['run_env'].get('k_split', '4')}.",
        "FLAG_ON_TIMEOUT=115.209s; NO_FLAG_ON_PAYLOAD; WORDS_IDENTICAL=NOT_MEASURABLE; PER_ELEMENT_DELTAS=NOT_MEASURABLE.",
        "PRE_REGISTERED_READ_D=NOT_EVALUABLE; EXTENSION_PATH=FLAG_OFF_FALLBACK; FLAG_ON_NO_PRINT_TIMEOUT.",
        f"GATE_TOKEN_IDENTITY=INCOMPLETE; GATE_PAYLOAD_FLOOR={analysis['gates']['payload_floor']}; GATE_ANALYZER_FIRING=PASS.",
        "CARD=NOT_RUN_SCREEN_DID_NOT_PASS; ANCHOR_PERCENTAGE=NONE.",
        "SCOPE=build=VERIFIED; decode=FROZEN; pr=NONE; merge=NONE; anchor=UNCHANGED; vllm=UNTOUCHED.",
        "NO_SPEED_SENTENCE; Cloudy computes every percentage.",
    ]
    (OUT / "terminal.md").write_text("\n".join(lines) + "\n")
    (OUT / "PROVENANCE.md").write_text("""# R198 Arm 2 score-screen provenance

RAW_SOURCE=/var/tmp/r198-score on Thebox; fetched copy=/tmp/r198-score-remote.
WHEEL_MD5=580f4f22adc7f4ba0b07ee2f1421de08; LANE_HEAD=b940e2ea85cceed8356989cf26846bd9f805df58; RECORD_HEAD=ec7a3df7835a29e1fb41c16e85647d526147af8a.
DRIVER=evidence/p13-1218/r198-k8192-candidate/scripts/r198_score_driver.py; PROBE=evidence/p13-1218/r198-k8192-candidate/scripts/r198_score_probe.py; ANALYZER=evidence/p13-1218/r198-k8192-candidate/scripts/r198_score_analyze.py.
The flag-off run completed in 4.070 s; flag-on hit the driver cap at 115.209 s with rc=124. Text logs and JSON are scrubbed; npy arrays are byte-for-byte copies. Git authorship is unchanged.
""")
    print(
        f"R198_SCORE_ANALYSIS=COMPLETE status={analysis['status']} launch_print_gate={analysis['launch_print_gate']}"
    )


if __name__ == "__main__":
    main()
