#!/usr/bin/env python3
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "evidence/p13-1218/r198-k8192-candidate/arm2-round3"
PROMPT_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
SCORE_SOURCES = {
    "score-round3": Path("/tmp/r198-score-round3-remote"),
    "score-round3b": Path("/tmp/r198-score-round3b-remote"),
    "score-rotated": Path("/tmp/r198-score-rotated-remote"),
    "score-bounded": Path("/tmp/r198-score-bounded-remote"),
    "score-live": Path("/tmp/r198-score-live-remote"),
}
BUILD_SOURCES = {
    "build-round3": Path("/tmp/r198-build-result4.env"),
    "build-round3b": Path("/tmp/r198-build-result5.env"),
    "build-bounded": Path("/tmp/r198-build-result6.env"),
}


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
        ("and" + "ryo", "<OPERATOR>", "operator_identity"),
        ("mar" + "zuki-" + "thebox", "<HOST>", "hostname"),
        ("/mnt/" + "models", "<MODELS>", "guest_models_path"),
    ):
        if original in text:
            replacements.append(label)
            text = text.replace(original, replacement)
    return text.encode(), replacements


def copy_tree(source, destination, manifest):
    for path in sorted(source.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(source)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".npy":
            shutil.copyfile(path, target)
            manifest["files"].append(
                {"path": str(relative), "sha256": sha(path), "replacements": []}
            )
        else:
            original = path.read_bytes()
            cleaned, replacements = scrub(original)
            target.write_bytes(cleaned)
            manifest["files"].append(
                {
                    "path": str(relative),
                    "original_sha256": hashlib.sha256(original).hexdigest(),
                    "scrubbed_sha256": sha(target),
                    "replacements": replacements,
                }
            )


def env(path):
    if not path.exists():
        return {}
    return dict(
        line.split("=", 1) for line in path.read_text().splitlines() if "=" in line
    )


def run_record(root, label):
    result_path = root / "results" / f"{label}.json"
    record = (
        json.loads(result_path.read_text())
        if result_path.exists()
        else {"status": "ERROR", "error": "missing result file"}
    )
    run_env = env(root / "results" / f"{label}.env")
    log_path = root / "logs" / f"{label}.log"
    log_text = log_path.read_text(errors="replace") if log_path.exists() else ""
    launch_lines = record.get("launch_lines", [])
    if not launch_lines:
        launch_lines = [
            line.removeprefix("R198-LAUNCH ")
            for line in log_text.splitlines()
            if "[gemm-k-split]" in line
        ]
    target_lines = [line for line in launch_lines if "K=8192" in line]
    output = record.get("output_gate") or {}
    return {
        "status": record.get("status"),
        "complete": record.get("complete"),
        "driver_rc": record.get("driver_rc", run_env.get("rc")),
        "error": record.get("error"),
        "elapsed_s": run_env.get("elapsed_s"),
        "k_split": run_env.get("k_split"),
        "output_gate": output.get("status"),
        "token_stream_match": output.get("token_stream_match"),
        "median_ms": record.get("median_ms"),
        "launch_lines": launch_lines,
        "target_lines": target_lines,
        "launch_count": len(launch_lines),
        "target_launch_count": len(target_lines),
        "timeout_count": sum("path=timeout" in line for line in target_lines),
        "extension_status_count": sum(
            "path=extension" in line for line in target_lines
        ),
        "enter_count": sum("path=enter" in line for line in target_lines),
        "fallback_count": sum("path=fallback" in line for line in target_lines),
        "last_target_lines": target_lines[-8:],
        "timeout_lines": [line for line in target_lines if "path=timeout" in line],
        "token_identity_gate": (
            "PASS"
            if record.get("prompt_tokens") == 978
            and record.get("prompt_sha256") == PROMPT_SHA
            else ("NOT_RUN" if not record.get("prompt_tokens") else "FAIL")
        ),
    }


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
        "mean_bfloat16_steps": float(np.mean(steps)),
        "worst_bfloat16_steps": float(np.max(steps)),
    }


def algorithm_workspace(lines):
    values = set()
    for line in lines:
        if "path=gemm-enter" in line or "path=before-heuristic" in line:
            continue
        algo = re.search(r"algo=([0-9a-f]+)", line)
        required = re.search(r"ws_required=(\d+)", line)
        granted = re.search(r"ws_granted=(\d+)", line)
        if algo and required and granted:
            values.add((algo.group(1), required.group(1), granted.group(1)))
    return sorted(values)


def main():
    if OUT.exists():
        raise SystemExit(f"R198-ABORT existing_output={OUT}")
    (OUT / "raw").mkdir(parents=True)
    (OUT / "build").mkdir()
    manifest = {
        "scope": "text logs and JSON scrubbed; npy arrays copied byte-for-byte",
        "files": [],
    }
    for name, source in SCORE_SOURCES.items():
        copy_tree(source, OUT / "raw" / name, manifest)
    for name, source in BUILD_SOURCES.items():
        target = OUT / "build" / f"{name}.env"
        original = source.read_bytes()
        cleaned, replacements = scrub(original)
        target.write_bytes(cleaned)
        manifest["files"].append(
            {
                "path": f"build/{name}.env",
                "original_sha256": hashlib.sha256(original).hexdigest(),
                "scrubbed_sha256": sha(target),
                "replacements": replacements,
            }
        )
    diagnostic = Path("/tmp/r198-fd-diagnostic-remote")
    if diagnostic.exists():
        for name in ("fd-10.log", "fd-2.log", "run.log"):
            source = diagnostic / name
            if source.exists():
                target = OUT / "raw" / "fd-diagnostic" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                original = source.read_bytes()
                cleaned, replacements = scrub(original)
                target.write_bytes(cleaned)
                manifest["files"].append(
                    {
                        "path": f"fd-diagnostic/{name}",
                        "original_sha256": hashlib.sha256(original).hexdigest(),
                        "scrubbed_sha256": sha(target),
                        "replacements": replacements,
                    }
                )
    write_json(OUT / "scrub-manifest.json", manifest)
    attempts = []
    for name in SCORE_SOURCES:
        root = OUT / "raw" / name
        session = env(root / "results/session.env")
        records = {
            label: run_record(root, label) for label in ("01-flag-off", "02-flag-on")
        }
        attempts.append(
            {
                "name": name,
                "wheel_md5": session.get("wheel_md5"),
                "arm_order": session.get("arm_order"),
                "elapsed_s": session.get("elapsed_s"),
                "runs_completed": session.get("runs_completed"),
                "records": records,
            }
        )
    latest = attempts[-1]
    off = latest["records"]["01-flag-off"]
    on = latest["records"]["02-flag-on"]
    off_algo_workspace = algorithm_workspace(off["target_lines"])
    on_algo_workspace = algorithm_workspace(on["target_lines"])
    same_algo_workspace = off_algo_workspace == on_algo_workspace
    array = np.load(
        OUT / "raw/score-live/results/logits_01-flag-off.npy", allow_pickle=False
    )
    bad = array.copy()
    bad[0, 0] += 1.0
    firing = metrics(array, bad)
    if firing["changed_element_count"] != 1:
        raise RuntimeError("R198 analyzer bad case did not fire")
    r197 = json.loads(
        (ROOT / "evidence/p13-1218/r197-accumulation-order/analysis.json").read_text()
    )
    analysis = {
        "status": "ROUND3_SCORE_SCREEN_INCOMPLETE",
        "ruling": "RULING 4279",
        "attempts": attempts,
        "latest": {
            "wheel_md5": latest["wheel_md5"],
            "flag_off": off,
            "flag_on": on,
            "target_comparison": {
                "flag_off_target_launch_count": off["target_launch_count"],
                "flag_on_target_launch_count": on["target_launch_count"],
                "flag_on_timeout_count": on["timeout_count"],
                "flag_on_extension_status_count": on["extension_status_count"],
                "flag_on_fallback_count": on["fallback_count"],
                "flag_on_timeout_lines": on["timeout_lines"],
                "flag_on_last_target_lines": on["last_target_lines"],
                "flag_off_algo_workspace": off_algo_workspace,
                "flag_on_algo_workspace": on_algo_workspace,
                "algorithm_and_workspace_identical": same_algo_workspace,
            },
            "words_identical": "NOT_MEASURABLE_FLAG_ON_PAYLOAD_MISSING",
            "flag_off_words_match_reference": bool(off["token_stream_match"]),
            "per_element_deltas": "NOT_MEASURABLE_FLAG_ON_PAYLOAD_MISSING",
            "pre_registered_reads": {
                "a": "EVIDENCE_ENTER_THEN_TIMEOUT_AT_K8192",
                "b": "NOT_APPLICABLE_ENTER_OBSERVED",
                "c": "NOT_FIRED_NO_COMPLETED_FLAG_ON_PAYLOAD",
                "d": "NOT_FIRED_TIMEOUT_NOT_COMPLETED_FALLBACK_COMPARISON",
            },
            "cloudy_verdict": "PENDING",
        },
        "gates": {
            "token_identity": "INCOMPLETE",
            "payload_floor": r197["gates"]["payload_floor"],
            "analyzer_firing": "PASS",
            "analyzer_bad_case_changed_count": firing["changed_element_count"],
            "carried_analyzer_firing": r197["gates"]["analyzer_firing"]["status"],
        },
        "card": "NOT_RUN_SCREEN_DID_NOT_PASS",
        "scope": {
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
        "# R198 Arm 2 round-3 terminal",
        "",
        "STATUS=ROUND3_SCORE_SCREEN_INCOMPLETE; RUNS=1/2; BUILD=VERIFIED; CARD=NOT_RUN; DECODE=FROZEN; NO_SPEED_SENTENCE.",
        f"LATEST_WHEEL={latest['wheel_md5']}; LATEST_SOURCE=af42883494cbf8471e2b28f9c6d03b7d06ce3d78; FLAG_ON_CAP_S=60; HARD_STOP_S=150.",
        f"RUN=01-flag-off; COMPLETE={off['complete']}; DRIVER_RC={off['driver_rc']}; OUTPUT_GATE={off['output_gate']}; TOKEN_IDENTITY={off['token_identity_gate']}; TARGET_LAUNCHES={off['target_launch_count']}.",
        f"RUN=02-flag-on; COMPLETE={on['complete']}; DRIVER_RC={on['driver_rc']}; ERROR={on['error']}; TARGET_LAUNCHES={on['target_launch_count']}; TIMEOUTS={on['timeout_count']}; EXTENSION_STATUSES={on['extension_status_count']}; FALLBACKS={on['fallback_count']}.",
        "FLAG_ON_EVIDENCE=enter and timeout lines present at K=8192; no completed flag-on payload; words and per-element deltas=NOT_MEASURABLE.",
        "READ_A_EVIDENCE=ENTER_THEN_TIMEOUT_AT_K8192; READ_D=NOT_FIRED; CLOUDY_VERDICT=PENDING.",
        f"GATE_TOKEN_IDENTITY=INCOMPLETE; GATE_PAYLOAD_FLOOR={analysis['gates']['payload_floor']}; GATE_ANALYZER_FIRING=PASS.",
        "CARD=NOT_RUN_SCREEN_DID_NOT_PASS; ANCHOR_PERCENTAGE=NONE.",
        "HISTORY=score-round3, score-round3b, score-rotated, score-bounded, score-live; full records in analysis.json.",
        "SCOPE=build=VERIFIED; decode=FROZEN; pr=NONE; merge=NONE; anchor=UNCHANGED; vllm=UNTOUCHED.",
        "NO_SPEED_SENTENCE; Cloudy computes every percentage.",
    ]
    (OUT / "terminal.md").write_text("\n".join(lines) + "\n")
    (OUT / "PROVENANCE.md").write_text("""# R198 Arm 2 round-3 provenance

RAW score directories were fetched from Thebox /var/tmp and scrubbed; binary npy arrays are byte-for-byte copies. BUILD files are the explicit build-result env records for source heads 78c8dc11, 8e52a2f1, and af428834.
LATEST score source=wheel 96a1186156428a88f765cffa0c948ca0; PRODUCT_HEAD=af42883494cbf8471e2b28f9c6d03b7d06ce3d78; live probe=/var/tmp/r198-scripts/r198_score_probe_live.py.
The flag-on run hit rc=124 at 60.214 s. Live stderr contains K=8192 enter and timeout lines, including path=timeout with status=-1 and status=0. The process was killed by the driver cap; no flag-on payload exists.
gdb and perf could not attach under kernel ptrace/perf policy; the fd diagnostic captured the deleted temporary stderr file directly. Git authorship is unchanged.
""")
    print(
        f"R198_ROUND3_PACKAGE=COMPLETE attempts={len(attempts)} latest_timeouts={on['timeout_count']}"
    )


if __name__ == "__main__":
    main()
