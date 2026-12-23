#!/usr/bin/env python3
"""R224 two-run diagnostic driver; no rebuild and no speed claim."""

import csv
import fcntl
import json
import os
import re
import subprocess
import time
from pathlib import Path

AHOME = Path(os.environ.get("AHOME", "/home/" + "and" + "ryo"))
REPO = Path(os.environ.get("R223_REPO", "/var/tmp/r223-lane"))
ROOT = Path(os.environ.get("R223_RUN_ROOT", "/var/tmp/r224-runs"))
PY = AHOME / ".venvs/mlx-rocm-p13/bin/python"
PROFILER = AHOME / "r94-rocm/core-7.14/bin/rocprofv3"
PROBE = REPO / "evidence/p13-1218/r87-attempt1/r70_probe.py"
MODEL = AHOME / "models/Phi-4-mini-instruct-q8full"
WHEEL = os.environ.get("R223_WHEEL_MD5", "ed48865eed411d0577653b0c938ad3f1")
HEAD = os.environ.get("R223_SOURCE_HEAD", "9bcd79309c8541fdd4470a69b4ad29e56f9c9ad7")
EXPECTED_TOKENS = [976, 88835, 540, 52186, 382, 261, 9800, 3675]
EXPECTED_STREAM = "adc48af7fc0a03dc"
EXPECTED_LOGITS = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
CARD_LIMIT_S = 30.0
START = time.monotonic()


def log(message):
    print(message, flush=True)


def remaining():
    return max(0.0, CARD_LIMIT_S - (time.monotonic() - START))


def trace_counts(trace_root):
    counts = {name: 0 for name in ("copy_g_byval", "copy_gg_byval", "copy_s", "slice_update_op_kernel")}
    for path in trace_root.rglob("*_kernel_trace.csv"):
        with path.open(errors="replace", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("Kind") != "KERNEL_DISPATCH":
                    continue
                name = row.get("Kernel_Name") or ""
                for family in counts:
                    if family in name:
                        counts[family] += 1
    counts["general_copies"] = counts["copy_g_byval"] + counts["copy_gg_byval"]
    return counts


def histogram(log_path):
    match = re.search(r"=== MLX_COUNT_COPIES: (\d+) general copies", log_path.read_text(errors="replace"))
    return int(match.group(1)) if match else None


def invoke(label, candidate, instrument):
    if remaining() <= 0:
        raise RuntimeError("CARD_HARD_STOP")
    out = ROOT / label
    trace = ROOT / f"{label}-trace"
    log_path = ROOT / f"{label}.log"
    out.mkdir(parents=True, exist_ok=True)
    trace.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("MLX_ROCM_") or key.startswith("MLX_HIPBLASLT_"):
            env.pop(key, None)
    for key in ("FA_PROFILE", "R216_INSTRUMENT", "MLX_ROCM_DEQUANT_F32_PIN", "MLX_COUNT_COPIES"):
        env.pop(key, None)
    env.update({
        "HOME": str(AHOME), "TMPDIR": "/var/tmp", "XDG_CACHE_HOME": "/var/tmp/cache",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "ROCR_VISIBLE_DEVICES": "0",
        "PYTHONPATH": f"{REPO}/python:{AHOME}/.venvs/mlx-rocm-p13/lib/python3.14/site-packages",
        "R70_REPO": str(REPO), "R70_EXPECTED_SO_MD5": WHEEL,
        "R70_BINARY_SOURCE": f"R224_{label}", "R70_REPS": "5", "R70_OUTPUT_GATE": "1",
        "MLX_ROCM_QMM_PATH_TRACE": "1",
    })
    if candidate:
        env["MLX_ROCM_LAYOUT_FUSED_STAGING"] = "1"
    if instrument:
        env["MLX_COUNT_COPIES"] = "1"
    command = [str(PY), str(PROBE), "phi4-mini", str(MODEL), str(out), "unprofiled"]
    if candidate:
        command = [str(PROFILER), "--kernel-trace", "-d", str(trace), "-f", "csv", "--", *command]
    else:
        command = [str(PROFILER), "--kernel-trace", "-d", str(trace), "-f", "csv", "--", *command]
    log(f"[r224-start] label={label} candidate={int(candidate)} instrument={int(instrument)} timeout_s={remaining():.3f} wheel_md5={WHEEL}")
    started = time.monotonic()
    with log_path.open("w") as handle:
        try:
            result = subprocess.run(command, cwd=REPO, env=env, stdout=handle, stderr=subprocess.STDOUT, timeout=remaining())
            rc = result.returncode
        except subprocess.TimeoutExpired:
            rc = 124
    elapsed = time.monotonic() - started
    result_path = out / "phi4-mini-unprofiled.json"
    data = json.loads(result_path.read_text()) if result_path.exists() else {"complete": False}
    gate = data.get("output_gate", {})
    data.update({
        "label": label, "candidate": int(candidate), "instrument": int(instrument),
        "wheel_md5": WHEEL, "source_head": HEAD, "driver_rc": rc, "rc": rc, "elapsed_s": elapsed,
        "run_form": data.get("job_form"), "trace_counts": trace_counts(trace),
        "histogram_general_copies": histogram(log_path),
        "dequant_route": "[qmm-path] PREFILL-SELECT" in log_path.read_text(errors="replace") and "-> DEQUANT" in log_path.read_text(errors="replace"),
    })
    result_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    record = {
        "label": label, "candidate": int(candidate), "instrument": int(instrument), "rc": rc,
        "elapsed_s": elapsed, "complete": data.get("complete"), "run_form": data.get("job_form"),
        "generated_token_ids": gate.get("generated_token_ids"), "stream_sha": gate.get("stream_sha"),
        "logits_sha256": gate.get("logits_sha256"), "wheel_md5": WHEEL, "source_head": HEAD,
        "trace_counts": data["trace_counts"], "histogram_general_copies": data["histogram_general_copies"],
        "dequant_route": data["dequant_route"],
    }
    log(f"[r224-run] {json.dumps(record, sort_keys=True)}")
    if rc != 0 or not data.get("complete"):
        raise RuntimeError(f"RUN_INCOMPLETE label={label} rc={rc}")
    return record


def clean(record):
    return (
        record["run_form"] == "identity_run_gen_tokens_1"
        and record["generated_token_ids"] == EXPECTED_TOKENS
        and record["stream_sha"] == EXPECTED_STREAM
        and record["logits_sha256"] == EXPECTED_LOGITS
    )


def main():
    if ROOT.exists():
        raise RuntimeError(f"prior output present: {ROOT}")
    for path in (PY, PROFILER, PROBE, MODEL, REPO / "python/mlx/lib/libmlx.so"):
        if not path.exists():
            raise RuntimeError(f"missing={path}")
    ROOT.mkdir(parents=True)
    lock = (AHOME / "gpu.lock.1").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("GPU_LOCK")
    lock.write("r224-two-diagnostic-runs\n")
    lock.flush()
    runs = []
    try:
        candidate = invoke("r224-candidate", True, False)
        control = invoke("r224-control", False, True)
        runs = [candidate, control]
        candidate_clean = clean(candidate)
        control_clean = clean(control)
        candidate_general = candidate["trace_counts"]["general_copies"]
        control_general = control["trace_counts"]["general_copies"]
        fold_firing = candidate_clean and candidate_general < control_general
        if not candidate_clean:
            read = "FOLD_BROKE_GENERATION_WITH_COUNTER_OFF"
        elif not control_clean:
            read = "INSTRUMENT_STORY"
        elif fold_firing:
            read = "FOLD_PLUS_COUNTER"
        else:
            read = "UNBUILT_IDEA_CLOSED"
        result = {
            "status": "COMPLETE", "read": read, "fork": "CONTINUE" if fold_firing else "UNBUILT_IDEA_CLOSED",
            "candidate_clean": candidate_clean, "control_clean": control_clean,
            "fold_firing": fold_firing, "runs": runs,
            "candidate_general_trace_launches": candidate_general,
            "control_general_trace_launches": control_general,
            "elapsed_s": time.monotonic() - START, "card_limit_s": CARD_LIMIT_S,
            "speed_claim": "NONE_DIAGNOSTIC", "decode": "FROZEN", "pr": "UNCHANGED",
            "anchor": "UNCHANGED", "vllm": "UNTOUCHED",
        }
        (ROOT / "analysis.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        log(f"[r224-result] {json.dumps({k: result[k] for k in ('status', 'read', 'fork', 'candidate_clean', 'control_clean', 'fold_firing', 'candidate_general_trace_launches', 'control_general_trace_launches', 'elapsed_s')}, sort_keys=True)}")
        return 0
    except Exception as exc:
        result = {"status": "GATE_FAIL", "error": str(exc), "runs": runs, "elapsed_s": time.monotonic() - START}
        (ROOT / "analysis.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        log(f"[r224-gate-fail] {json.dumps(result, sort_keys=True)}")
        return 1
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
