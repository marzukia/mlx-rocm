#!/usr/bin/env python3
"""R228 launch-bound build gates with separate graded control and candidate wheels."""

import csv
import hashlib
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

AHOME = Path(os.environ.get("AHOME", "/home/" + "and" + "ryo"))
REPO = Path(os.environ.get("R228_REPO", "/var/tmp/r228-lane"))
ROOT = Path(os.environ.get("R228_RUN_ROOT", "/var/tmp/r228-runs"))
CONTROL_REPO = Path(os.environ.get("R228_CONTROL_REPO", str(AHOME / "r72-pr-control-20261222")))
CONTROL_PYROOT = Path(os.environ.get("R228_CONTROL_PYROOT", str(AHOME / "r72-pr-target-20261221")))
PY = AHOME / ".venvs/mlx-rocm-p13/bin/python"
PROBE = REPO / "evidence/p13-1218/r87-attempt1/r70_probe.py"
PROFILER = AHOME / "r94-rocm/core-7.14/bin/rocprofv3"
MODEL = AHOME / "models/Phi-4-mini-instruct-q8full"
REF = Path("/var/tmp/r184a-lane/evidence/p13-1218/r179-20261222/reference/graded-phi4-unprofiled.json")
CONTROL_LIB = CONTROL_PYROOT / "mlx/lib/libmlx.so"
CANDIDATE_LIB = REPO / "python/mlx/lib/libmlx.so"
CONTROL_WHEEL = "637ff91e27b1ed966bec41335bd6e674"
CONTROL_HEAD = "ff7bb2589018cc079e375d65d5d44e89dc19fffc"
WHEEL = os.environ.get("R228_WHEEL_MD5", "")
HEAD = os.environ.get("R228_SOURCE_HEAD", "")
EXPECTED_TOKENS = [976, 88835, 540, 52186, 382, 261, 9800, 3675]
EXPECTED_STREAM = "adc48af7fc0a03dc"
EXPECTED_LOGITS = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
EPOCH_OFFSET = 1796278342890111012
CARD_LIMIT_S = 150.0
START = time.monotonic()


def log(message):
    print(message, flush=True)


def remaining():
    return max(0.0, CARD_LIMIT_S - (time.monotonic() - START))


def md5_file(path):
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def result_digest(data):
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def flag_value(lines, data):
    if data.get("flag_value_actual") is not None:
        return data["flag_value_actual"]
    for line in lines:
        if "R70-FLAG " in line:
            try:
                return json.loads(line.split("R70-FLAG ", 1)[1]).get("value", "ABSENT")
            except json.JSONDecodeError:
                pass
    return "ABSENT"


def attention_class(data, trace_files):
    if not trace_files:
        return {"status": "NOT_RUN", "reason": "no CSV"}
    rows = []
    for path in trace_files:
        with Path(path).open(errors="replace", newline="") as handle:
            rows.extend(row for row in csv.DictReader(handle) if row.get("Kind") == "KERNEL_DISPATCH")
    selected_records = []
    selected_rows = []
    for record in data.get("reps", []):
        if record.get("cold") or record.get("error"):
            continue
        if not all(isinstance(record.get(key), int) for key in ("start_ns", "end_ns")):
            continue
        start = record["start_ns"] - (EPOCH_OFFSET if record["start_ns"] > 10**18 else 0)
        end = record["end_ns"] - (EPOCH_OFFSET if record["end_ns"] > 10**18 else 0)
        selected = [row for row in rows if start <= int(row["Start_Timestamp"]) <= end and "kernel_sdpa_flash_wmma" in (row.get("Kernel_Name") or "")]
        if selected:
            selected_records.append(record)
            selected_rows.extend(selected)
    if not selected_records:
        return {"status": "NOT_RUN", "reason": "no steady attention rows"}
    durations = [(int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6 for row in selected_rows]
    count = len(selected_records)
    return {
        "status": "OK", "method": "HARNESS_STEADY_REP_SUM", "n_steady_records": count,
        "gpu_ms_per_pass": sum(durations) / count, "launches_per_pass": len(selected_rows) / count,
        "population": "non-cold, non-error probe records; output-gate rows outside record windows excluded",
    }


def invoke(label, arm, round_number=None, reps=1, profile=True):
    if remaining() <= 0:
        raise RuntimeError("CARD_HARD_STOP")
    candidate = arm == "candidate"
    repo = REPO if candidate else CONTROL_REPO
    pyroot = REPO / "python" if candidate else CONTROL_PYROOT
    wheel = WHEEL if candidate else CONTROL_WHEEL
    head = HEAD if candidate else CONTROL_HEAD
    lib = CANDIDATE_LIB if candidate else CONTROL_LIB
    out = ROOT / label
    trace = ROOT / f"{label}-trace"
    log_path = ROOT / f"{label}.log"
    out.mkdir(parents=True, exist_ok=True)
    if profile:
        trace.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("MLX_ROCM_") or key.startswith("MLX_HIPBLASLT_"):
            env.pop(key, None)
    for key in ("FA_PROFILE", "R216_INSTRUMENT", "MLX_COUNT_COPIES"):
        env.pop(key, None)
    env.update({
        "HOME": str(AHOME), "TMPDIR": "/var/tmp", "XDG_CACHE_HOME": "/var/tmp/cache",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "ROCR_VISIBLE_DEVICES": "0",
        "PYTHONPATH": f"{pyroot}:{AHOME}/.venvs/mlx-rocm-p13/lib/python3.14/site-packages",
        "R70_REPO": str(repo), "R70_EXPECTED_SO_MD5": wheel,
        "R70_BINARY_SOURCE": f"R228_{label}", "R70_REPS": str(reps), "R70_OUTPUT_GATE": "1",
        "R70_REQUIRE_RESIDENCY": "0", "MLX_ROCM_QMM_PATH_TRACE": "1",
        "MLX_ROCM_LAYOUT_FUSED_STAGING": "1",
    })
    command = [str(PY), str(PROBE), "phi4-mini", str(MODEL), str(out), "unprofiled"]
    if profile:
        command = [str(PROFILER), "--kernel-trace", "-d", str(trace), "-f", "csv", "--", *command]
    log(f"[r228-start] label={label} arm={arm} round={round_number} reps={reps} profile={int(profile)} timeout_s={remaining():.3f} wheel_md5={wheel}")
    started = time.monotonic()
    with log_path.open("w") as handle:
        try:
            result = subprocess.run(command, cwd=repo, env=env, stdout=handle, stderr=subprocess.STDOUT, timeout=remaining())
            rc = result.returncode
        except subprocess.TimeoutExpired:
            rc = 124
    elapsed = time.monotonic() - started
    result_path = out / "phi4-mini-unprofiled.json"
    data = json.loads(result_path.read_text()) if result_path.exists() else {"complete": False}
    gate = data.get("output_gate", {})
    text = log_path.read_text(errors="replace")
    layout_lines = [line for line in text.splitlines() if "[wmma-layout]" in line]
    flag_lines = [line for line in text.splitlines() if "R70-FLAG" in line]
    trace_files = sorted(str(path) for path in trace.rglob("*_kernel_trace.csv")) if profile else []
    median_ms = data.get("steady", {}).get("median_ms")
    if median_ms is None:
        median_ms = "NOT_RUN"
    data.update({
        "label": label, "arm": arm, "candidate": int(candidate), "round": round_number,
        "wheel_md5": wheel, "source_head": head, "library_md5": md5_file(lib),
        "driver_rc": rc, "rc": rc, "elapsed_s": elapsed, "run_form": data.get("job_form"),
        "generated_token_ids": gate.get("generated_token_ids"), "stream_sha": gate.get("stream_sha"),
        "logits_sha256": gate.get("logits_sha256"), "median_ms": median_ms,
        "flag_value_actual": flag_value(flag_lines, data), "layout_lines": layout_lines,
        "flag_lines": flag_lines, "trace_files": trace_files,
        "attention_class": attention_class(data, trace_files) if profile else {"status": "NOT_RUN", "reason": "unprofiled"},
        "dequant_route": "[qmm-path] PREFILL-SELECT" in text and "-> DEQUANT" in text,
    })
    data["result_sha256"] = result_digest(data)
    result_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    record = {key: data.get(key) for key in (
        "label", "arm", "candidate", "round", "rc", "elapsed_s", "complete", "run_form",
        "generated_token_ids", "stream_sha", "logits_sha256", "median_ms", "wheel_md5", "source_head",
        "library_md5", "result_sha256", "flag_value_actual", "layout_lines", "flag_lines", "trace_files",
        "attention_class", "dequant_route")}
    log(f"[r228-run] {json.dumps(record, sort_keys=True)}")
    if rc != 0 or not data.get("complete"):
        raise RuntimeError(f"RUN_INCOMPLETE label={label} rc={rc}")
    return record


def clean(record):
    return (record["run_form"] == "identity_run_gen_tokens_1" and
            record["generated_token_ids"] == EXPECTED_TOKENS and
            record["stream_sha"] == EXPECTED_STREAM and
            record["logits_sha256"] == EXPECTED_LOGITS)


def presence(record):
    checks = {
        "local_share_32768": any("dynamic_smem=32768" in line and "local_shared_bytes=32768" in line for line in record["layout_lines"]),
        "block_size_128": any("block_size=128" in line for line in record["layout_lines"]),
        "declared_bound_128": any("declared_bound=128" in line for line in record["layout_lines"]),
        "flag_actual_1": record["flag_value_actual"] == "1" and any('"value": "1"' in line for line in record["flag_lines"]),
    }
    if not all(checks.values()):
        raise RuntimeError("PRESENCE " + json.dumps(checks, sort_keys=True))
    return checks


def reconcile(record):
    reference = json.loads(REF.read_text())["output_gate"]
    checks = {
        "run_form": record["run_form"] == "identity_run_gen_tokens_1",
        "wheel": record["wheel_md5"] == WHEEL and record["library_md5"] == WHEEL,
        "source": record["source_head"] == HEAD,
        "token_stream": record["generated_token_ids"] == reference.get("generated_token_ids") and record["stream_sha"] == reference.get("stream_sha"),
        "logits": record["logits_sha256"] == reference.get("logits_sha256"),
    }
    if not all(checks.values()):
        raise RuntimeError("RECONCILIATION " + json.dumps(checks, sort_keys=True))


def combine_attention(records):
    if not records or any(record["attention_class"].get("status") != "OK" for record in records):
        return {"status": "NOT_RUN", "reason": "missing profiled attention class"}
    count = sum(record["attention_class"]["n_steady_records"] for record in records)
    return {
        "status": "OK", "method": "HARNESS_STEADY_REP_SUM_COMBINED", "n_steady_records": count,
        "gpu_ms_per_pass": sum(record["attention_class"]["gpu_ms_per_pass"] * record["attention_class"]["n_steady_records"] for record in records) / count,
        "launches_per_pass": sum(record["attention_class"]["launches_per_pass"] * record["attention_class"]["n_steady_records"] for record in records) / count,
        "population": "two rotated rounds; non-cold, non-error records; output-gate rows outside record windows excluded",
    }


def main():
    if ROOT.exists():
        raise RuntimeError(f"prior output present: {ROOT}")
    if not WHEEL or not HEAD:
        raise RuntimeError("R228_WHEEL_MD5 and R228_SOURCE_HEAD are required")
    for path in (PY, PROBE, PROFILER, MODEL, REF, CONTROL_LIB, CANDIDATE_LIB):
        if not path.exists():
            raise RuntimeError(f"missing={path}")
    if md5_file(CONTROL_LIB) != CONTROL_WHEEL:
        raise RuntimeError("CONTROL_WHEEL_MISMATCH")
    if md5_file(CANDIDATE_LIB) != WHEEL:
        raise RuntimeError("CANDIDATE_WHEEL_MISMATCH")
    for repo, expected in ((REPO, HEAD), (CONTROL_REPO, CONTROL_HEAD)):
        actual = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        if actual != expected:
            raise RuntimeError(f"SOURCE_HEAD_MISMATCH repo={repo} actual={actual}")
        if subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip():
            raise RuntimeError(f"SOURCE_WORKTREE_NOT_CLEAN repo={repo}")
    ROOT.mkdir(parents=True)
    lock = (AHOME / "gpu.lock.1").open("a")
    try:
        import fcntl
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("GPU_LOCK")
        lock.write("r228-launch-bound-gates\n")
        lock.flush()
        runs, rounds = [], []
        try:
            screen = invoke("presence-reconcile", "candidate", reps=1, profile=True)
            runs.append(screen)
            presence(screen)
            reconcile(screen)
            if not clean(screen):
                raise RuntimeError("IDENTITY presence-reconcile")
            for round_number, specs in ((1, (("r1-control", "control"), ("r1-candidate", "candidate"))),
                                        (2, (("r2-candidate", "candidate"), ("r2-control", "control")))):
                pair = [invoke(label, arm, round_number, reps=5, profile=False) for label, arm in specs]
                for record in pair:
                    runs.append(record)
                    if not clean(record):
                        raise RuntimeError(f"OUTPUT_MOVE label={record['label']}")
                control = next(item for item in pair if item["arm"] == "control")
                candidate = next(item for item in pair if item["arm"] == "candidate")
                if not isinstance(control["median_ms"], (int, float)) or not isinstance(candidate["median_ms"], (int, float)):
                    raise RuntimeError(f"WALL_NOT_RUN round={round_number}")
                saving = control["median_ms"] - candidate["median_ms"]
                rounds.append({"round": round_number, "control": control, "candidate": candidate,
                               "paired_wall_saving_ms": saving})
                log(f"[r228-round] {json.dumps(rounds[-1], sort_keys=True)}")
            control_records = [run for run in runs if run["arm"] == "control" and run["round"] is not None]
            candidate_records = [run for run in runs if run["arm"] == "candidate" and run["round"] is not None]
            control_attention = combine_attention(control_records)
            candidate_attention = combine_attention(candidate_records)
            attention_saving = None
            if control_attention["status"] == "OK" and candidate_attention["status"] == "OK":
                attention_saving = control_attention["gpu_ms_per_pass"] - candidate_attention["gpu_ms_per_pass"]
                if attention_saving < 0:
                    raise RuntimeError(f"ATTENTION_REGRESSION saving_ms={attention_saving}")
                if candidate_attention["gpu_ms_per_pass"] <= 33.906646888888886:
                    board = "GRADED_SEVEN_FACE_RERUN"
                elif attention_saving >= 4.6:
                    board = "REAL_BUT_SHORT_STACKED_WITH_ACCURACY_TRADE"
                else:
                    board = "BRANCH_ITEM"
            else:
                board = "NOT_RUN"
            result = {
                "status": "COMPLETE" if board != "NOT_RUN" else "GATE_FAIL",
                "error": None if board != "NOT_RUN" else "ATTENTION_CLASS_NOT_RUN",
                "instrument": "OFF", "runs": runs, "rounds": rounds,
                "control_attention_class": control_attention, "candidate_attention_class": candidate_attention,
                "attention_saving_ms_per_pass": attention_saving, "board_action": board,
                "denominator_label": "HARNESS_POPULATION_NOT_GRADED_BOARD", "graded_percentage": "NOT_RUN",
                "wall_status": "COMPLETE", "elapsed_s": time.monotonic() - START, "card_limit_s": CARD_LIMIT_S,
                "decode": "FROZEN", "pr": "UNCHANGED", "anchor": "UNCHANGED", "vllm": "UNTOUCHED",
            }
            (ROOT / "analysis.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
            log(f"[r228-result] {json.dumps({k: result[k] for k in ('status', 'error', 'attention_saving_ms_per_pass', 'board_action', 'elapsed_s')}, sort_keys=True)}")
            return 0 if board != "NOT_RUN" else 1
        except Exception as exc:
            result = {"status": "GATE_FAIL", "error": str(exc), "runs": runs,
                      "rounds": rounds if rounds else "NOT_RUN",
                      "wall_status": "COMPLETE" if rounds else "NOT_RUN",
                      "denominator_label": "HARNESS_POPULATION_NOT_GRADED_BOARD", "graded_percentage": "NOT_RUN",
                      "speed_claim": "NONE", "elapsed_s": time.monotonic() - START, "card_limit_s": CARD_LIMIT_S}
            (ROOT / "analysis.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
            log(f"[r228-gate-fail] {json.dumps(result, sort_keys=True)}")
            return 1
    finally:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
