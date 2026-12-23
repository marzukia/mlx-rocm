#!/usr/bin/env python3
"""R240 llama31 alternating pin-state price board with measured position term."""

import fcntl
import csv
import hashlib
import json
import os
import re
import statistics
import subprocess
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
AHOME = Path(os.environ.get("AHOME", "/home/" + "and" + "ryo"))
REPO = Path(os.environ.get("R240_CANDIDATE_REPO", "/var/tmp/r230-lane"))
ROOT = Path(os.environ.get("R240_RUN_ROOT", "/var/tmp/r240-runs"))
CONTROL_REPO = Path(os.environ.get("R240_CONTROL_REPO", str(AHOME / "r72-pr-control-20261222")))
CANDIDATE_PYROOT = Path(os.environ.get("R240_CANDIDATE_PYROOT", str(REPO / "python")))
CONTROL_PYROOT = Path(os.environ.get("R240_CONTROL_PYROOT", str(AHOME / "r72-pr-target-20261221")))
PY = AHOME / ".venvs/mlx-rocm-p13/bin/python"
PROBE = Path(os.environ.get("R240_PROBE", str(SCRIPT_DIR / "r240_probe.py")))
WRAPPER = Path(os.environ.get("R240_WRAPPER", str(SCRIPT_DIR / "prompt_override_runner.py")))
BANKED_FILE = Path(os.environ.get("R240_BANKED_FILE", str(SCRIPT_DIR.parent / "banked-board.json")))
CANDIDATE_WHEEL = "2c9dfd4e5611b5defd39e3d745d4c95d"
CANDIDATE_BUILD_HEAD = "25fb6c5091e9fed0d2beae8a1b774bba15e55cca"
CANDIDATE_PROBE_HEAD = "17b7e4953e37187595d783d51704f4fb879998e1"
CONTROL_WHEEL = "637ff91e27b1ed966bec41335bd6e674"
CONTROL_HEAD = "ff7bb2589018cc079e375d65d5d44e89dc19fffc"
FACES = ["llama31-8b"]
MODELS = {
    "llama32-3b": AHOME / ".cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e",
    "phi4-mini": AHOME / "models/Phi-4-mini-instruct-q8full",
    "mistral-7b": AHOME / ".cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5",
    "llama31-8b": AHOME / ".cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/90215b22ec18e72f623dde2ea7af4097025160e2",
    "gemma-4-e4b": AHOME / "models/gemma-4-e4b-it-4bit",
    "qwen35-4b": AHOME / ".cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-4bit/snapshots/0e7ffd5c629ef7719d4cbc04069232580bfa9d9c",
    "nemotron-e4b": AHOME / "models/Nemotron-3.5-Bolt-E4B-4bit",
}
PROMPT_OVERRIDES = {"llama32-3b": AHOME / "r140-partition/llama32-prompt.json"}
CAP_S = float(os.environ.get("R240_CAP_S", "180"))
ARM_BOUND_S = float(os.environ.get("R240_ARM_BOUND_S", "90"))
MEMORY_FLOOR_BYTES = int(os.environ.get("R240_MEMORY_FLOOR_BYTES", "12000000000"))
ROCM_SMI = "/opt/rocm/bin/rocm-smi"
REPS = 10
STEADY_REQUIRED = 9
START_MONO = time.monotonic()
START_ISO = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
SESSION_LOG = None
EXECUTED_ARM_ORDER = []
BANKED = None


def log(message):
    line = message + "\n"
    print(line, end="", flush=True)
    if SESSION_LOG is not None:
        with SESSION_LOG.open("a") as handle:
            handle.write(line)
            handle.flush()


def remaining():
    return max(0.0, CAP_S - (time.monotonic() - START_MONO))


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def result_digest(data):
    canonical = {key: value for key, value in data.items() if key != "result_sha256"}
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def printed_reps(text):
    result = []
    for line in text.splitlines():
        if not line.startswith("R70-REP "):
            continue
        try:
            result.append(json.loads(line.split("R70-REP ", 1)[1]))
        except json.JSONDecodeError:
            continue
    return result


def memory_summary(records, expected_reps):
    fields = (
        "rep", "cache_peak", "evictions", "non_cache_active_bytes", "effective_cap",
        "active_after_bytes", "allocator_cache_after_bytes", "resident_bytes", "resident_entries",
        "card_total_bytes", "wall_ms", "stream_sha", "generated_token_ids", "cold", "error",
    )
    per_rep = [{key: record.get(key) for key in fields} for record in records]
    caps = [record.get("effective_cap") for record in records if isinstance(record.get("effective_cap"), int)]
    card = [record.get("card_total_bytes") for record in records if isinstance(record.get("card_total_bytes"), int)]
    required = ("rep", "cache_peak", "evictions", "non_cache_active_bytes", "effective_cap", "resident_entries", "card_total_bytes", "wall_ms", "stream_sha", "generated_token_ids")
    return {
        "cap_stated": bool(caps), "effective_cap_bytes": caps[0] if caps else None,
        "card_total_bytes": card[0] if card else None, "expected_reps": expected_reps,
        "reps_printed": len(records), "all_reps_present": len(records) == expected_reps,
        "memory_fields_present": len(records) == expected_reps and all(all(key in record for key in required) for record in records),
        "per_rep": per_rep,
    }


def config_for(arm):
    return {
        "repo": REPO, "pyroot": CANDIDATE_PYROOT, "wheel": CANDIDATE_WHEEL,
        "repo_head": CANDIDATE_PROBE_HEAD, "build_head": CANDIDATE_BUILD_HEAD,
        "lib": REPO / "python/mlx/lib/libmlx.so",
    }


def base_env(config, face, label, reps):
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("MLX_ROCM_") or key.startswith("MLX_HIPBLASLT_"):
            env.pop(key, None)
    for key in ("FA_PROFILE", "R216_INSTRUMENT", "MLX_COUNT_COPIES", "R140_PROMPT_JSON", "R141_PROMPT_JSON", "MLX_ROCM_DEQUANT_F32_PIN", "MLX_ROCM_DEQUANT_F32_PIN_DEBUG"):
        env.pop(key, None)
    env.update({
        "HOME": str(AHOME), "TMPDIR": "/var/tmp", "XDG_CACHE_HOME": "/var/tmp/cache",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1", "ROCR_VISIBLE_DEVICES": "0",
        "PYTHONPATH": f"{config['pyroot']}:{AHOME}/.venvs/mlx-rocm-p13/lib/python3.14/site-packages",
        "R70_REPO": str(config["repo"]), "R70_EXPECTED_SO_MD5": config["wheel"],
        "R70_BINARY_SOURCE": f"R240_{label}", "R70_REPS": str(reps), "R70_OUTPUT_GATE": "1",
        "R70_REQUIRE_RESIDENCY": "0", "MLX_ROCM_QMM_PATH_TRACE": "1",
        "MLX_ROCM_LAYOUT_FUSED_STAGING": "1", "R40R_PROBE_PATH": str(PROBE), "R240_LABEL": label,
        "MLX_ROCM_DEQUANT_F32_PIN_DEBUG": "1",
        "MLX_ROCM_DEQUANT_F32_PIN": "0" if "pin-off" in label else "default",
    })
    if face in PROMPT_OVERRIDES:
        env["R140_PROMPT_JSON"] = str(PROMPT_OVERRIDES[face])
        env["R141_PROMPT_JSON"] = str(PROMPT_OVERRIDES[face])
    return env


def allocation_bytes(record, text):
    for value in (record.get("error"), text):
        if not value:
            continue
        match = re.search(r"Unable to allocate (\d+) bytes", str(value))
        if match:
            return int(match.group(1))
    return "UNKNOWN"


class ArmStartRefused(RuntimeError):
    def __init__(self, label, snapshot):
        self.label = label
        self.snapshot = snapshot
        reason = "FOREIGN_OCCUPANT" if snapshot.get("target_occupants") else "DEVICE_FLOOR"
        super().__init__(f"{reason}:{label}:{json.dumps(snapshot, sort_keys=True)}")


def on_target(occupant):
    if "error" in occupant:
        return True
    gpus = str(occupant.get("gpus", ""))
    if not gpus or gpus.upper() == "UNKNOWN":
        return True
    return bool(re.search(r"(?:^|,)\s*0\s*(?:,|$)", gpus))


def device_snapshot():
    result = {"target": "GPU[0]/card0", "source": "sysfs card0 + rocm-smi --showpids --csv", "total_bytes": None, "used_bytes": None, "free_bytes": None, "occupants": [], "raw_pids": ""}
    card = Path("/sys/class/drm/card0/device")
    try:
        total = int((card / "mem_info_vram_total").read_text())
        used = int((card / "mem_info_vram_used").read_text())
        result.update({"total_bytes": total, "used_bytes": used, "free_bytes": total - used})
    except (OSError, ValueError):
        pass
    try:
        proc = subprocess.run([ROCM_SMI, "--showmeminfo", "vram", "--csv"], capture_output=True, text=True, timeout=10)
        for line in proc.stdout.splitlines():
            if line.startswith("card0,"):
                row = next(csv.reader([line]))
                if len(row) >= 3 and result["total_bytes"] is None:
                    total, used = int(row[1]), int(row[2])
                    result.update({"total_bytes": total, "used_bytes": used, "free_bytes": total - used})
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    try:
        proc = subprocess.run([ROCM_SMI, "--showpids", "--csv"], capture_output=True, text=True, timeout=10)
        result["raw_pids"] = proc.stdout
        for line in proc.stdout.splitlines():
            if not line.startswith('"PID'):
                continue
            row = next(csv.reader([line], skipinitialspace=True))
            if len(row) < 2:
                continue
            fields = [item.strip() for item in row[1].split(",")]
            if len(fields) < 4:
                continue
            result["occupants"].append({"pid": int(row[0].strip('"')[3:]), "process": fields[0], "gpus": fields[1], "vram_used_bytes": int(fields[2]), "sdma_used_bytes": int(fields[3]), "cu_occupancy": fields[4] if len(fields) > 4 else "UNKNOWN"})
    except (OSError, subprocess.SubprocessError, ValueError):
        result["occupants"] = [{"error": "OCCUPANT_SNAPSHOT_UNREADABLE"}]
    result["target_occupants"] = [item for item in result["occupants"] if on_target(item)]
    return result


def arm_specs():
    specs = [
        {"label": "warmup-pin-on-llama31", "arm": "control", "face": "llama31-8b", "phase": "warm-up", "reps": 4, "steady_required": 3, "discarded": True, "pin_state": "ON"},
        {"label": "pair-1a-pin-on-llama31", "arm": "control", "face": "llama31-8b", "phase": "paired", "reps": 22, "steady_required": 21, "pin_state": "ON"},
        {"label": "pair-1b-pin-off-llama31", "arm": "candidate", "face": "llama31-8b", "phase": "paired", "reps": 22, "steady_required": 21, "pin_state": "OFF"},
        {"label": "pair-2a-pin-off-llama31", "arm": "candidate", "face": "llama31-8b", "phase": "paired", "reps": 22, "steady_required": 21, "pin_state": "OFF"},
        {"label": "pair-2b-pin-on-llama31", "arm": "control", "face": "llama31-8b", "phase": "paired", "reps": 22, "steady_required": 21, "pin_state": "ON"},
        {"label": "closing-pin-on-llama31", "arm": "control", "face": "llama31-8b", "phase": "final-control", "reps": 22, "steady_required": 21, "pin_state": "ON"},
    ]
    if len(specs) != 6:
        raise RuntimeError("R240_ARM_SPEC_COUNT")
    return specs


def command_for(spec):
    config = config_for(spec["arm"])
    env = base_env(config, spec["face"], spec["label"], spec.get("reps", REPS))
    command = [str(PY), str(WRAPPER), spec["face"], str(MODELS[spec["face"]]), str(ROOT / spec["label"]), "unprofiled"]
    keys = ("R70_REPO", "R70_EXPECTED_SO_MD5", "R70_REPS", "R70_OUTPUT_GATE", "ROCR_VISIBLE_DEVICES", "PYTHONPATH", "R40R_PROBE_PATH", "R140_PROMPT_JSON", "R141_PROMPT_JSON", "MLX_ROCM_DEQUANT_F32_PIN", "MLX_ROCM_DEQUANT_F32_PIN_DEBUG")
    return {"label": spec["label"], "command": command, "cwd": str(config["repo"]), "wheel_md5": config["wheel"], "model_src": str(MODELS[spec["face"]]), "prompt_override": env.get("R140_PROMPT_JSON"), "memory_floor_bytes": MEMORY_FLOOR_BYTES, "pin_state": spec.get("pin_state", "ON"), "env": {key: env.get(key) for key in keys}}


def parser_self_test():
    records = [{"rep": index, "cache_peak": 1000, "evictions": 0, "non_cache_active_bytes": 100, "effective_cap": 1000, "resident_entries": 1, "card_total_bytes": 2000, "wall_ms": 100 + index, "stream_sha": "abc", "generated_token_ids": [1, 2]} for index in range(REPS)]
    good = memory_summary(records, REPS)
    bad_records = [dict(record) for record in records]
    del bad_records[0]["generated_token_ids"]
    bad = memory_summary(bad_records, REPS)
    report = {"valid_case_pass": good["all_reps_present"] and good["memory_fields_present"], "deliberate_bad_case_refused": not (bad["all_reps_present"] and bad["memory_fields_present"]), "field_removed": "generated_token_ids", "valid_memory_fields_present": good["memory_fields_present"], "bad_memory_fields_present": bad["memory_fields_present"], "source": "reps_data"}
    if not report["valid_case_pass"] or not report["deliberate_bad_case_refused"]:
        raise RuntimeError("PARSER_SELF_TEST_FAIL:" + json.dumps(report, sort_keys=True))
    return report


def dry_run(parser_report):
    records = []
    status, error = "PASS", None
    for spec in arm_specs():
        resolved = command_for(spec)
        snapshot = device_snapshot()
        free = snapshot.get("free_bytes")
        would_start = isinstance(free, int) and free >= MEMORY_FLOOR_BYTES and not snapshot.get("target_occupants")
        item = {"spec": spec, "resolved": resolved, "device": snapshot, "would_start": would_start}
        records.append(item)
        log(f"R240-DRY-RUN-ARM {json.dumps(item, sort_keys=True)}")
        if not would_start:
            status = "STOP_FOREIGN_OCCUPANT" if snapshot.get("target_occupants") else "STOP_DEVICE_FLOOR"
            error = f"{status}:{spec['label']}"
    return {"status": status, "error": error, "arms": records, "parser_self_test": parser_report, "memory_floor_bytes": MEMORY_FLOOR_BYTES}


def invoke(spec, order_index):
    reps = spec.get("reps", REPS)
    steady_required = spec.get("steady_required", STEADY_REQUIRED)
    label, arm, face, phase = spec["label"], spec["arm"], spec["face"], spec["phase"]
    pre = device_snapshot()
    log(f"R240-DEVICE-PRE label={label} {json.dumps(pre, sort_keys=True)}")
    if not isinstance(pre.get("free_bytes"), int) or pre["free_bytes"] < MEMORY_FLOOR_BYTES or pre.get("target_occupants"):
        raise ArmStartRefused(label, pre)
    if remaining() <= 0:
        raise RuntimeError("CARD_HARD_STOP")
    config = config_for(arm)
    out = ROOT / label
    results = ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    log_path = ROOT / f"{label}.log"
    env = base_env(config, face, label, reps)
    command = command_for(spec)["command"]
    EXECUTED_ARM_ORDER.append(f"{order_index}:{label}")
    started_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    arm_bound = min(ARM_BOUND_S, remaining())
    log(f"R240-ARM-START label={label} phase={phase} face={face} arm={arm} reps={reps} order_index={order_index} arm_bound_s={arm_bound} executed_arm_order={json.dumps(EXECUTED_ARM_ORDER)} wheel_md5={config['wheel']} probe_head={config['repo_head']} start_iso={started_iso} device_free_bytes={pre['free_bytes']} occupants={json.dumps(pre['occupants'])}")
    started = time.monotonic()
    timeout_reason = None
    with log_path.open("w") as handle:
        try:
            proc = subprocess.run(command, cwd=config["repo"], env=env, stdout=handle, stderr=subprocess.STDOUT, timeout=max(1, arm_bound))
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = 124
            timeout_reason = "PER_ARM_BOUND" if arm_bound >= ARM_BOUND_S else "CARD_HARD_STOP"
    elapsed = time.monotonic() - started
    end_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    produced = out / f"{face}-unprofiled.json"
    try:
        data = json.loads(produced.read_text()) if produced.exists() else {"complete": False, "reps": []}
    except (OSError, json.JSONDecodeError):
        data = {"complete": False, "reps": [], "parse_error": "RESULT_JSON_UNREADABLE"}
    text = log_path.read_text(errors="replace")
    pin_expected = 0 if spec.get("pin_state") == "OFF" else 1
    pin_observed = re.findall(r"\[pin-debug\] INJECT-POINT.*?enabled=([01])", text)
    pipe_algos = {}
    for algo in re.findall(r"\[gemm-decide\][^\n]*?\bpath=pipe\s+algo=([0-9a-fA-F]+)", text):
        pipe_algos[algo] = pipe_algos.get(algo, 0) + 1
    pipe_witness_printable = bool(pipe_algos)
    pin_state_printed = str(pin_expected) in pin_observed
    printed = printed_reps(text)
    reps_data = data.get("reps", [])
    memory_records = reps_data if reps_data else printed
    memory = memory_summary(memory_records, reps)
    steady = [record for record in reps_data if not record.get("cold") and not record.get("error")]
    deaths = [record for record in reps_data if record.get("error")]
    gate = data.get("output_gate") or {}
    identity8 = gate.get("identity_8token") or gate
    identity1 = gate.get("identity_1token") or {}
    banked = BANKED["faces"][face]
    identity_checks = {"prompt_sha": data.get("prompt_sha256") == banked["prompt_sha256"], "prompt_tokens": data.get("prompt_tokens") == banked["prompt_tokens"], "stream_1": identity1.get("stream_sha") == banked["stream_1"], "stream_8": (identity8.get("stream_sha") or gate.get("stream_sha")) == banked["stream_8"], "tokens_8": (identity8.get("generated_token_ids") or gate.get("generated_token_ids")) == banked["tokens_8"], "logits": (identity8.get("logits_sha256") or gate.get("logits_sha256")) == banked["logits_sha256"]}
    provenance_checks = {"wheel": data.get("wheel_so_md5") == config["wheel"], "repo_head": data.get("repo_head") == config["repo_head"]}
    identity_evaluable = bool(identity1 and identity8 and gate.get("count") == 8 and not gate.get("error"))
    if not identity_evaluable:
        identity_status = "IDENTITY_UNEVALUABLE"
    elif not all(provenance_checks.values()):
        identity_status = "IDENTITY_GATE_FAIL"
    elif not all(identity_checks.values()):
        identity_status = "OUTPUT_MOVE"
    else:
        identity_status = "MATCH"
    if spec.get("pin_state") == "ON" and identity_status == "OUTPUT_MOVE":
        identity_status = "BANKED_LOGITS_MOVE"
    expected_logits = banked["logits_sha256"] if spec.get("pin_state") == "ON" else "0cf157f224c2d57bc7c9d1d42c989d8881e752404ab25983bc83d26b9057dda6"
    actual_logits = identity8.get("logits_sha256") or gate.get("logits_sha256")
    pin_on_digest_ok = spec.get("pin_state") != "ON" or identity_checks["logits"]
    pin_off_digest_ok = spec.get("pin_state") != "OFF" or actual_logits == expected_logits
    pin_witness_pass = pin_on_digest_ok and pin_off_digest_ok
    pin_state = {"expected": "OFF" if pin_expected == 0 else "ON", "inject_point_observed": pin_observed, "pipe_algo_counts": pipe_algos, "pipe_witness_printable": pipe_witness_printable, "expected_logits_sha256": expected_logits, "pin_on_digest_ok": pin_on_digest_ok, "pin_off_digest_ok": pin_off_digest_ok}
    memory_complete = memory["all_reps_present"] and memory["memory_fields_present"]
    hsa_exception = "HSA exception" in text or "HSA_STATUS_ERROR_MEMORY_FAULT" in text
    complete_arm = bool(rc == 0 and not hsa_exception and data.get("complete") is True and data.get("valid") is True and len(reps_data) == reps and not deaths and memory_complete and pin_witness_pass)
    walls = [record.get("wall_ms") for record in steady if isinstance(record.get("wall_ms"), (int, float))]
    outlier_median = statistics.median(walls) if walls else None
    outlier_walls = [wall for wall in walls if outlier_median is not None and wall > 2 * outlier_median]
    outlier_cut_walls = [wall for wall in walls if outlier_median is not None and wall <= 2 * outlier_median]
    outlier_cut_median = statistics.median(outlier_cut_walls) if outlier_cut_walls else "NOT_RUN"
    if complete_arm and len(walls) >= steady_required:
        median = statistics.median(walls)
        spread = max(walls) - min(walls)
        mad = statistics.median(abs(wall - median) for wall in walls)
    else:
        median, spread, mad = "NOT_RUN", "NOT_RUN", "NOT_RUN"
    steady_n = len(steady)
    death_list = [{"face": face, "rep": record.get("rep"), "allocation_bytes": allocation_bytes(record, text), "error": record.get("error")} for record in deaths]
    identity_bad = identity_status in ("IDENTITY_UNEVALUABLE", "IDENTITY_GATE_FAIL", "BANKED_LOGITS_MOVE")
    failed_arm = bool(rc != 0 or hsa_exception or deaths or not complete_arm or identity_bad or not pin_witness_pass)
    incomplete_reasons = []
    if rc != 0: incomplete_reasons.append(f"RC_{rc}")
    if timeout_reason: incomplete_reasons.append(timeout_reason)
    if hsa_exception: incomplete_reasons.append("HSA_EXCEPTION")
    if not data.get("complete") or not data.get("valid"): incomplete_reasons.append("RESULT_NOT_COMPLETE")
    if len(reps_data) != reps: incomplete_reasons.append("REPETITION_COUNT")
    if not memory_complete: incomplete_reasons.append("MEMORY_RECORDS")
    if deaths: incomplete_reasons.append("ALLOCATION_DEATH")
    if not identity_evaluable: incomplete_reasons.append("IDENTITY_UNEVALUABLE")
    if identity_status == "IDENTITY_UNEVALUABLE": face_status = "IDENTITY_UNEVALUABLE"
    elif identity_status in ("IDENTITY_GATE_FAIL", "BANKED_LOGITS_MOVE"): face_status = "IDENTITY_GATE_FAIL"
    elif deaths: face_status = "MEASURED_WITH_DEATH"
    elif not complete_arm or steady_n < steady_required: face_status = "UNVERIFIED"
    else: face_status = "MEASURED"
    post = None
    last_walls = [record.get("wall_ms") for record in memory_records[-3:]]
    if failed_arm:
        post = device_snapshot()
        log(f"R240-POST-FAULT label={label} device={json.dumps(post, sort_keys=True)} last_three_walls_ms={json.dumps(last_walls)} hsa_exception={hsa_exception}")
    data.update({"label": label, "phase": phase, "face": face, "arm": arm, "order_index": order_index, "rc": rc, "start_iso": started_iso, "end_iso": end_iso, "elapsed_s": elapsed, "arm_bound_s": arm_bound, "timeout_reason": timeout_reason, "wheel_md5": config["wheel"], "source_head": config["build_head"], "repo_head": config["repo_head"], "probe_head": config["repo_head"], "library_md5": md5_file(config["lib"]), "median_ms": median, "spread_ms": spread, "median_absolute_deviation_ms": mad, "discarded": bool(spec.get("discarded")), "statistic_included": not bool(spec.get("discarded")), "banked_logits_reproduced": identity_checks["logits"], "steady_n": steady_n, "death_list": death_list, "identity": {"status": identity_status, "evaluable": identity_evaluable, "checks": identity_checks, "provenance_checks": provenance_checks, "output_move": face if identity_status == "OUTPUT_MOVE" else None}, "memory": memory, "complete_arm": complete_arm, "face_status": face_status, "incomplete_reasons": incomplete_reasons, "failed_arm": failed_arm, "hsa_exception": hsa_exception, "device_pre_arm": pre, "device_post_fault": post, "last_three_walls_ms": last_walls, "run_form": data.get("job_form"), "generated_token_ids": gate.get("generated_token_ids"), "stream_sha": gate.get("stream_sha"), "logits_sha256": gate.get("logits_sha256"), "pin_state": pin_state, "pin_state_printed": pin_state_printed, "pin_witness_pass": pin_witness_pass, "outlier_count": len(outlier_walls), "outlier_walls_ms": outlier_walls, "outlier_cut_median_ms": outlier_cut_median})
    per_rep = [{key: record.get(key) for key in ("rep", "wall_ms", "stream_sha", "generated_token_ids", "cache_peak", "effective_cap", "evictions", "non_cache_active_bytes", "resident_entries", "cold", "error")} for record in memory_records]
    log(f"R240-PER-REP label={label} records={json.dumps(per_rep, sort_keys=True)}")
    data["result_sha256"] = result_digest(data)
    produced.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    result_path = results / f"{label}.json"
    result_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    record = {key: data.get(key) for key in ("label", "phase", "face", "arm", "order_index", "rc", "start_iso", "end_iso", "elapsed_s", "arm_bound_s", "timeout_reason", "steady_n", "median_ms", "spread_ms", "median_absolute_deviation_ms", "discarded", "statistic_included", "banked_logits_reproduced", "death_list", "identity", "memory", "wheel_md5", "source_head", "repo_head", "probe_head", "result_sha256", "complete_arm", "face_status", "incomplete_reasons", "failed_arm", "hsa_exception", "device_pre_arm", "device_post_fault", "last_three_walls_ms", "prompt_sha256", "prompt_tokens", "generated_token_ids", "stream_sha", "logits_sha256", "pin_state", "pin_state_printed", "pin_witness_pass", "outlier_count", "outlier_walls_ms", "outlier_cut_median_ms")}
    record["result_path"] = str(result_path)
    log(f"R240-ARM-SUMMARY {json.dumps(record, sort_keys=True)}")
    return record


def preflight(banked):
    if ROOT.exists():
        raise RuntimeError(f"prior output present: {ROOT}")
    required_paths = (PY, PROBE, WRAPPER, BANKED_FILE, *[MODELS[face] for face in FACES], *PROMPT_OVERRIDES.values())
    for path in required_paths:
        if not path.exists():
            raise RuntimeError(f"missing={path}")
    config = config_for("control")
    if md5_file(config["lib"]) != CANDIDATE_WHEEL:
        raise RuntimeError("CANDIDATE_WHEEL_MISMATCH")
    actual = subprocess.check_output(["git", "-C", str(config["repo"]), "rev-parse", "HEAD"], text=True).strip()
    if actual != config["repo_head"] or subprocess.check_output(["git", "-C", str(config["repo"]), "status", "--porcelain"], text=True).strip():
        raise RuntimeError(f"SOURCE_STATE_MISMATCH actual={actual}")
    source = subprocess.check_output(["git", "-C", str(REPO), "show", f"{CANDIDATE_BUILD_HEAD}:mlx/backend/rocm/gemms/hipblaslt_gemm.cpp"], text=True)
    source_tokens = ("Kill-switch: MLX_ROCM_DEQUANT_F32_PIN=0.", 'std::getenv("MLX_ROCM_DEQUANT_F32_PIN")', '[pin-debug] INJECT-POINT', 'dequant_f32_pin_enabled()')
    if not all(token in source for token in source_tokens):
        raise RuntimeError("PIN_SWITCH_SOURCE_ABSENT")
    binary = config["lib"].read_bytes()
    binary_tokens = (b"MLX_ROCM_DEQUANT_F32_PIN", b"MLX_ROCM_DEQUANT_F32_PIN_DEBUG", b"[pin-debug] INJECT-POINT", b"[gemm-decide]", b"path=pipe")
    if not all(token in binary for token in binary_tokens):
        raise RuntimeError("PIN_SWITCH_BINARY_ABSENT")
    if not set(FACES).issubset(banked["faces"]):
        raise RuntimeError("BANKED_FACE_SET_MISMATCH")


def comparison_for(face, pair):
    control = next(item for item in pair if item["arm"] == "control")
    candidate = next(item for item in pair if item["arm"] == "candidate")
    banked = BANKED["faces"][face]
    banked_wall = banked["banked_wall_ms"]
    control_median = control["median_ms"]
    candidate_median = candidate["median_ms"]
    measured = all(isinstance(value, (int, float)) for value in (control_median, candidate_median))
    if measured:
        candidate_ratio = candidate_median / banked_wall
        control_ratio = control_median / banked_wall
        delta = candidate_median - control_median
        delta_percent = delta / control_median * 100 if control_median else "NOT_RUN"
    else:
        candidate_ratio = control_ratio = delta = delta_percent = "NOT_RUN"
    deaths = control["death_list"] + candidate["death_list"]
    incomplete = [item["label"] for item in pair if not item["complete_arm"]]
    identity_bad = [item["label"] for item in pair if item["identity"]["status"] in ("IDENTITY_UNEVALUABLE", "IDENTITY_GATE_FAIL")]
    control_reproduces = control["logits_sha256"] == banked["logits_sha256"]
    if deaths:
        pair_status = "DEATH"
    elif incomplete:
        pair_status = "UNVERIFIED"
    elif identity_bad:
        pair_status = "IDENTITY_GATE_FAIL"
    elif not control_reproduces:
        pair_status = "CONTROL_LOGITS_MOVE"
    elif candidate["identity"]["status"] == "OUTPUT_MOVE":
        pair_status = "MEASURED_PIN_OFF_OUTPUT_MOVE"
    elif measured:
        pair_status = "MEASURED"
    else:
        pair_status = "UNVERIFIED"
    summary = {
        "face": face, "executed_order": [item["arm"] for item in pair],
        "control_median_ms": control_median, "candidate_median_ms": candidate_median, "banked_wall_ms": banked_wall,
        "control_over_bank_ratio": control_ratio, "candidate_over_bank_ratio": candidate_ratio,
        "candidate_minus_control_delta_ms": delta, "candidate_delta_percent_of_control": delta_percent,
        "control_spread_ms": control["spread_ms"], "candidate_spread_ms": candidate["spread_ms"],
        "control_steady_n": control["steady_n"], "candidate_steady_n": candidate["steady_n"],
        "death_list": deaths, "incomplete_arms": incomplete, "identity_gate_fail_arms": identity_bad,
        "control_logits_sha256": control["logits_sha256"], "candidate_logits_sha256": candidate["logits_sha256"],
        "control_reproduces_banked_logits": control_reproduces,
        "candidate_reproduces_banked_logits": candidate["logits_sha256"] == banked["logits_sha256"],
        "comparison_valid": not deaths and not incomplete and not identity_bad and control_reproduces,
        "control_wheel_md5": control["wheel_md5"], "candidate_wheel_md5": candidate["wheel_md5"],
        "pair_status": pair_status,
        "pin_on_label": control["label"], "pin_off_label": candidate["label"],
        "pin_on_median_ms": control_median, "pin_off_median_ms": candidate_median,
        "pin_off_minus_pin_on_delta_ms": delta, "pin_off_delta_percent_of_pin_on": delta_percent,
        "pin_on_over_bank_ratio": control_ratio, "pin_off_over_bank_ratio": candidate_ratio,
        "pin_on_state": "ON", "pin_off_state": "OFF",
        "pin_off_logits_differs_expected": not candidate["banked_logits_reproduced"],
    }
    return summary


R237_REFERENCE_DELTA_MS = -2.0019409712404013


R240_PIN_OFF_LOGITS_SHA256 = "0cf157f224c2d57bc7c9d1d42c989d8881e752404ab25983bc83d26b9057dda6"


R240_PIN_OFF_LOGITS_SHA256 = "0cf157f224c2d57bc7c9d1d42c989d8881e752404ab25983bc83d26b9057dda6"


def pooled_state(runs, expected):
    selected = [item for item in runs if item["phase"] == "paired" and item.get("pin_state", {}).get("expected") == expected]
    walls = [record.get("wall_ms") for item in selected for record in item["memory"]["per_rep"] if not record.get("cold") and not record.get("error") and isinstance(record.get("wall_ms"), (int, float))]
    labels = [item["label"] for item in selected]
    valid = len(selected) == 2 and len(walls) == 42 and all(item["complete_arm"] and item["steady_n"] >= 21 for item in selected)
    if not valid:
        return {"status": "UNVERIFIED", "arm_labels": labels, "n": len(walls), "median_ms": "NOT_RUN", "mad_ms": "NOT_RUN", "sem_ms": "NOT_RUN", "walls_ms": walls}
    median = statistics.median(walls)
    mad = statistics.median(abs(wall - median) for wall in walls)
    sem = 1.2533 * mad / (len(walls) ** 0.5)
    return {"status": "MEASURED", "arm_labels": labels, "n": len(walls), "median_ms": median, "mad_ms": mad, "sem_ms": sem, "walls_ms": walls}


def pooled_summary(runs):
    pin_on = pooled_state(runs, "ON")
    pin_off = pooled_state(runs, "OFF")
    if pin_on["status"] != "MEASURED" or pin_off["status"] != "MEASURED":
        return {"status": "UNVERIFIED", "pin_on": pin_on, "pin_off": pin_off, "delta_ms": "NOT_RUN", "delta_sem_ms": "NOT_RUN", "margin": "NOT_RUN"}
    delta = pin_off["median_ms"] - pin_on["median_ms"]
    delta_sem = (pin_on["sem_ms"] ** 2 + pin_off["sem_ms"] ** 2) ** 0.5
    margin = abs(delta) / delta_sem if delta_sem > 0 else "NOT_RUN"
    return {"status": "MEASURED", "pin_on": pin_on, "pin_off": pin_off, "delta_ms": delta, "delta_percent_of_pin_on": delta / pin_on["median_ms"] * 100, "delta_sem_ms": delta_sem, "margin": margin}


def position_term(runs):
    measured = [item for item in runs if item["phase"] == "paired"]
    if len(measured) != 4:
        return {"status": "NOT_RUN", "reason": "FOUR_MEASURED_ARMS_REQUIRED"}
    early, late = measured[:2], measured[2:]
    early_walls = [record.get("wall_ms") for item in early for record in item["memory"]["per_rep"] if not record.get("cold") and not record.get("error") and isinstance(record.get("wall_ms"), (int, float))]
    late_walls = [record.get("wall_ms") for item in late for record in item["memory"]["per_rep"] if not record.get("cold") and not record.get("error") and isinstance(record.get("wall_ms"), (int, float))]
    valid = all(item["complete_arm"] and item["steady_n"] >= 21 for item in measured) and len(early_walls) == 42 and len(late_walls) == 42
    if not valid:
        return {"status": "UNVERIFIED", "early_arm_labels": [item["label"] for item in early], "late_arm_labels": [item["label"] for item in late]}
    early_mean = statistics.mean(early_walls)
    late_mean = statistics.mean(late_walls)
    return {"status": "MEASURED", "definition": "LATE_MINUS_EARLY_POOLED_STEADY_WALLS_MEASURED_ARMS_2_3_VERSUS_4_5", "early_arm_labels": [item["label"] for item in early], "late_arm_labels": [item["label"] for item in late], "early_mean_ms": early_mean, "late_mean_ms": late_mean, "P_ms": late_mean - early_mean}


def partner_digest_summary(runs):
    if not runs:
        return {"status": "NOT_RUN"}
    expected_on = BANKED["faces"]["llama31-8b"]["logits_sha256"]
    actual = {item["label"]: item["logits_sha256"] for item in runs}
    failed = [item["label"] for item in runs if item["logits_sha256"] != (expected_on if item["pin_state"]["expected"] == "ON" else R240_PIN_OFF_LOGITS_SHA256)]
    return {"status": "FAIL" if failed else "PASS", "expected_pin_on_sha256": expected_on, "expected_pin_off_sha256": R240_PIN_OFF_LOGITS_SHA256, "actual_by_label": actual, "failed_arms": failed}


def evaluate_r240_reads(pooled, closing, position, partner):
    if partner.get("status") != "PASS":
        return {"status": "DETERMINISM_FAIL", "partner_digest": partner, "reads": {"e": {"condition": "any arm differs from its state partner digest", "condition_met": True, "outcome": "DETERMINISM_FAIL"}}}
    if pooled.get("status") != "MEASURED" or closing.get("status") != "MEASURED" or position.get("status") != "MEASURED":
        return {"status": "NOT_EVALUATED", "partner_digest": partner}
    delta = pooled["delta_ms"]
    sem = pooled["delta_sem_ms"]
    p_value = position["P_ms"]
    deviation = closing["deviation_percent"]
    gain = delta < 0 and abs(delta) > p_value and abs(delta) > 5 * sem
    cost = delta > 0 and delta > p_value and delta > 5 * sem
    unresolved = delta < p_value or abs(delta) < 5 * sem
    closing_moved = deviation > 3
    if closing_moved:
        screening_class = "D_RULER_MOVED"
    elif unresolved:
        screening_class = "C_UNRESOLVED"
    elif gain:
        screening_class = "A_REAL_GAIN"
    elif cost:
        screening_class = "B_REAL_COST"
    else:
        screening_class = "C_UNRESOLVED"
    return {
        "status": "EVALUATED",
        "partner_digest": partner,
        "screening_class": screening_class,
        "speed_sentence_allowed": (gain or cost) and not closing_moved and not unresolved,
        "reads": {
            "a": {"condition": "delta negative AND absolute delta exceeds P and 5 sem", "condition_met": gain, "outcome": "REAL_GAIN" if gain else "NOT_MET"},
            "b": {"condition": "delta positive AND delta exceeds P and 5 sem", "condition_met": cost, "outcome": "REAL_COST" if cost else "NOT_MET"},
            "c": {"condition": "delta smaller than P or under 5 sem in either direction", "condition_met": unresolved, "outcome": "UNRESOLVED" if unresolved else "NOT_MET"},
            "d": {"condition": "closing pin-on deviation > 3 per cent", "condition_met": closing_moved, "outcome": "RULER_MOVED" if closing_moved else "PASS"},
            "e": {"condition": "any arm differs from its state partner digest", "condition_met": False, "outcome": "PASS"},
        },
    }


def main():
    global SESSION_LOG, BANKED, EXECUTED_ARM_ORDER
    BANKED = json.loads(BANKED_FILE.read_text())
    preflight(BANKED)
    parser_report = parser_self_test()
    ROOT.mkdir(parents=True)
    SESSION_LOG = ROOT / "session.log"
    EXECUTED_ARM_ORDER = []
    (ROOT / "run-plan.json").write_text(json.dumps({"start_iso": START_ISO, "cap_s": CAP_S, "arm_bound_s": ARM_BOUND_S, "session_abort": "FIRST_FAILED_ARM", "memory_floor_bytes": MEMORY_FLOOR_BYTES, "occupant_scope": "TARGET_CARD_ONLY", "faces": FACES, "expected_arms": 6, "warmup": "DISCARDED_4_REPS_3_STEADY", "paired_arms": "22_REPS_21_STEADY_TWO_ALTERNATING_BLOCKS", "closing_control": "22_REPS_21_STEADY_SEPARATE", "steady_count_rule": "FEWER_THAN_15_STEADY_REPS_IS_UNVERIFIED", "instrument": "OFF", "build": "REUSED", "candidate_wheel": CANDIDATE_WHEEL, "candidate_build_head": CANDIDATE_BUILD_HEAD, "candidate_probe_head": CANDIDATE_PROBE_HEAD, "banked_file": str(BANKED_FILE), "wrapper_md5": md5_file(WRAPPER), "probe_md5": md5_file(PROBE), "pin_switch": "MLX_ROCM_DEQUANT_F32_PIN", "position_rule": "LATE_MINUS_EARLY_POOLED_STEADY_WALLS_MEASURED_ARMS_2_3_VERSUS_4_5", "outlier_rule": "STEADY_WALL_GT_TWICE_ARM_MEDIAN", "pooled_rule": "42_STEADY_WALLS_PER_STATE_ROBUST_SEM_1.2533_MAD_SQRT_N", "expected_pin_off_logits_sha256": R240_PIN_OFF_LOGITS_SHA256, "denominator_label": "GRADED_BOARD_PREFILL_PAIRED_POSITION_R240", "decode": "FROZEN", "percentage": "NOT_RUN", "attention_class": "NOT_RUN"}, indent=2, sort_keys=True) + "\n")
    log(f"R240-PARSER-SELFTEST {json.dumps(parser_report, sort_keys=True)}")
    dry = dry_run(parser_report)
    (ROOT / "dry-run.json").write_text(json.dumps(dry, indent=2, sort_keys=True) + "\n")
    if dry["status"] != "PASS":
        done_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        analysis = {"status": dry["status"], "error": dry["error"], "session_started": False, "dry_run": dry, "parser_self_test": parser_report, "runs": [], "executed_arm_order": [], "denominator_label": "GRADED_BOARD_PREFILL_PAIRED_POSITION_R240", "percentage": "NOT_RUN", "anchor_percentage": "NOT_RUN", "attention_class": {"status": "NOT_RUN"}, "decode": "FROZEN", "build": "REUSED", "pr": "UNCHANGED", "anchor": "UNCHANGED", "vllm": "UNTOUCHED", "done_iso": done_iso}
        (ROOT / "analysis.json").write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
        log(f"R240-RESULT {json.dumps({'status': analysis['status'], 'error': analysis['error'], 'session_started': False}, sort_keys=True)}")
        return 1
    lock = (AHOME / "gpu.lock.1").open("a")
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("GPU_LOCK")
        lock.write("r240-fp16-price-position\n")
        lock.flush()
        log(f"R240-SESSION-START iso={START_ISO} cap_s={CAP_S} arm_bound_s={ARM_BOUND_S} first_failed_arm_abort=true occupant_scope=TARGET_CARD_ONLY faces={json.dumps(FACES)}")
        runs, failed_arms, refused_arms, incomplete_arms, identity_gate_fail_arms = [], [], [], [], []
        unverified_faces, death_faces, death_list_by_face, executed_face_order = [], set(), {}, []
        stop_reason = None
        pooled = {"status": "NOT_RUN"}
        position = {"status": "NOT_RUN"}
        partner = {"status": "NOT_RUN"}
        closing_control = {"status": "NOT_RUN"}
        read_evaluation = {"status": "NOT_EVALUATED"}
        def note_unverified(face, reason, records):
            if not any(item["face"] == face for item in unverified_faces):
                unverified_faces.append({"face": face, "reason": reason, "death_list": [death for record in records for death in record["death_list"]], "steady_n": {record["label"]: record["steady_n"] for record in records}})
        try:
            for order_index, spec in enumerate(arm_specs(), 1):
                if remaining() <= 0:
                    stop_reason = "CARD_HARD_STOP"
                    break
                face = spec["face"]
                if face not in executed_face_order:
                    executed_face_order.append(face)
                try:
                    record = invoke(spec, order_index)
                except ArmStartRefused as exc:
                    refused_arms.append({"label": exc.label, "device": exc.snapshot, "error": str(exc)})
                    stop_reason = str(exc)
                    break
                runs.append(record)
                if record["death_list"]:
                    death_faces.add(face)
                    death_list_by_face.setdefault(face, []).extend(record["death_list"])
                if not record["complete_arm"]:
                    incomplete_arms.append(record["label"])
                if record["identity"]["status"] in ("IDENTITY_UNEVALUABLE", "IDENTITY_GATE_FAIL", "BANKED_LOGITS_MOVE"):
                    identity_gate_fail_arms.append(record["label"])
                if record["phase"] == "paired" and record["steady_n"] < 15:
                    note_unverified(face, "STEADY_COUNT_BELOW_15", [record])
                if record["failed_arm"]:
                    failed_arms.append(record["label"])
                    note_unverified(face, "FIRST_FAILED_ARM", [record])
                    stop_reason = "DETERMINISM_FAIL" if not record["pin_witness_pass"] else f"FIRST_FAILED_ARM:{record['label']}"
                    break
        except Exception as exc:
            stop_reason = f"{type(exc).__name__}: {exc}"
            log(traceback.format_exc())
        if runs:
            partner = partner_digest_summary(runs)
        if len(runs) == 6 and stop_reason is None:
            pooled = pooled_summary(runs)
            position = position_term(runs)
            closing = next((item for item in runs if item["phase"] == "final-control"), None)
            if pooled["status"] == "MEASURED" and closing and closing["complete_arm"] and isinstance(closing["median_ms"], (int, float)):
                deviation = abs(closing["median_ms"] - pooled["pin_on"]["median_ms"]) / pooled["pin_on"]["median_ms"] * 100
                closing_control = {"status": "MEASURED", "label": closing["label"], "median_ms": closing["median_ms"], "pooled_pin_on_median_ms": pooled["pin_on"]["median_ms"], "deviation_percent": deviation, "never_averaged": True}
            read_evaluation = evaluate_r240_reads(pooled, closing_control, position, partner)
            log(f"R240-POSITION-TERM {json.dumps(position, sort_keys=True)}")
            log(f"R240-PARTNER-DIGEST {json.dumps(partner, sort_keys=True)}")
            log(f"R240-POOLED-RESULT {json.dumps(pooled, sort_keys=True)}")
            log(f"R240-CLOSING-CONTROL {json.dumps(closing_control, sort_keys=True)}")
        witness_ok = all(item.get("pin_witness_pass") for item in runs)
        board_complete = len(runs) == 6 and not stop_reason and not failed_arms and not refused_arms and not incomplete_arms and not identity_gate_fail_arms and not unverified_faces and not death_faces and witness_ok and partner.get("status") == "PASS" and pooled.get("status") == "MEASURED" and position.get("status") == "MEASURED" and closing_control.get("status") == "MEASURED"
        status = "COMPLETE" if board_complete else ("DETERMINISM_FAIL" if stop_reason == "DETERMINISM_FAIL" else "GATE_FAIL")
        void_pairs = [] if board_complete else (["llama31-8b"] if executed_face_order else [])
        done_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        elapsed = time.monotonic() - START_MONO
        log(f"R240-SESSION-DONE iso={done_iso} elapsed_s={elapsed:.6f} executed_face_order={json.dumps(executed_face_order)} executed_arm_order={json.dumps(EXECUTED_ARM_ORDER)}")
        analysis = {"status": status, "error": stop_reason, "session_started": True, "session": {"start_iso": START_ISO, "done_iso": done_iso, "elapsed_s": elapsed, "executed_face_order": executed_face_order, "executed_arm_order": EXECUTED_ARM_ORDER}, "runs": runs, "position_term": position, "partner_digest": partner, "pooled": pooled, "closing_control": closing_control, "read_evaluation": read_evaluation, "unverified_faces": unverified_faces, "failed_arms": failed_arms, "refused_arms": refused_arms, "incomplete_arms": incomplete_arms, "identity_gate_fail_arms": identity_gate_fail_arms, "void_pairs": void_pairs, "death_faces": sorted(death_faces), "death_list_by_face": death_list_by_face, "dry_run": dry, "parser_self_test": parser_report, "phase_elapsed_s": {"pin_off": sum(item["elapsed_s"] for item in runs if item.get("pin_state", {}).get("expected") == "OFF"), "pin_on": sum(item["elapsed_s"] for item in runs if item.get("pin_state", {}).get("expected") == "ON"), "warmup": sum(item["elapsed_s"] for item in runs if item["phase"] == "warm-up"), "closing": sum(item["elapsed_s"] for item in runs if item["phase"] == "final-control"), "session": elapsed}, "denominator_label": "GRADED_BOARD_PREFILL_PAIRED_POSITION_R240", "percentage": "NOT_RUN", "anchor_percentage": "NOT_RUN", "attention_class": {"status": "NOT_RUN", "reason": "unprofiled; class attribution declared unavailable"}, "decode": "FROZEN", "build": "REUSED", "pr": "UNCHANGED", "anchor": "UNCHANGED", "vllm": "UNTOUCHED", "cap_s": CAP_S, "arm_bound_s": ARM_BOUND_S, "memory_floor_bytes": MEMORY_FLOOR_BYTES, "session_abort": "FIRST_FAILED_ARM", "steady_count_rule": "FEWER_THAN_15_STEADY_REPS_IS_UNVERIFIED", "memory_limit_change": "NONE", "elapsed_s": elapsed, "board_complete": board_complete, "expected_arms": 6, "actual_arms": len(runs), "standing_control": "DISCARDED_WARMUP_AND_CLOSING_CONTROL_REPEAT_NEVER_AVERAGED"}
        (ROOT / "analysis.json").write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
        log(f"R240-RESULT {json.dumps({'status': status, 'error': stop_reason, 'elapsed_s': elapsed, 'board_complete': board_complete, 'actual_arms': len(runs)}, sort_keys=True)}")
        return 0 if status == "COMPLETE" else 1
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()




if __name__ == "__main__":
    raise SystemExit(main())
