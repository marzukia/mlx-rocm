#!/usr/bin/env python3
"""R236 paired seven-face prefill board with strict completion gates."""

import csv
import fcntl
import hashlib
import json
import os
import re
import statistics
import subprocess
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
AHOME = Path(os.environ.get("AHOME", "/home/" + "and" + "ryo"))
REPO = Path(os.environ.get("R236_CANDIDATE_REPO", "/var/tmp/r230-lane"))
ROOT = Path(os.environ.get("R236_RUN_ROOT", "/var/tmp/r236-runs"))
CONTROL_REPO = Path(
    os.environ.get("R236_CONTROL_REPO", str(AHOME / "r72-pr-control-20261222"))
)
CANDIDATE_PYROOT = Path(os.environ.get("R236_CANDIDATE_PYROOT", str(REPO / "python")))
CONTROL_PYROOT = Path(
    os.environ.get("R236_CONTROL_PYROOT", str(AHOME / "r72-pr-target-20261221"))
)
PY = AHOME / ".venvs/mlx-rocm-p13/bin/python"
PROBE = Path(
    os.environ.get(
        "R236_PROBE", str(REPO / "evidence/p13-1218/r87-attempt1/r70_probe.py")
    )
)
WRAPPER = Path(
    os.environ.get("R236_WRAPPER", str(SCRIPT_DIR / "prompt_override_runner.py"))
)
BANKED_FILE = Path(
    os.environ.get("R236_BANKED_FILE", str(SCRIPT_DIR.parent / "banked-board.json"))
)
CANDIDATE_WHEEL = "2c9dfd4e5611b5defd39e3d745d4c95d"
CANDIDATE_BUILD_HEAD = "25fb6c5091e9fed0d2beae8a1b774bba15e55cca"
CANDIDATE_PROBE_HEAD = "17b7e4953e37187595d783d51704f4fb879998e1"
CONTROL_WHEEL = "637ff91e27b1ed966bec41335bd6e674"
CONTROL_HEAD = "ff7bb2589018cc079e375d65d5d44e89dc19fffc"
FACES = [
    "phi4-mini",
    "gemma-4-e4b",
    "nemotron-e4b",
    "qwen35-4b",
    "llama32-3b",
    "mistral-7b",
    "llama31-8b",
]
MODELS = {
    "llama32-3b": AHOME
    / ".cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e",
    "phi4-mini": AHOME / "models/Phi-4-mini-instruct-q8full",
    "mistral-7b": AHOME
    / ".cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5",
    "llama31-8b": AHOME
    / ".cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/90215b22ec18e72f623dde2ea7af4097025160e2",
    "gemma-4-e4b": AHOME / "models/gemma-4-e4b-it-4bit",
    "qwen35-4b": AHOME
    / ".cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-4bit/snapshots/0e7ffd5c629ef7719d4cbc04069232580bfa9d9c",
    "nemotron-e4b": AHOME / "models/Nemotron-3.5-Bolt-E4B-4bit",
}
PROMPT_OVERRIDES = {"llama32-3b": AHOME / "r140-partition/llama32-prompt.json"}
CAP_S = float(os.environ.get("R236_CAP_S", "360"))
ARM_BOUND_S = float(os.environ.get("R236_ARM_BOUND_S", "90"))
MEMORY_FLOOR_BYTES = int(os.environ.get("R236_MEMORY_FLOOR_BYTES", "12000000000"))
ROCM_SMI = "/opt/rocm/bin/rocm-smi"
REPS = 10
STEADY_REQUIRED = 9
START_MONO = time.monotonic()
START_ISO = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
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
    return hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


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
        "rep",
        "cache_peak",
        "evictions",
        "non_cache_active_bytes",
        "effective_cap",
        "active_after_bytes",
        "allocator_cache_after_bytes",
        "resident_bytes",
        "resident_entries",
        "card_total_bytes",
        "wall_ms",
        "stream_sha",
        "generated_token_ids",
        "cold",
        "error",
    )
    per_rep = [{key: record.get(key) for key in fields} for record in records]
    caps = [
        record.get("effective_cap")
        for record in records
        if isinstance(record.get("effective_cap"), int)
    ]
    card = [
        record.get("card_total_bytes")
        for record in records
        if isinstance(record.get("card_total_bytes"), int)
    ]
    required = (
        "rep",
        "cache_peak",
        "evictions",
        "non_cache_active_bytes",
        "effective_cap",
        "resident_entries",
        "card_total_bytes",
        "wall_ms",
        "stream_sha",
        "generated_token_ids",
    )
    return {
        "cap_stated": bool(caps),
        "effective_cap_bytes": caps[0] if caps else None,
        "card_total_bytes": card[0] if card else None,
        "expected_reps": expected_reps,
        "reps_printed": len(records),
        "all_reps_present": len(records) == expected_reps,
        "memory_fields_present": len(records) == expected_reps
        and all(all(key in record for key in required) for record in records),
        "per_rep": per_rep,
    }


def config_for(arm):
    if arm == "candidate":
        return {
            "repo": REPO,
            "pyroot": CANDIDATE_PYROOT,
            "wheel": CANDIDATE_WHEEL,
            "repo_head": CANDIDATE_PROBE_HEAD,
            "build_head": CANDIDATE_BUILD_HEAD,
            "lib": REPO / "python/mlx/lib/libmlx.so",
        }
    return {
        "repo": CONTROL_REPO,
        "pyroot": CONTROL_PYROOT,
        "wheel": CONTROL_WHEEL,
        "repo_head": CONTROL_HEAD,
        "build_head": CONTROL_HEAD,
        "lib": CONTROL_PYROOT / "mlx/lib/libmlx.so",
    }


def base_env(config, face, label, reps):
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("MLX_ROCM_", "MLX_HIPBLASLT_")):
            env.pop(key, None)
    for key in (
        "FA_PROFILE",
        "R216_INSTRUMENT",
        "MLX_COUNT_COPIES",
        "R140_PROMPT_JSON",
        "R141_PROMPT_JSON",
    ):
        env.pop(key, None)
    env.update(
        {
            "HOME": str(AHOME),
            "TMPDIR": "/var/tmp",
            "XDG_CACHE_HOME": "/var/tmp/cache",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "ROCR_VISIBLE_DEVICES": "0",
            "PYTHONPATH": f"{config['pyroot']}:{AHOME}/.venvs/mlx-rocm-p13/lib/python3.14/site-packages",
            "R70_REPO": str(config["repo"]),
            "R70_EXPECTED_SO_MD5": config["wheel"],
            "R70_BINARY_SOURCE": f"R236_{label}",
            "R70_REPS": str(reps),
            "R70_OUTPUT_GATE": "1",
            "R70_REQUIRE_RESIDENCY": "0",
            "MLX_ROCM_QMM_PATH_TRACE": "1",
            "MLX_ROCM_LAYOUT_FUSED_STAGING": "1",
            "R40R_PROBE_PATH": str(PROBE),
            "R236_LABEL": label,
        }
    )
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
        reason = (
            "FOREIGN_OCCUPANT" if snapshot.get("target_occupants") else "DEVICE_FLOOR"
        )
        super().__init__(f"{reason}:{label}:{json.dumps(snapshot, sort_keys=True)}")


def on_target(occupant):
    if "error" in occupant:
        return True
    gpus = str(occupant.get("gpus", ""))
    if not gpus or gpus.upper() == "UNKNOWN":
        return True
    return bool(re.search(r"(?:^|,)\s*0\s*(?:,|$)", gpus))


def device_snapshot():
    result = {
        "target": "GPU[0]/card0",
        "source": "sysfs card0 + rocm-smi --showpids --csv",
        "total_bytes": None,
        "used_bytes": None,
        "free_bytes": None,
        "occupants": [],
        "raw_pids": "",
    }
    card = Path("/sys/class/drm/card0/device")
    try:
        total = int((card / "mem_info_vram_total").read_text())
        used = int((card / "mem_info_vram_used").read_text())
        result.update(
            {"total_bytes": total, "used_bytes": used, "free_bytes": total - used}
        )
    except (OSError, ValueError):
        pass
    try:
        proc = subprocess.run(
            [ROCM_SMI, "--showmeminfo", "vram", "--csv"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        for line in proc.stdout.splitlines():
            if line.startswith("card0,"):
                row = next(csv.reader([line]))
                if len(row) >= 3 and result["total_bytes"] is None:
                    total, used = int(row[1]), int(row[2])
                    result.update(
                        {
                            "total_bytes": total,
                            "used_bytes": used,
                            "free_bytes": total - used,
                        }
                    )
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    try:
        proc = subprocess.run(
            [ROCM_SMI, "--showpids", "--csv"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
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
            result["occupants"].append(
                {
                    "pid": int(row[0].strip('"')[3:]),
                    "process": fields[0],
                    "gpus": fields[1],
                    "vram_used_bytes": int(fields[2]),
                    "sdma_used_bytes": int(fields[3]),
                    "cu_occupancy": fields[4] if len(fields) > 4 else "UNKNOWN",
                }
            )
    except (OSError, subprocess.SubprocessError, ValueError):
        result["occupants"] = [{"error": "OCCUPANT_SNAPSHOT_UNREADABLE"}]
    result["target_occupants"] = [
        item for item in result["occupants"] if on_target(item)
    ]
    return result


def arm_specs():
    specs = [
        {
            "label": "warmup-control-phi4",
            "arm": "control",
            "face": "phi4-mini",
            "phase": "warm-up",
            "reps": 4,
            "steady_required": 3,
            "discarded": True,
        }
    ]
    for index, face in enumerate(FACES):
        order = ("candidate", "control") if index % 2 == 0 else ("control", "candidate")
        for arm in order:
            specs.append(
                {
                    "label": f"{arm}-{face}",
                    "arm": arm,
                    "face": face,
                    "phase": "paired",
                    "reps": 22,
                    "steady_required": 21,
                }
            )
    specs.append(
        {
            "label": "closing-control-phi4",
            "arm": "control",
            "face": "phi4-mini",
            "phase": "final-control",
            "reps": 22,
            "steady_required": 21,
        }
    )
    if len(specs) != 16:
        raise RuntimeError("R236_ARM_SPEC_COUNT")
    return specs


def command_for(spec):
    config = config_for(spec["arm"])
    env = base_env(config, spec["face"], spec["label"], spec.get("reps", REPS))
    command = [
        str(PY),
        str(WRAPPER),
        spec["face"],
        str(MODELS[spec["face"]]),
        str(ROOT / spec["label"]),
        "unprofiled",
    ]
    keys = (
        "R70_REPO",
        "R70_EXPECTED_SO_MD5",
        "R70_REPS",
        "R70_OUTPUT_GATE",
        "ROCR_VISIBLE_DEVICES",
        "PYTHONPATH",
        "R40R_PROBE_PATH",
        "R140_PROMPT_JSON",
        "R141_PROMPT_JSON",
    )
    return {
        "label": spec["label"],
        "command": command,
        "cwd": str(config["repo"]),
        "wheel_md5": config["wheel"],
        "model_src": str(MODELS[spec["face"]]),
        "prompt_override": env.get("R140_PROMPT_JSON"),
        "memory_floor_bytes": MEMORY_FLOOR_BYTES,
        "env": {key: env.get(key) for key in keys},
    }


def parser_self_test():
    records = [
        {
            "rep": index,
            "cache_peak": 1000,
            "evictions": 0,
            "non_cache_active_bytes": 100,
            "effective_cap": 1000,
            "resident_entries": 1,
            "card_total_bytes": 2000,
            "wall_ms": 100 + index,
            "stream_sha": "abc",
            "generated_token_ids": [1, 2],
        }
        for index in range(REPS)
    ]
    good = memory_summary(records, REPS)
    bad_records = [dict(record) for record in records]
    del bad_records[0]["generated_token_ids"]
    bad = memory_summary(bad_records, REPS)
    report = {
        "valid_case_pass": good["all_reps_present"] and good["memory_fields_present"],
        "deliberate_bad_case_refused": not (
            bad["all_reps_present"] and bad["memory_fields_present"]
        ),
        "field_removed": "generated_token_ids",
        "valid_memory_fields_present": good["memory_fields_present"],
        "bad_memory_fields_present": bad["memory_fields_present"],
        "source": "reps_data",
    }
    if not report["valid_case_pass"] or not report["deliberate_bad_case_refused"]:
        raise RuntimeError(
            "PARSER_SELF_TEST_FAIL:" + json.dumps(report, sort_keys=True)
        )
    return report


def dry_run(parser_report):
    records = []
    status, error = "PASS", None
    for spec in arm_specs():
        resolved = command_for(spec)
        snapshot = device_snapshot()
        free = snapshot.get("free_bytes")
        would_start = (
            isinstance(free, int)
            and free >= MEMORY_FLOOR_BYTES
            and not snapshot.get("target_occupants")
        )
        item = {
            "spec": spec,
            "resolved": resolved,
            "device": snapshot,
            "would_start": would_start,
        }
        records.append(item)
        log(f"R236-DRY-RUN-ARM {json.dumps(item, sort_keys=True)}")
        if not would_start:
            status = (
                "STOP_FOREIGN_OCCUPANT"
                if snapshot.get("target_occupants")
                else "STOP_DEVICE_FLOOR"
            )
            error = f"{status}:{spec['label']}"
    return {
        "status": status,
        "error": error,
        "arms": records,
        "parser_self_test": parser_report,
        "memory_floor_bytes": MEMORY_FLOOR_BYTES,
    }


def invoke(spec, order_index):
    reps = spec.get("reps", REPS)
    steady_required = spec.get("steady_required", STEADY_REQUIRED)
    label, arm, face, phase = spec["label"], spec["arm"], spec["face"], spec["phase"]
    pre = device_snapshot()
    log(f"R236-DEVICE-PRE label={label} {json.dumps(pre, sort_keys=True)}")
    if (
        not isinstance(pre.get("free_bytes"), int)
        or pre["free_bytes"] < MEMORY_FLOOR_BYTES
        or pre.get("target_occupants")
    ):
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
    started_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    arm_bound = min(ARM_BOUND_S, remaining())
    log(
        f"R236-ARM-START label={label} phase={phase} face={face} arm={arm} reps={reps} order_index={order_index} arm_bound_s={arm_bound} executed_arm_order={json.dumps(EXECUTED_ARM_ORDER)} wheel_md5={config['wheel']} probe_head={config['repo_head']} start_iso={started_iso} device_free_bytes={pre['free_bytes']} occupants={json.dumps(pre['occupants'])}"
    )
    started = time.monotonic()
    timeout_reason = None
    with log_path.open("w") as handle:
        try:
            proc = subprocess.run(
                command,
                cwd=config["repo"],
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=max(1, arm_bound),
                check=False,
            )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = 124
            timeout_reason = (
                "PER_ARM_BOUND" if arm_bound >= ARM_BOUND_S else "CARD_HARD_STOP"
            )
    elapsed = time.monotonic() - started
    end_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    produced = out / f"{face}-unprofiled.json"
    try:
        data = (
            json.loads(produced.read_text())
            if produced.exists()
            else {"complete": False, "reps": []}
        )
    except (OSError, json.JSONDecodeError):
        data = {"complete": False, "reps": [], "parse_error": "RESULT_JSON_UNREADABLE"}
    text = log_path.read_text(errors="replace")
    printed = printed_reps(text)
    reps_data = data.get("reps", [])
    memory_records = reps_data if reps_data else printed
    memory = memory_summary(memory_records, reps)
    steady = [
        record
        for record in reps_data
        if not record.get("cold") and not record.get("error")
    ]
    deaths = [record for record in reps_data if record.get("error")]
    gate = data.get("output_gate") or {}
    identity8 = gate.get("identity_8token") or gate
    identity1 = gate.get("identity_1token") or {}
    banked = BANKED["faces"][face]
    identity_checks = {
        "prompt_sha": data.get("prompt_sha256") == banked["prompt_sha256"],
        "prompt_tokens": data.get("prompt_tokens") == banked["prompt_tokens"],
        "stream_1": identity1.get("stream_sha") == banked["stream_1"],
        "stream_8": (identity8.get("stream_sha") or gate.get("stream_sha"))
        == banked["stream_8"],
        "tokens_8": (
            identity8.get("generated_token_ids") or gate.get("generated_token_ids")
        )
        == banked["tokens_8"],
        "logits": (identity8.get("logits_sha256") or gate.get("logits_sha256"))
        == banked["logits_sha256"],
    }
    provenance_checks = {
        "wheel": data.get("wheel_so_md5") == config["wheel"],
        "repo_head": data.get("repo_head") == config["repo_head"],
    }
    identity_evaluable = bool(
        identity1 and identity8 and gate.get("count") == 8 and not gate.get("error")
    )
    if not identity_evaluable:
        identity_status = "IDENTITY_UNEVALUABLE"
    elif not all(provenance_checks.values()):
        identity_status = "IDENTITY_GATE_FAIL"
    elif not all(identity_checks.values()):
        identity_status = "OUTPUT_MOVE"
    else:
        identity_status = "MATCH"
    memory_complete = memory["all_reps_present"] and memory["memory_fields_present"]
    hsa_exception = "HSA exception" in text or "HSA_STATUS_ERROR_MEMORY_FAULT" in text
    complete_arm = bool(
        rc == 0
        and not hsa_exception
        and data.get("complete") is True
        and data.get("valid") is True
        and len(reps_data) == reps
        and not deaths
        and memory_complete
    )
    walls = [
        record.get("wall_ms")
        for record in steady
        if isinstance(record.get("wall_ms"), (int, float))
    ]
    if complete_arm and len(walls) >= steady_required:
        median = statistics.median(walls)
        spread = max(walls) - min(walls)
        mad = statistics.median(abs(wall - median) for wall in walls)
    else:
        median, spread, mad = "NOT_RUN", "NOT_RUN", "NOT_RUN"
    steady_n = len(steady)
    death_list = [
        {
            "face": face,
            "rep": record.get("rep"),
            "allocation_bytes": allocation_bytes(record, text),
            "error": record.get("error"),
        }
        for record in deaths
    ]
    identity_bad = identity_status in ("IDENTITY_UNEVALUABLE", "IDENTITY_GATE_FAIL")
    failed_arm = bool(
        rc != 0 or hsa_exception or deaths or not complete_arm or identity_bad
    )
    incomplete_reasons = []
    if rc != 0:
        incomplete_reasons.append(f"RC_{rc}")
    if timeout_reason:
        incomplete_reasons.append(timeout_reason)
    if hsa_exception:
        incomplete_reasons.append("HSA_EXCEPTION")
    if not data.get("complete") or not data.get("valid"):
        incomplete_reasons.append("RESULT_NOT_COMPLETE")
    if len(reps_data) != reps:
        incomplete_reasons.append("REPETITION_COUNT")
    if not memory_complete:
        incomplete_reasons.append("MEMORY_RECORDS")
    if deaths:
        incomplete_reasons.append("ALLOCATION_DEATH")
    if not identity_evaluable:
        incomplete_reasons.append("IDENTITY_UNEVALUABLE")
    if identity_status == "IDENTITY_UNEVALUABLE":
        face_status = "IDENTITY_UNEVALUABLE"
    elif identity_status == "IDENTITY_GATE_FAIL":
        face_status = "IDENTITY_GATE_FAIL"
    elif deaths:
        face_status = "MEASURED_WITH_DEATH"
    elif not complete_arm or steady_n < steady_required:
        face_status = "UNVERIFIED"
    else:
        face_status = "MEASURED"
    post = None
    last_walls = [record.get("wall_ms") for record in memory_records[-3:]]
    if failed_arm:
        post = device_snapshot()
        log(
            f"R236-POST-FAULT label={label} device={json.dumps(post, sort_keys=True)} last_three_walls_ms={json.dumps(last_walls)} hsa_exception={hsa_exception}"
        )
    data.update(
        {
            "label": label,
            "phase": phase,
            "face": face,
            "arm": arm,
            "order_index": order_index,
            "rc": rc,
            "start_iso": started_iso,
            "end_iso": end_iso,
            "elapsed_s": elapsed,
            "arm_bound_s": arm_bound,
            "timeout_reason": timeout_reason,
            "wheel_md5": config["wheel"],
            "source_head": config["build_head"],
            "repo_head": config["repo_head"],
            "probe_head": config["repo_head"],
            "library_md5": md5_file(config["lib"]),
            "median_ms": median,
            "spread_ms": spread,
            "median_absolute_deviation_ms": mad,
            "discarded": bool(spec.get("discarded")),
            "statistic_included": not bool(spec.get("discarded")),
            "banked_logits_reproduced": identity_checks["logits"],
            "steady_n": steady_n,
            "death_list": death_list,
            "identity": {
                "status": identity_status,
                "evaluable": identity_evaluable,
                "checks": identity_checks,
                "provenance_checks": provenance_checks,
                "output_move": face if identity_status == "OUTPUT_MOVE" else None,
            },
            "memory": memory,
            "complete_arm": complete_arm,
            "face_status": face_status,
            "incomplete_reasons": incomplete_reasons,
            "failed_arm": failed_arm,
            "hsa_exception": hsa_exception,
            "device_pre_arm": pre,
            "device_post_fault": post,
            "last_three_walls_ms": last_walls,
            "run_form": data.get("job_form"),
            "generated_token_ids": gate.get("generated_token_ids"),
            "stream_sha": gate.get("stream_sha"),
            "logits_sha256": gate.get("logits_sha256"),
        }
    )
    per_rep = [
        {
            key: record.get(key)
            for key in (
                "rep",
                "wall_ms",
                "stream_sha",
                "generated_token_ids",
                "cache_peak",
                "effective_cap",
                "evictions",
                "non_cache_active_bytes",
                "resident_entries",
                "cold",
                "error",
            )
        }
        for record in memory_records
    ]
    log(f"R236-PER-REP label={label} records={json.dumps(per_rep, sort_keys=True)}")
    data["result_sha256"] = result_digest(data)
    produced.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    result_path = results / f"{label}.json"
    result_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    record = {
        key: data.get(key)
        for key in (
            "label",
            "phase",
            "face",
            "arm",
            "order_index",
            "rc",
            "start_iso",
            "end_iso",
            "elapsed_s",
            "arm_bound_s",
            "timeout_reason",
            "steady_n",
            "median_ms",
            "spread_ms",
            "median_absolute_deviation_ms",
            "discarded",
            "statistic_included",
            "banked_logits_reproduced",
            "death_list",
            "identity",
            "memory",
            "wheel_md5",
            "source_head",
            "repo_head",
            "probe_head",
            "result_sha256",
            "complete_arm",
            "face_status",
            "incomplete_reasons",
            "failed_arm",
            "hsa_exception",
            "device_pre_arm",
            "device_post_fault",
            "last_three_walls_ms",
            "prompt_sha256",
            "prompt_tokens",
            "generated_token_ids",
            "stream_sha",
            "logits_sha256",
        )
    }
    record["result_path"] = str(result_path)
    log(f"R236-ARM-SUMMARY {json.dumps(record, sort_keys=True)}")
    return record


def preflight(banked):
    if ROOT.exists():
        raise RuntimeError(f"prior output present: {ROOT}")
    for path in (
        PY,
        PROBE,
        WRAPPER,
        BANKED_FILE,
        *MODELS.values(),
        *PROMPT_OVERRIDES.values(),
    ):
        if not path.exists():
            raise RuntimeError(f"missing={path}")
    for arm in ("candidate", "control"):
        config = config_for(arm)
        if md5_file(config["lib"]) != config["wheel"]:
            raise RuntimeError(f"WHEEL_MISMATCH arm={arm}")
        actual = subprocess.check_output(
            ["git", "-C", str(config["repo"]), "rev-parse", "HEAD"], text=True
        ).strip()
        if (
            actual != config["repo_head"]
            or subprocess.check_output(
                ["git", "-C", str(config["repo"]), "status", "--porcelain"], text=True
            ).strip()
        ):
            raise RuntimeError(f"SOURCE_STATE_MISMATCH arm={arm} actual={actual}")
    if not set(FACES).issubset(banked["faces"]):
        raise RuntimeError("BANKED_FACE_SET_MISMATCH")


def comparison_for(face, pair):
    control = next(item for item in pair if item["arm"] == "control")
    candidate = next(item for item in pair if item["arm"] == "candidate")
    banked = BANKED["faces"][face]
    banked_wall = banked["banked_wall_ms"]
    control_median = control["median_ms"]
    candidate_median = candidate["median_ms"]
    measured = all(
        isinstance(value, (int, float)) for value in (control_median, candidate_median)
    )
    if measured:
        candidate_ratio = candidate_median / banked_wall
        control_ratio = control_median / banked_wall
        delta = candidate_median - control_median
        delta_percent = delta / control_median * 100 if control_median else "NOT_RUN"
    else:
        candidate_ratio = control_ratio = delta = delta_percent = "NOT_RUN"
    deaths = control["death_list"] + candidate["death_list"]
    incomplete = [item["label"] for item in pair if not item["complete_arm"]]
    identity_bad = [
        item["label"]
        for item in pair
        if item["identity"]["status"] in ("IDENTITY_UNEVALUABLE", "IDENTITY_GATE_FAIL")
    ]
    control_reproduces = control["logits_sha256"] == banked["logits_sha256"]
    if deaths:
        pair_status = "DEATH"
    elif incomplete:
        pair_status = "UNVERIFIED"
    elif identity_bad:
        pair_status = "IDENTITY_GATE_FAIL"
    elif not control_reproduces:
        pair_status = "CONTROL_LOGITS_MOVE"
    elif any(item["identity"]["status"] == "OUTPUT_MOVE" for item in pair):
        pair_status = "OUTPUT_MOVE"
    elif measured:
        pair_status = "MEASURED"
    else:
        pair_status = "UNVERIFIED"
    summary = {
        "face": face,
        "executed_order": [item["arm"] for item in pair],
        "control_median_ms": control_median,
        "candidate_median_ms": candidate_median,
        "banked_wall_ms": banked_wall,
        "control_over_bank_ratio": control_ratio,
        "candidate_over_bank_ratio": candidate_ratio,
        "candidate_minus_control_delta_ms": delta,
        "candidate_delta_percent_of_control": delta_percent,
        "control_spread_ms": control["spread_ms"],
        "candidate_spread_ms": candidate["spread_ms"],
        "control_steady_n": control["steady_n"],
        "candidate_steady_n": candidate["steady_n"],
        "death_list": deaths,
        "incomplete_arms": incomplete,
        "identity_gate_fail_arms": identity_bad,
        "control_logits_sha256": control["logits_sha256"],
        "candidate_logits_sha256": candidate["logits_sha256"],
        "control_reproduces_banked_logits": control_reproduces,
        "candidate_reproduces_banked_logits": candidate["logits_sha256"]
        == banked["logits_sha256"],
        "comparison_valid": not deaths
        and not incomplete
        and not identity_bad
        and control_reproduces,
        "control_wheel_md5": control["wheel_md5"],
        "candidate_wheel_md5": candidate["wheel_md5"],
        "pair_status": pair_status,
    }
    return summary


def main():
    global SESSION_LOG, BANKED, EXECUTED_ARM_ORDER
    BANKED = json.loads(BANKED_FILE.read_text())
    preflight(BANKED)
    parser_report = parser_self_test()
    ROOT.mkdir(parents=True)
    SESSION_LOG = ROOT / "session.log"
    EXECUTED_ARM_ORDER = []
    (ROOT / "run-plan.json").write_text(
        json.dumps(
            {
                "start_iso": START_ISO,
                "cap_s": CAP_S,
                "arm_bound_s": ARM_BOUND_S,
                "session_abort": "FIRST_FAILED_ARM",
                "memory_floor_bytes": MEMORY_FLOOR_BYTES,
                "occupant_scope": "TARGET_CARD_ONLY",
                "faces": FACES,
                "expected_arms": 16,
                "warmup": "DISCARDED_4_REPS_3_STEADY",
                "paired_arms": "22_REPS_21_STEADY",
                "closing_control": "22_REPS_21_STEADY_SEPARATE",
                "steady_count_rule": "FEWER_THAN_15_STEADY_REPS_IS_UNVERIFIED",
                "instrument": "OFF",
                "build": "REUSED",
                "candidate_wheel": CANDIDATE_WHEEL,
                "candidate_build_head": CANDIDATE_BUILD_HEAD,
                "candidate_probe_head": CANDIDATE_PROBE_HEAD,
                "control_wheel": CONTROL_WHEEL,
                "control_head": CONTROL_HEAD,
                "banked_file": str(BANKED_FILE),
                "wrapper_md5": md5_file(WRAPPER),
                "probe_md5": md5_file(PROBE),
                "denominator_label": "GRADED_BOARD_PREFILL_PAIRED_R236",
                "decode": "FROZEN",
                "percentage": "NOT_RUN",
                "attention_class": "NOT_RUN",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    log(f"R236-PARSER-SELFTEST {json.dumps(parser_report, sort_keys=True)}")
    dry = dry_run(parser_report)
    (ROOT / "dry-run.json").write_text(json.dumps(dry, indent=2, sort_keys=True) + "\n")
    if dry["status"] != "PASS":
        done_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        analysis = {
            "status": dry["status"],
            "error": dry["error"],
            "session_started": False,
            "dry_run": dry,
            "parser_self_test": parser_report,
            "runs": [],
            "executed_arm_order": [],
            "denominator_label": "GRADED_BOARD_PREFILL_PAIRED_R236",
            "percentage": "NOT_RUN",
            "anchor_percentage": "NOT_RUN",
            "attention_class": {"status": "NOT_RUN"},
            "decode": "FROZEN",
            "build": "REUSED",
            "pr": "UNCHANGED",
            "anchor": "UNCHANGED",
            "vllm": "UNTOUCHED",
            "done_iso": done_iso,
        }
        (ROOT / "analysis.json").write_text(
            json.dumps(analysis, indent=2, sort_keys=True) + "\n"
        )
        log(
            f"R236-RESULT {json.dumps({'status': analysis['status'], 'error': analysis['error'], 'session_started': False}, sort_keys=True)}"
        )
        return 1
    lock = (AHOME / "gpu.lock.1").open("a")
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("GPU_LOCK")
        lock.write("r236-seven-face-paired-board\n")
        lock.flush()
        log(
            f"R236-SESSION-START iso={START_ISO} cap_s={CAP_S} arm_bound_s={ARM_BOUND_S} first_failed_arm_abort=true occupant_scope=TARGET_CARD_ONLY faces={json.dumps(FACES)}"
        )
        runs, face_pairs, unverified_faces = [], [], []
        (
            failed_arms,
            refused_arms,
            incomplete_arms,
            identity_gate_fail_arms,
            void_pairs,
        ) = (
            [],
            [],
            [],
            [],
            [],
        )
        death_faces, death_list_by_face = set(), {}
        executed_face_order = []
        stop_reason = None
        board_complete = False
        status = "GATE_FAIL"
        pair, pair_face = [], None
        phi4_agreement = {"status": "NOT_RUN"}

        def note_unverified(face, reason, records):
            if not any(item["face"] == face for item in unverified_faces):
                unverified_faces.append(
                    {
                        "face": face,
                        "reason": reason,
                        "death_list": [
                            death
                            for record in records
                            for death in record["death_list"]
                        ],
                        "steady_n": {
                            record["label"]: record["steady_n"] for record in records
                        },
                    }
                )

        try:
            for order_index, spec in enumerate(arm_specs(), 1):
                if remaining() <= 0:
                    stop_reason = "CARD_HARD_STOP"
                    break
                face = spec["face"]
                if spec["phase"] == "paired" and face != pair_face:
                    pair, pair_face = [], face
                if face not in executed_face_order:
                    executed_face_order.append(face)
                try:
                    record = invoke(spec, order_index)
                except ArmStartRefused as exc:
                    refused_arms.append(
                        {"label": exc.label, "device": exc.snapshot, "error": str(exc)}
                    )
                    stop_reason = str(exc)
                    break
                runs.append(record)
                if record["death_list"]:
                    death_faces.add(face)
                    death_list_by_face.setdefault(face, []).extend(record["death_list"])
                if not record["complete_arm"]:
                    incomplete_arms.append(record["label"])
                if record["identity"]["status"] in (
                    "IDENTITY_UNEVALUABLE",
                    "IDENTITY_GATE_FAIL",
                ):
                    identity_gate_fail_arms.append(record["label"])
                if spec["phase"] == "paired":
                    pair.append(record)
                    if len(pair) == 2:
                        summary = comparison_for(face, pair)
                        control = next(
                            item for item in pair if item["arm"] == "control"
                        )
                        candidate = next(
                            item for item in pair if item["arm"] == "candidate"
                        )
                        summary["control_mad_ms"] = control[
                            "median_absolute_deviation_ms"
                        ]
                        summary["candidate_mad_ms"] = candidate[
                            "median_absolute_deviation_ms"
                        ]
                        steady_ok = all(item["steady_n"] >= 15 for item in pair)
                        summary["steady_count_status"] = (
                            "PASS" if steady_ok else "UNVERIFIED"
                        )
                        if not steady_ok:
                            summary["pair_status"] = "UNVERIFIED"
                            summary["unverified_reason"] = "STEADY_COUNT_BELOW_15"
                            note_unverified(face, "STEADY_COUNT_BELOW_15", pair)
                            if face not in void_pairs:
                                void_pairs.append(face)
                        if not summary["comparison_valid"]:
                            if face not in void_pairs:
                                void_pairs.append(face)
                            note_unverified(face, "COMPARISON_INVALID", pair)
                        face_pairs.append(summary)
                        log(f"R236-FACE-SUMMARY {json.dumps(summary, sort_keys=True)}")
                if record["failed_arm"]:
                    failed_arms.append(record["label"])
                    note_unverified(face, "FIRST_FAILED_ARM", [record])
                    stop_reason = f"FIRST_FAILED_ARM:{record['label']}"
                if len(death_faces) >= 3 and stop_reason is None:
                    stop_reason = "THREE_ALLOCATION_DEATH_FACES"
                if stop_reason:
                    break
            if len(runs) == 16 and not stop_reason:
                face_control = next(
                    (
                        item
                        for item in runs
                        if item["face"] == "phi4-mini"
                        and item["arm"] == "control"
                        and item["phase"] == "paired"
                    ),
                    None,
                )
                closing = next(
                    (item for item in runs if item["label"] == "closing-control-phi4"),
                    None,
                )
                if (
                    face_control
                    and closing
                    and all(
                        isinstance(item["median_ms"], (int, float))
                        for item in (face_control, closing)
                    )
                ):
                    phi4_agreement = {
                        "status": "MEASURED",
                        "face_control_label": face_control["label"],
                        "closing_control_label": closing["label"],
                        "face_control_median_ms": face_control["median_ms"],
                        "closing_control_median_ms": closing["median_ms"],
                        "agreement_percent": (
                            abs(closing["median_ms"] - face_control["median_ms"])
                            / face_control["median_ms"]
                            * 100
                            if face_control["median_ms"]
                            else "NOT_RUN"
                        ),
                        "face_control_spread_ms": face_control["spread_ms"],
                        "closing_control_spread_ms": closing["spread_ms"],
                        "face_control_mad_ms": face_control[
                            "median_absolute_deviation_ms"
                        ],
                        "closing_control_mad_ms": closing[
                            "median_absolute_deviation_ms"
                        ],
                        "face_control_steady_n": face_control["steady_n"],
                        "closing_control_steady_n": closing["steady_n"],
                        "never_averaged": True,
                    }
                    log(
                        f"R236-PHI4-CONTROL-AGREEMENT {json.dumps(phi4_agreement, sort_keys=True)}"
                    )
            board_complete = (
                len(runs) == 16
                and len(face_pairs) == len(FACES)
                and not stop_reason
                and not failed_arms
                and not refused_arms
                and not unverified_faces
                and not incomplete_arms
                and not identity_gate_fail_arms
                and not void_pairs
                and not death_faces
                and phi4_agreement.get("status") == "MEASURED"
            )
            if board_complete:
                status = "COMPLETE"
        except Exception as exc:  # noqa: BLE001
            stop_reason = f"{type(exc).__name__}: {exc}"
            board_complete = False
            status = "GATE_FAIL"
            log(traceback.format_exc())
        done_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        elapsed = time.monotonic() - START_MONO
        log(
            f"R236-SESSION-DONE iso={done_iso} elapsed_s={elapsed:.6f} executed_face_order={json.dumps(executed_face_order)} executed_arm_order={json.dumps(EXECUTED_ARM_ORDER)}"
        )
        analysis = {
            "status": status,
            "error": stop_reason,
            "session_started": True,
            "session": {
                "start_iso": START_ISO,
                "done_iso": done_iso,
                "elapsed_s": elapsed,
                "executed_face_order": executed_face_order,
                "executed_arm_order": EXECUTED_ARM_ORDER,
            },
            "runs": runs,
            "face_pairs": face_pairs,
            "unverified_faces": unverified_faces,
            "failed_arms": failed_arms,
            "refused_arms": refused_arms,
            "incomplete_arms": incomplete_arms,
            "identity_gate_fail_arms": identity_gate_fail_arms,
            "void_pairs": void_pairs,
            "death_faces": sorted(death_faces),
            "death_list_by_face": death_list_by_face,
            "phi4_control_agreement": phi4_agreement,
            "dry_run": dry,
            "parser_self_test": parser_report,
            "phase_elapsed_s": {
                "candidate": sum(
                    item["elapsed_s"] for item in runs if item["arm"] == "candidate"
                ),
                "control": sum(
                    item["elapsed_s"] for item in runs if item["arm"] == "control"
                ),
                "warmup": sum(
                    item["elapsed_s"] for item in runs if item["phase"] == "warm-up"
                ),
                "closing": sum(
                    item["elapsed_s"]
                    for item in runs
                    if item["phase"] == "final-control"
                ),
                "session": elapsed,
            },
            "denominator_label": "GRADED_BOARD_PREFILL_PAIRED_R236",
            "percentage": "NOT_RUN",
            "anchor_percentage": "NOT_RUN",
            "attention_class": {
                "status": "NOT_RUN",
                "reason": "unprofiled; class attribution declared unavailable",
            },
            "decode": "FROZEN",
            "build": "REUSED",
            "pr": "UNCHANGED",
            "anchor": "UNCHANGED",
            "vllm": "UNTOUCHED",
            "cap_s": CAP_S,
            "arm_bound_s": ARM_BOUND_S,
            "memory_floor_bytes": MEMORY_FLOOR_BYTES,
            "session_abort": "FIRST_FAILED_ARM",
            "steady_count_rule": "FEWER_THAN_15_STEADY_REPS_IS_UNVERIFIED",
            "memory_limit_change": "NONE",
            "elapsed_s": elapsed,
            "board_complete": board_complete,
            "expected_arms": 16,
            "actual_arms": len(runs),
            "standing_control": "DISCARDED_WARMUP_AND_CLOSING_CONTROL_REPEAT_NEVER_AVERAGED",
        }
        (ROOT / "analysis.json").write_text(
            json.dumps(analysis, indent=2, sort_keys=True) + "\n"
        )
        log(
            f"R236-RESULT {json.dumps({'status': status, 'error': stop_reason, 'elapsed_s': elapsed, 'board_complete': board_complete, 'actual_arms': len(runs)}, sort_keys=True)}"
        )
        return 0 if status == "COMPLETE" else 1
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
