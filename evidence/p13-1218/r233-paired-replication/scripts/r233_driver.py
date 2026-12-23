#!/usr/bin/env python3
"""R233 paired seven-face prefill board with strict completion gates."""

import fcntl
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
REPO = Path(os.environ.get("R233_CANDIDATE_REPO", "/var/tmp/r230-lane"))
ROOT = Path(os.environ.get("R233_RUN_ROOT", "/var/tmp/r233-runs"))
CONTROL_REPO = Path(os.environ.get("R233_CONTROL_REPO", str(AHOME / "r72-pr-control-20261222")))
CANDIDATE_PYROOT = Path(os.environ.get("R233_CANDIDATE_PYROOT", str(REPO / "python")))
CONTROL_PYROOT = Path(os.environ.get("R233_CONTROL_PYROOT", str(AHOME / "r72-pr-target-20261221")))
PY = AHOME / ".venvs/mlx-rocm-p13/bin/python"
PROBE = Path(os.environ.get("R233_PROBE", str(REPO / "evidence/p13-1218/r87-attempt1/r70_probe.py")))
WRAPPER = Path(os.environ.get("R233_WRAPPER", str(SCRIPT_DIR / "prompt_override_runner.py")))
BANKED_FILE = Path(os.environ.get("R233_BANKED_FILE", str(SCRIPT_DIR.parent / "banked-board.json")))
CANDIDATE_WHEEL = "2c9dfd4e5611b5defd39e3d745d4c95d"
CANDIDATE_BUILD_HEAD = "25fb6c5091e9fed0d2beae8a1b774bba15e55cca"
CANDIDATE_PROBE_HEAD = "17b7e4953e37187595d783d51704f4fb879998e1"
CONTROL_WHEEL = "637ff91e27b1ed966bec41335bd6e674"
CONTROL_HEAD = "ff7bb2589018cc079e375d65d5d44e89dc19fffc"
FACES = ["phi4-mini", "gemma-4-e4b", "nemotron-e4b", "qwen35-4b", "llama32-3b", "mistral-7b", "llama31-8b"]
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
CAP_S = float(os.environ.get("R233_CAP_S", "480"))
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
    if arm == "candidate":
        return {
            "repo": REPO, "pyroot": CANDIDATE_PYROOT, "wheel": CANDIDATE_WHEEL,
            "repo_head": CANDIDATE_PROBE_HEAD, "build_head": CANDIDATE_BUILD_HEAD,
            "lib": REPO / "python/mlx/lib/libmlx.so",
        }
    return {
        "repo": CONTROL_REPO, "pyroot": CONTROL_PYROOT, "wheel": CONTROL_WHEEL,
        "repo_head": CONTROL_HEAD, "build_head": CONTROL_HEAD,
        "lib": CONTROL_PYROOT / "mlx/lib/libmlx.so",
    }


def base_env(config, face, label, reps):
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("MLX_ROCM_") or key.startswith("MLX_HIPBLASLT_"):
            env.pop(key, None)
    for key in ("FA_PROFILE", "R216_INSTRUMENT", "MLX_COUNT_COPIES", "R140_PROMPT_JSON", "R141_PROMPT_JSON"):
        env.pop(key, None)
    env.update({
        "HOME": str(AHOME), "TMPDIR": "/var/tmp", "XDG_CACHE_HOME": "/var/tmp/cache",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1", "ROCR_VISIBLE_DEVICES": "0",
        "PYTHONPATH": f"{config['pyroot']}:{AHOME}/.venvs/mlx-rocm-p13/lib/python3.14/site-packages",
        "R70_REPO": str(config["repo"]), "R70_EXPECTED_SO_MD5": config["wheel"],
        "R70_BINARY_SOURCE": f"R233_{label}", "R70_REPS": str(reps), "R70_OUTPUT_GATE": "1",
        "R70_REQUIRE_RESIDENCY": "0", "MLX_ROCM_QMM_PATH_TRACE": "1",
        "MLX_ROCM_LAYOUT_FUSED_STAGING": "1", "R40R_PROBE_PATH": str(PROBE), "R233_LABEL": label,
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


def invoke(label, arm, face, order_index, phase="paired"):
    if remaining() <= 0:
        raise RuntimeError("CARD_HARD_STOP")
    config = config_for(arm)
    out = ROOT / label
    results = ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    log_path = ROOT / f"{label}.log"
    env = base_env(config, face, label, REPS)
    command = [str(PY), str(WRAPPER), face, str(MODELS[face]), str(out), "unprofiled"]
    EXECUTED_ARM_ORDER.append(f"{order_index}:{arm}:{face}")
    started_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    log(f"R233-ARM-START label={label} phase={phase} face={face} arm={arm} reps={REPS} order_index={order_index} executed_arm_order={json.dumps(EXECUTED_ARM_ORDER)} wheel_md5={config['wheel']} probe_head={config['repo_head']} start_iso={started_iso}")
    started = time.monotonic()
    with log_path.open("w") as handle:
        try:
            proc = subprocess.run(command, cwd=config["repo"], env=env, stdout=handle, stderr=subprocess.STDOUT, timeout=max(1, remaining()))
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = 124
    elapsed = time.monotonic() - started
    end_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    produced = out / f"{face}-unprofiled.json"
    try:
        data = json.loads(produced.read_text()) if produced.exists() else {"complete": False, "reps": []}
    except (OSError, json.JSONDecodeError):
        data = {"complete": False, "reps": [], "parse_error": "RESULT_JSON_UNREADABLE"}
    text = log_path.read_text(errors="replace")
    printed = printed_reps(text)
    memory = memory_summary(printed, REPS)
    reps_data = data.get("reps", [])
    steady = [record for record in reps_data if not record.get("cold") and not record.get("error")]
    deaths = [record for record in reps_data if record.get("error")]
    gate = data.get("output_gate") or {}
    identity8 = gate.get("identity_8token") or gate
    identity1 = gate.get("identity_1token") or {}
    banked = BANKED["faces"][face]
    identity_checks = {
        "prompt_sha": data.get("prompt_sha256") == banked["prompt_sha256"],
        "prompt_tokens": data.get("prompt_tokens") == banked["prompt_tokens"],
        "stream_1": identity1.get("stream_sha") == banked["stream_1"],
        "stream_8": (identity8.get("stream_sha") or gate.get("stream_sha")) == banked["stream_8"],
        "tokens_8": (identity8.get("generated_token_ids") or gate.get("generated_token_ids")) == banked["tokens_8"],
        "logits": (identity8.get("logits_sha256") or gate.get("logits_sha256")) == banked["logits_sha256"],
    }
    provenance_checks = {
        "wheel": data.get("wheel_so_md5") == config["wheel"],
        "repo_head": data.get("repo_head") == config["repo_head"],
    }
    identity_evaluable = bool(identity1 and identity8 and gate.get("count") == 8 and not gate.get("error"))
    if not identity_evaluable:
        identity_status = "IDENTITY_UNEVALUABLE"
    elif not all(provenance_checks.values()):
        identity_status = "IDENTITY_GATE_FAIL"
    elif not all(identity_checks.values()):
        identity_status = "OUTPUT_MOVE"
    else:
        identity_status = "MATCH"
    memory_complete = memory["all_reps_present"] and memory["memory_fields_present"]
    complete_arm = bool(
        rc == 0 and data.get("complete") is True and data.get("valid") is True
        and len(reps_data) == REPS and not deaths and memory_complete
    )
    walls = [record.get("wall_ms") for record in steady if isinstance(record.get("wall_ms"), (int, float))]
    if complete_arm and len(walls) >= STEADY_REQUIRED:
        median = statistics.median(walls)
        spread = max(walls) - min(walls)
    else:
        median, spread = "NOT_RUN", "NOT_RUN"
    steady_n = len(steady)
    death_list = [{"face": face, "rep": record.get("rep"), "allocation_bytes": allocation_bytes(record, text), "error": record.get("error")} for record in deaths]
    incomplete_reasons = []
    if rc != 0:
        incomplete_reasons.append(f"RC_{rc}")
    if not data.get("complete") or not data.get("valid"):
        incomplete_reasons.append("RESULT_NOT_COMPLETE")
    if len(reps_data) != REPS:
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
    elif not complete_arm or steady_n < STEADY_REQUIRED:
        face_status = "UNVERIFIED"
    else:
        face_status = "MEASURED"
    data.update({
        "label": label, "phase": phase, "face": face, "arm": arm, "order_index": order_index,
        "rc": rc, "start_iso": started_iso, "end_iso": end_iso, "elapsed_s": elapsed,
        "wheel_md5": config["wheel"], "source_head": config["build_head"], "repo_head": config["repo_head"],
        "probe_head": config["repo_head"], "library_md5": md5_file(config["lib"]),
        "median_ms": median, "spread_ms": spread, "steady_n": steady_n, "death_list": death_list,
        "identity": {"status": identity_status, "evaluable": identity_evaluable, "checks": identity_checks, "provenance_checks": provenance_checks, "output_move": face if identity_status == "OUTPUT_MOVE" else None},
        "memory": memory, "complete_arm": complete_arm, "face_status": face_status,
        "incomplete_reasons": incomplete_reasons, "run_form": data.get("job_form"),
        "generated_token_ids": gate.get("generated_token_ids"), "stream_sha": gate.get("stream_sha"),
        "logits_sha256": gate.get("logits_sha256"),
    })
    if face == "phi4-mini" and arm == "candidate":
        data["phi4_candidate_per_rep"] = [
            {"rep": record.get("rep"), "wall_ms": record.get("wall_ms"), "stream_sha": record.get("stream_sha"), "generated_token_ids": record.get("generated_token_ids"), "cold": record.get("cold"), "error": record.get("error")}
            for record in reps_data
        ]
    data["result_sha256"] = result_digest(data)
    produced.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    result_path = results / f"{label}.json"
    result_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    record = {key: data.get(key) for key in (
        "label", "phase", "face", "arm", "order_index", "rc", "start_iso", "end_iso", "elapsed_s",
        "steady_n", "median_ms", "spread_ms", "death_list", "identity", "memory", "wheel_md5",
        "source_head", "repo_head", "probe_head", "result_sha256", "complete_arm", "face_status",
        "incomplete_reasons", "phi4_candidate_per_rep", "prompt_sha256", "prompt_tokens", "generated_token_ids", "stream_sha", "logits_sha256")}
    record["result_path"] = str(result_path)
    log(f"R233-ARM-SUMMARY {json.dumps(record, sort_keys=True)}")
    return record


def preflight(banked):
    if ROOT.exists():
        raise RuntimeError(f"prior output present: {ROOT}")
    for path in (PY, PROBE, WRAPPER, BANKED_FILE, *MODELS.values(), *PROMPT_OVERRIDES.values()):
        if not path.exists():
            raise RuntimeError(f"missing={path}")
    for arm in ("candidate", "control"):
        config = config_for(arm)
        if md5_file(config["lib"]) != config["wheel"]:
            raise RuntimeError(f"WHEEL_MISMATCH arm={arm}")
        actual = subprocess.check_output(["git", "-C", str(config["repo"]), "rev-parse", "HEAD"], text=True).strip()
        if actual != config["repo_head"] or subprocess.check_output(["git", "-C", str(config["repo"]), "status", "--porcelain"], text=True).strip():
            raise RuntimeError(f"SOURCE_STATE_MISMATCH arm={arm} actual={actual}")
    if set(banked["faces"]) != set(FACES):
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
    elif any(item["identity"]["status"] == "OUTPUT_MOVE" for item in pair):
        pair_status = "OUTPUT_MOVE"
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
    }
    return summary


def main():
    global SESSION_LOG, BANKED, EXECUTED_ARM_ORDER
    BANKED = json.loads(BANKED_FILE.read_text())
    preflight(BANKED)
    ROOT.mkdir(parents=True)
    SESSION_LOG = ROOT / "session.log"
    EXECUTED_ARM_ORDER = []
    (ROOT / "run-plan.json").write_text(json.dumps({
        "start_iso": START_ISO, "cap_s": CAP_S, "hard_stop_s": 480, "expected_card_s": "108-115",
        "faces": FACES, "reps_per_arm": REPS, "steady_reps_required": STEADY_REQUIRED,
        "cold_excluded": 1, "alternation": "candidate-first on odd faces, control-first on even faces",
        "drift_bracket": "extra control before phi4 candidate, base control after candidate, extra control last",
        "expected_arms": 16, "deviation_cap": "NONE", "instrument": "OFF", "build": "REUSED",
        "candidate_wheel": CANDIDATE_WHEEL, "candidate_build_head": CANDIDATE_BUILD_HEAD,
        "candidate_probe_head": CANDIDATE_PROBE_HEAD, "control_wheel": CONTROL_WHEEL,
        "control_head": CONTROL_HEAD, "banked_file": str(BANKED_FILE), "wrapper_md5": md5_file(WRAPPER),
        "probe_md5": md5_file(PROBE), "denominator_label": "GRADED_BOARD_PREFILL_PAIRED_SESSION2",
        "decode": "FROZEN", "percentage": "NOT_RUN", "attention_class": "NOT_RUN",
    }, indent=2, sort_keys=True) + "\n")
    lock = (AHOME / "gpu.lock.1").open("a")
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("GPU_LOCK")
        lock.write("r233-paired-replication-with-phi4-drift\n")
        lock.flush()
        log(f"R233-SESSION-START iso={START_ISO} cap_s={CAP_S} faces={json.dumps(FACES)} expected_arms=16 drift=before,after,last")
        runs, face_pairs, executed_face_order = [], [], []
        death_faces, incomplete_arms, identity_gate_fail_arms, void_pairs = set(), [], [], []
        drift_controls = []
        stop_reason = None
        board_complete = False
        status = "GATE_FAIL"
        try:
            for index, face in enumerate(FACES):
                if remaining() <= 0:
                    stop_reason = "CARD_HARD_STOP"
                    break
                executed_face_order.append(face)
                order = ("candidate", "control") if index % 2 == 0 else ("control", "candidate")
                log(f"R233-FACE-START face={face} scheduled_order={json.dumps(order)} index={index + 1}")
                pair = []
                if face == "phi4-mini":
                    before = invoke("control-phi4-drift-before", "control", face, len(EXECUTED_ARM_ORDER) + 1, phase="drift-before")
                    runs.append(before)
                    drift_controls.append({"position": "before", "record": before})
                    if before["death_list"]:
                        death_faces.add(face)
                    if not before["complete_arm"]:
                        incomplete_arms.append(before["label"])
                    if before["identity"]["status"] in ("IDENTITY_UNEVALUABLE", "IDENTITY_GATE_FAIL"):
                        identity_gate_fail_arms.append(before["label"])
                        stop_reason = f"{before['identity']['status']}:{before['label']}"
                        break
                    if not before["complete_arm"] and not before["death_list"]:
                        stop_reason = f"INCOMPLETE_ARM:{before['label']}:{json.dumps(before['incomplete_reasons'], sort_keys=True)}"
                        break
                for arm in order:
                    record = invoke(f"{arm}-{face}", arm, face, len(EXECUTED_ARM_ORDER) + 1)
                    runs.append(record)
                    pair.append(record)
                    if face == "phi4-mini" and arm == "control":
                        drift_controls.append({"position": "after", "record": record})
                    if record["death_list"]:
                        death_faces.add(face)
                    if not record["complete_arm"]:
                        incomplete_arms.append(record["label"])
                    if record["identity"]["status"] in ("IDENTITY_UNEVALUABLE", "IDENTITY_GATE_FAIL"):
                        identity_gate_fail_arms.append(record["label"])
                        stop_reason = f"{record['identity']['status']}:{record['label']}"
                        break
                    if not record["complete_arm"] and not record["death_list"]:
                        stop_reason = f"INCOMPLETE_ARM:{record['label']}:{json.dumps(record['incomplete_reasons'], sort_keys=True)}"
                        break
                    if remaining() <= 0:
                        stop_reason = "CARD_HARD_STOP"
                        break
                if len(pair) == 2:
                    summary = comparison_for(face, pair)
                    face_pairs.append(summary)
                    if not summary["comparison_valid"]:
                        void_pairs.append(face)
                    log(f"R233-FACE-SUMMARY {json.dumps(summary, sort_keys=True)}")
                if stop_reason:
                    break
                if len(death_faces) >= 3:
                    stop_reason = "THREE_ALLOCATION_DEATH_FACES"
                    break
            if stop_reason is None and len(face_pairs) == len(FACES):
                last = invoke("control-phi4-drift-last", "control", "phi4-mini", len(EXECUTED_ARM_ORDER) + 1, phase="drift-last")
                runs.append(last)
                drift_controls.append({"position": "last", "record": last})
                if last["death_list"]:
                    death_faces.add("phi4-mini")
                if not last["complete_arm"]:
                    incomplete_arms.append(last["label"])
                if last["identity"]["status"] in ("IDENTITY_UNEVALUABLE", "IDENTITY_GATE_FAIL"):
                    identity_gate_fail_arms.append(last["label"])
                    stop_reason = f"{last['identity']['status']}:{last['label']}"
                elif not last["complete_arm"] and not last["death_list"]:
                    stop_reason = f"INCOMPLETE_ARM:{last['label']}:{json.dumps(last['incomplete_reasons'], sort_keys=True)}"
                elif len(death_faces) >= 3:
                    stop_reason = "THREE_ALLOCATION_DEATH_FACES"
            board_complete = len(face_pairs) == len(FACES) and len(drift_controls) == 3 and stop_reason is None
            if board_complete and not death_faces and not incomplete_arms and not identity_gate_fail_arms and not void_pairs:
                status = "COMPLETE"
        except Exception as exc:
            stop_reason = f"{type(exc).__name__}: {exc}"
            board_complete = False
            status = "GATE_FAIL"
            log(traceback.format_exc())
        done_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        elapsed = time.monotonic() - START_MONO
        log(f"R233-SESSION-DONE iso={done_iso} elapsed_s={elapsed:.6f} executed_face_order={json.dumps(executed_face_order)} executed_arm_order={json.dumps(EXECUTED_ARM_ORDER)}")
        drift_summary = {"positions": [item["position"] for item in drift_controls], "arms": [item["record"] for item in drift_controls], "averaged": False}
        medians = [item["record"]["median_ms"] for item in drift_controls]
        spreads = [item["record"]["spread_ms"] for item in drift_controls]
        if len(medians) == 3 and all(isinstance(value, (int, float)) for value in medians):
            drift_summary["medians_ms"] = medians
            drift_summary["spreads_ms"] = spreads
            drift_summary["median_range_ms"] = max(medians) - min(medians)
            drift_summary["median_range_percent_of_before"] = (max(medians) - min(medians)) / medians[0] * 100 if medians[0] else "NOT_RUN"
        else:
            drift_summary["medians_ms"] = medians
            drift_summary["spreads_ms"] = spreads
            drift_summary["median_range_ms"] = "NOT_RUN"
            drift_summary["median_range_percent_of_before"] = "NOT_RUN"
        log(f"R233-PHI4-DRIFT {json.dumps(drift_summary, sort_keys=True)}")
        qwen_pair = next((item for item in face_pairs if item["face"] == "qwen35-4b"), None)
        phi4_candidate = next((item for item in runs if item["face"] == "phi4-mini" and item["arm"] == "candidate"), None)
        analysis = {
            "status": status, "error": stop_reason,
            "session": {"start_iso": START_ISO, "done_iso": done_iso, "elapsed_s": elapsed, "executed_face_order": executed_face_order, "executed_arm_order": EXECUTED_ARM_ORDER},
            "runs": runs, "face_pairs": face_pairs, "death_faces": sorted(death_faces),
            "incomplete_arms": incomplete_arms, "identity_gate_fail_arms": identity_gate_fail_arms, "void_pairs": void_pairs,
            "drift_bracket": drift_summary, "phi4_candidate_per_rep": phi4_candidate.get("phi4_candidate_per_rep") if phi4_candidate else None,
            "qwen35_control_reproduces_banked_logits": qwen_pair["control_reproduces_banked_logits"] if qwen_pair else None,
            "phase_elapsed_s": {"candidate": sum(item["elapsed_s"] for item in runs if item["arm"] == "candidate"), "control": sum(item["elapsed_s"] for item in runs if item["arm"] == "control"), "drift": sum(item["record"]["elapsed_s"] for item in drift_controls), "session": elapsed},
            "denominator_label": "GRADED_BOARD_PREFILL_PAIRED_SESSION2", "percentage": "NOT_RUN", "anchor_percentage": "NOT_RUN",
            "attention_class": {"status": "NOT_RUN", "reason": "unprofiled; class attribution declared unavailable"},
            "decode": "FROZEN", "build": "REUSED", "pr": "UNCHANGED", "anchor": "UNCHANGED", "vllm": "UNTOUCHED",
            "cap_s": CAP_S, "elapsed_s": elapsed, "board_complete": board_complete, "expected_arms": 16, "actual_arms": len(runs),
            "standing_control": "BOTH_WHEELS_ONE_SESSION_WITH_CONTROL_BANKED_RATIOS",
        }
        (ROOT / "analysis.json").write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
        log(f"R233-RESULT {json.dumps({'status': status, 'error': stop_reason, 'elapsed_s': elapsed, 'board_complete': board_complete, 'actual_arms': len(runs)}, sort_keys=True)}")
        return 0 if status == "COMPLETE" else 1
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
