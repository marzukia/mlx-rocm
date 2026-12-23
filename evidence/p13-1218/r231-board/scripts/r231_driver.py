#!/usr/bin/env python3
"""R231 seven-face prefill board on the existing Candidate A wheel."""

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
REPO = Path(os.environ.get("R231_CANDIDATE_REPO", "/var/tmp/r230-lane"))
ROOT = Path(os.environ.get("R231_RUN_ROOT", "/var/tmp/r231-runs"))
CONTROL_REPO = Path(os.environ.get("R231_CONTROL_REPO", str(AHOME / "r72-pr-control-20261222")))
CANDIDATE_PYROOT = Path(os.environ.get("R231_CANDIDATE_PYROOT", str(REPO / "python")))
CONTROL_PYROOT = Path(os.environ.get("R231_CONTROL_PYROOT", str(AHOME / "r72-pr-target-20261221")))
PY = AHOME / ".venvs/mlx-rocm-p13/bin/python"
PROBE = Path(os.environ.get("R231_PROBE", str(REPO / "evidence/p13-1218/r87-attempt1/r70_probe.py")))
WRAPPER = Path(os.environ.get("R231_WRAPPER", str(SCRIPT_DIR / "prompt_override_runner.py")))
BANKED_FILE = Path(os.environ.get("R231_BANKED_FILE", str(SCRIPT_DIR.parent / "banked-board.json")))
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
CAP_S = 1080.0
START_MONO = time.monotonic()
START_ISO = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
SESSION_LOG = None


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
        "card_total_bytes", "wall_ms", "error",
    )
    per_rep = [{key: record.get(key) for key in fields} for record in records]
    caps = [record.get("effective_cap") for record in records if isinstance(record.get("effective_cap"), int)]
    card = [record.get("card_total_bytes") for record in records if isinstance(record.get("card_total_bytes"), int)]
    required = ("rep", "cache_peak", "evictions", "non_cache_active_bytes", "effective_cap", "resident_entries", "card_total_bytes")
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
        "R70_BINARY_SOURCE": f"R231_{label}", "R70_REPS": str(reps), "R70_OUTPUT_GATE": "1",
        "R70_REQUIRE_RESIDENCY": "0", "MLX_ROCM_QMM_PATH_TRACE": "1",
        "MLX_ROCM_LAYOUT_FUSED_STAGING": "1", "R40R_PROBE_PATH": str(PROBE), "R231_LABEL": label,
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


def invoke(label, arm, face, reps, phase, order_index):
    if remaining() <= 0:
        raise RuntimeError("CARD_HARD_STOP")
    config = config_for(arm)
    out = ROOT / label
    results = ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    log_path = ROOT / f"{label}.log"
    env = base_env(config, face, label, reps)
    command = [str(PY), str(WRAPPER), face, str(MODELS[face]), str(out), "unprofiled"]
    log(f"[r231-arm-start] label={label} phase={phase} face={face} arm={arm} reps={reps} order_index={order_index} wheel_md5={config['wheel']} repo_head={config['repo_head']}")
    started = time.monotonic()
    with log_path.open("w") as handle:
        try:
            proc = subprocess.run(command, cwd=config["repo"], env=env, stdout=handle, stderr=subprocess.STDOUT, timeout=max(1, remaining()))
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = 124
    elapsed = time.monotonic() - started
    produced = out / f"{face}-unprofiled.json"
    try:
        data = json.loads(produced.read_text()) if produced.exists() else {"complete": False, "reps": []}
    except (OSError, json.JSONDecodeError):
        data = {"complete": False, "reps": [], "parse_error": "RESULT_JSON_UNREADABLE"}
    text = log_path.read_text(errors="replace")
    printed = printed_reps(text)
    memory = memory_summary(printed, reps)
    reps_data = data.get("reps", [])
    steady = [record for record in reps_data if not record.get("cold") and "error" not in record]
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
    steady_n = len(steady)
    median = data.get("steady", {}).get("median_ms") if steady_n >= 8 else "NOT_RUN"
    spread = data.get("steady", {}).get("spread_ms") if steady_n >= 8 else "NOT_RUN"
    if not isinstance(median, (int, float)):
        median = "NOT_RUN"
    if not isinstance(spread, (int, float)):
        spread = "NOT_RUN"
    memory_complete = memory["all_reps_present"] and memory["memory_fields_present"]
    complete_arm = bool(
        rc == 0 and data.get("complete") is True and data.get("valid") is True
        and len(reps_data) == reps and not deaths and memory_complete
    )
    if identity_status == "IDENTITY_UNEVALUABLE":
        face_status = "IDENTITY_UNEVALUABLE"
    elif identity_status == "IDENTITY_GATE_FAIL":
        face_status = "IDENTITY_GATE_FAIL"
    elif steady_n < 8 or not memory_complete:
        face_status = "UNVERIFIED"
    elif deaths:
        face_status = "MEASURED_WITH_DEATH"
    elif not complete_arm:
        face_status = "UNVERIFIED"
    else:
        face_status = "MEASURED"
    death_list = [{"face": face, "rep": record.get("rep"), "allocation_bytes": allocation_bytes(record, text), "error": record.get("error")} for record in deaths]
    data.update({
        "label": label, "phase": phase, "face": face, "arm": arm, "order_index": order_index,
        "rc": rc, "elapsed_s": elapsed, "wheel_md5": config["wheel"], "source_head": config["build_head"],
        "repo_head": config["repo_head"], "library_md5": md5_file(config["lib"]),
        "median_ms": median, "spread_ms": spread, "steady_n": steady_n, "death_list": death_list,
        "identity": {
            "status": identity_status, "evaluable": identity_evaluable, "checks": identity_checks,
            "provenance_checks": provenance_checks, "output_move": face if identity_status == "OUTPUT_MOVE" else None,
        },
        "memory": memory, "complete_arm": complete_arm, "face_status": face_status,
        "run_form": data.get("job_form"), "generated_token_ids": gate.get("generated_token_ids"),
        "stream_sha": gate.get("stream_sha"), "logits_sha256": gate.get("logits_sha256"),
    })
    data["result_sha256"] = result_digest(data)
    produced.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    result_path = results / f"{label}.json"
    result_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    record = {key: data.get(key) for key in (
        "label", "phase", "face", "arm", "order_index", "rc", "elapsed_s", "steady_n", "median_ms", "spread_ms",
        "death_list", "identity", "memory", "wheel_md5", "source_head", "repo_head", "result_sha256", "complete_arm", "face_status")}
    record["result_path"] = str(result_path)
    log(f"[r231-arm-done] {json.dumps(record, sort_keys=True)}")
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


def main():
    global SESSION_LOG, BANKED
    BANKED = json.loads(BANKED_FILE.read_text())
    preflight(BANKED)
    ROOT.mkdir(parents=True)
    SESSION_LOG = ROOT / "session.log"
    (ROOT / "run-plan.json").write_text(json.dumps({
        "start_iso": START_ISO, "cap_s": CAP_S, "faces": FACES, "reps_per_candidate_face": 10,
        "reps_per_control_arm": 5, "cold_excluded": 1, "instrument": "OFF", "build": "REUSED",
        "candidate_wheel": CANDIDATE_WHEEL, "candidate_build_head": CANDIDATE_BUILD_HEAD,
        "candidate_probe_head": CANDIDATE_PROBE_HEAD, "control_wheel": CONTROL_WHEEL,
        "banked_file": str(BANKED_FILE), "wrapper_md5": md5_file(WRAPPER), "probe_md5": md5_file(PROBE),
        "denominator_label": "GRADED_BOARD_PREFILL", "decode": "FROZEN", "percentage": "NOT_RUN",
    }, indent=2, sort_keys=True) + "\n")
    lock = (AHOME / "gpu.lock.1").open("a")
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("GPU_LOCK")
        lock.write("r231-seven-face-board\n")
        lock.flush()
        log(f"R231-SESSION-START iso={START_ISO} cap_s={CAP_S} faces={json.dumps(FACES)}")
        runs, executed_order, death_faces = [], [], set()
        deviation_list, deviation_faces, control_pairs = [], [], []
        stop_reason, candidate_complete = None, False
        control_phase_status = "NOT_RUN"
        try:
            for index, face in enumerate(FACES):
                if remaining() <= 0:
                    stop_reason = "CARD_HARD_STOP"
                    break
                executed_order.append(face)
                log(f"R231-FACE-START face={face} executed_order={json.dumps(executed_order)} index={index + 1}")
                record = invoke(f"candidate-{face}", "candidate", face, 10, "candidate", index + 1)
                runs.append(record)
                if record["death_list"]:
                    death_faces.add(face)
                if record["identity"]["status"] in ("IDENTITY_UNEVALUABLE", "IDENTITY_GATE_FAIL"):
                    stop_reason = f"IDENTITY_{record['identity']['status']}:{face}"
                    break
                if len(death_faces) >= 3:
                    stop_reason = "THREE_ALLOCATION_DEATH_FACES"
                    break
                if record["face_status"] == "UNVERIFIED" and not record["death_list"]:
                    stop_reason = f"UNVERIFIED:{face}"
                    break
            else:
                candidate_complete = True
            if candidate_complete:
                for face in FACES:
                    record = next(item for item in runs if item["phase"] == "candidate" and item["face"] == face)
                    median = record["median_ms"]
                    banked_wall = BANKED["faces"][face]["banked_wall_ms"]
                    if isinstance(median, (int, float)):
                        ratio = abs(median - banked_wall) / banked_wall
                        item = {"face": face, "candidate_wall_ms": median, "banked_wall_ms": banked_wall, "deviation_ratio": ratio}
                        if ratio > 0.05:
                            deviation_faces.append(face)
                    else:
                        item = {"face": face, "candidate_wall_ms": "NOT_RUN", "banked_wall_ms": banked_wall, "status": "UNVERIFIED"}
                    deviation_list.append(item)
                log(f"R231-DEVIATIONS {json.dumps(deviation_list, sort_keys=True)}")
                if len(deviation_faces) > 3:
                    control_phase_status = "STOPPED_FOURTH_DEVIATION"
                    stop_reason = "CONTROL_CAP_FOURTH_DEVIATION"
                elif not deviation_faces:
                    control_phase_status = "NOT_REQUIRED"
                else:
                    control_phase_status = "RUNNING"
                    for pair_index, face in enumerate(deviation_faces):
                        if remaining() <= 0:
                            control_phase_status = "STOPPED_CAP"
                            stop_reason = "CARD_HARD_STOP"
                            break
                        order = ("control", "candidate") if pair_index % 2 == 0 else ("candidate", "control")
                        log(f"R231-CONTROL-PAIR-START face={face} order={json.dumps(order)} pair={pair_index + 1}")
                        pair_records = []
                        for arm in order:
                            record = invoke(f"control-side-{pair_index + 1}-{arm}-{face}", arm, face, 5, "control-side", pair_index + 1)
                            runs.append(record)
                            pair_records.append(record)
                            if record["death_list"] or record["identity"]["status"] in ("IDENTITY_UNEVALUABLE", "IDENTITY_GATE_FAIL"):
                                control_phase_status = "STOPPED_DEATH_OR_IDENTITY"
                                stop_reason = f"CONTROL_{record['identity']['status']}:{face}"
                                break
                        control_pairs.append({"face": face, "order": order, "records": pair_records})
                        if stop_reason:
                            break
                    else:
                        control_phase_status = "COMPLETE"
        except Exception as exc:
            stop_reason = f"{type(exc).__name__}: {exc}"
            log(traceback.format_exc())
        done_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        elapsed = time.monotonic() - START_MONO
        log(f"R231-SESSION-DONE iso={done_iso} elapsed_s={elapsed:.6f} executed_order={json.dumps(executed_order)}")
        analysis = {
            "status": "COMPLETE" if candidate_complete else "GATE_FAIL", "error": stop_reason,
            "session": {"start_iso": START_ISO, "done_iso": done_iso, "elapsed_s": elapsed, "executed_face_order": executed_order},
            "runs": runs, "deviation_list": deviation_list, "deviation_faces": deviation_faces,
            "control_pairs": control_pairs, "death_faces": sorted(death_faces), "stop_reason": stop_reason,
            "control_phase_status": control_phase_status, "denominator_label": "GRADED_BOARD_PREFILL",
            "percentage": "NOT_RUN", "anchor_percentage": "NOT_RUN",
            "attention_class": {"status": "NOT_RUN", "reason": "unprofiled; class attribution declared unavailable"},
            "decode": "FROZEN", "build": "REUSED", "pr": "UNCHANGED", "anchor": "UNCHANGED", "vllm": "UNTOUCHED",
            "cap_s": CAP_S, "elapsed_s": elapsed,
        }
        (ROOT / "analysis.json").write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
        log(f"[r231-result] {json.dumps({'status': analysis['status'], 'error': stop_reason, 'elapsed_s': elapsed, 'executed_order': executed_order}, sort_keys=True)}")
        return 0 if candidate_complete else 1
    finally:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
