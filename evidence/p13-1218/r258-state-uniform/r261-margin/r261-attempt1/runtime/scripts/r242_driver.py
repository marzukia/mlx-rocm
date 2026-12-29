#!/usr/bin/env python3
"""R242 sequential reference/control/reference repeatability control."""

import csv
import fcntl
import hashlib
import json
import os
import re
import statistics
import subprocess
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
AHOME = Path(os.environ.get("AHOME", "/home/" + "and" + "ryo"))
CONTROL_REPO = Path(
    os.environ.get("R242_CONTROL_REPO", str(AHOME / "r72-pr-control-20261222"))
)
CONTROL_PYROOT = Path(
    os.environ.get("R242_CONTROL_PYROOT", str(AHOME / "r72-pr-target-20261221"))
)
REFERENCE_CWD = Path("/var/tmp/r255-reference-cwd")
PY = Path(os.environ.get("R242_PY", str(AHOME / ".venvs/mlx-rocm-p13/bin/python")))
PROBE = Path(os.environ.get("R242_PROBE", str(SCRIPT_DIR / "r70_probe.py")))
WRAPPER = Path(
    os.environ.get("R242_WRAPPER", str(SCRIPT_DIR / "prompt_override_runner.py"))
)
PROMPT_HELPER = Path(
    os.environ.get("R242_PROMPT_HELPER", str(SCRIPT_DIR / "r242_prompt_ids.py"))
)
BANKED_FILE = Path(
    os.environ.get("R242_BANKED_FILE", str(SCRIPT_DIR.parent / "banked-board.json"))
)
MODEL_SRC = Path(
    os.environ.get("R242_MODEL_SRC", str(AHOME / "models/Phi-4-mini-instruct-q8full"))
)
SERVER = Path(
    os.environ.get("R242_SERVER", str(AHOME / "llama.cpp/build-rocm/bin/llama-server"))
)
GGUF = Path(
    os.environ.get(
        "R242_GGUF",
        str(
            AHOME
            / ".cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf"
        ),
    )
)
ROOT = Path(os.environ.get("R242_RUN_ROOT", "/var/tmp/r242-runs"))
PORT = int(os.environ.get("R242_PORT", "59999"))
CONTROL_WHEEL = "637ff91e27b1ed966bec41335bd6e674"
CONTROL_HEAD = "ff7bb2589018cc079e375d65d5d44e89dc19fffc"
REFERENCE_SERVER_MD5 = "3c1f5c632b780f3ec521526ed8a96f6b"
GGUF_MD5 = "638ab78d9a60d636c768b0f0dbf9dcf7"
REFERENCE_FACE_MS = 101.7785
BANK_LOW_MS = 134.6331
BANK_HIGH_MS = 136.1432
BANK_MID_MS = (BANK_LOW_MS + BANK_HIGH_MS) / 2
CAP_S = float(os.environ.get("R242_CAP_S", "300"))
PHASE_CAP_S = float(os.environ.get("R242_PHASE_CAP_S", "90"))
MEMORY_FLOOR_BYTES = int(os.environ.get("R242_MEMORY_FLOOR_BYTES", "12000000000"))
ROCM_SMI = "/opt/rocm/bin/rocm-smi"
START_MONO = time.monotonic()
START_ISO = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
SESSION_LOG = None
EXECUTED_PHASES = []
BANKED = None


def log(message):
    print(message, flush=True)
    if SESSION_LOG is not None:
        with SESSION_LOG.open("a") as handle:
            handle.write(message + "\n")
            handle.flush()


def iso_now():
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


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


def remaining():
    return max(0.0, CAP_S - (time.monotonic() - START_MONO))


def phase_remaining(started):
    return max(0.0, PHASE_CAP_S - (time.monotonic() - started))


def device_snapshot():
    result = {
        "target": "GPU[0]/card0",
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


def on_target(occupant):
    if "error" in occupant:
        return True
    gpus = str(occupant.get("gpus", ""))
    if not gpus or gpus.upper() == "UNKNOWN":
        return True
    return bool(re.search(r"(?:^|,)\s*0\s*(?:,|$)", gpus))


def guard(phase):
    snapshot = device_snapshot()
    log(f"R242-GUARD phase={phase} {json.dumps(snapshot, sort_keys=True)}")
    if (
        not isinstance(snapshot.get("free_bytes"), int)
        or snapshot["free_bytes"] < MEMORY_FLOOR_BYTES
        or snapshot.get("target_occupants")
    ):
        raise RuntimeError(f"GUARD:{phase}:{json.dumps(snapshot, sort_keys=True)}")
    return snapshot


def poll_settled(phase, pre_stop_free):
    previous = None
    settled = False
    snapshot = None
    for sample in range(1, 51):
        snapshot = device_snapshot()
        free = snapshot.get("free_bytes")
        log(
            f"R242-VRAM-SAMPLE phase={phase} sample={sample} pre_stop_free={pre_stop_free} free_bytes={free} target_occupants={json.dumps(snapshot.get('target_occupants', []), sort_keys=True)} other_occupants={json.dumps([item for item in snapshot.get('occupants', []) if item not in snapshot.get('target_occupants', [])], sort_keys=True)}"
        )
        if previous == free:
            settled = True
            break
        previous = free
        if sample < 50:
            time.sleep(0.2)
    log(
        f"R242-VRAM-SETTLED phase={phase} samples={sample} pre_stop_free={pre_stop_free} free_bytes={snapshot.get('free_bytes') if snapshot else None} settled={int(settled)}"
    )
    if not settled:
        raise RuntimeError(f"VRAM_NOT_SETTLED:{phase}")
    return snapshot


def summarize(walls):
    if not walls:
        return {
            "n": 0,
            "median_ms": "NOT_RUN",
            "spread_ms": "NOT_RUN",
            "mad_ms": "NOT_RUN",
            "outlier_count": 0,
            "outlier_walls_ms": [],
            "outlier_cut_median_ms": "NOT_RUN",
        }
    median = statistics.median(walls)
    spread = max(walls) - min(walls)
    mad = statistics.median(abs(wall - median) for wall in walls)
    outliers = [wall for wall in walls if wall > 2 * median]
    cut = [wall for wall in walls if wall <= 2 * median]
    return {
        "n": len(walls),
        "median_ms": median,
        "spread_ms": spread,
        "mad_ms": mad,
        "outlier_count": len(outliers),
        "outlier_walls_ms": outliers,
        "outlier_cut_median_ms": statistics.median(cut) if cut else "NOT_RUN",
    }


def write_phase(label, data):
    data["result_sha256"] = result_digest(data)
    path = ROOT / f"{label}.json"
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    log(
        f"R242-PHASE-RESULT phase={label} {json.dumps({'status': data.get('status'), 'error': data.get('error'), 'result_sha256': data['result_sha256']}, sort_keys=True)}"
    )
    return data


def prompt_ids():
    env = control_env()
    proc = subprocess.run(
        [str(PY), str(PROMPT_HELPER)],
        cwd=CONTROL_REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"PROMPT_HELPER_RC_{proc.returncode}:{proc.stderr[-500:]}")
    lines = [line for line in proc.stdout.splitlines() if line.startswith("{")]
    if not lines:
        raise RuntimeError("PROMPT_HELPER_NO_JSON")
    payload = json.loads(lines[-1])
    if payload.get("prompt_tokens") != 978 or len(payload.get("ids", [])) != 978:
        raise RuntimeError("PROMPT_COUNT_GATE")
    log(f"R242-PROMPT-GATE prompt_n=978 prompt_sha256={payload['prompt_sha256']}")
    return payload


def control_env():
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
            "PYTHONPATH": f"{CONTROL_PYROOT}:{AHOME}/.venvs/mlx-rocm-p13/lib/python3.14/site-packages",
            "R242_CONTROL_REPO": str(CONTROL_REPO),
            "R242_MODEL_SRC": str(MODEL_SRC),
        }
    )
    return env


def our_env():
    env = control_env()
    env.update(
        {
            "R70_REPO": str(CONTROL_REPO),
            "R70_EXPECTED_SO_MD5": CONTROL_WHEEL,
            "R70_BINARY_SOURCE": "R242_O",
            "R70_REPS": "22",
            "R70_OUTPUT_GATE": "1",
            "R70_REQUIRE_RESIDENCY": "0",
            "MLX_ROCM_QMM_PATH_TRACE": "1",
            "MLX_ROCM_LAYOUT_FUSED_STAGING": "1",
            "MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES": "2147483648",
            "R40R_PROBE_PATH": str(PROBE),
        }
    )
    return env


def reference_command():
    return [
        str(SERVER),
        "-m",
        str(GGUF),
        "-ngl",
        "99",
        "-t",
        "8",
        "--port",
        str(PORT),
        "--ctx-size",
        "2048",
        "-cram",
        "512",
        "-v",
    ]


def our_command(label="O"):
    return [
        str(PY),
        str(WRAPPER),
        "phi4-mini",
        str(MODEL_SRC),
        str(ROOT / label),
        "unprofiled",
    ]


def preflight():
    if ROOT.exists():
        raise RuntimeError(f"prior output present: {ROOT}")
    for path in (
        PY,
        PROBE,
        WRAPPER,
        PROMPT_HELPER,
        BANKED_FILE,
        MODEL_SRC,
        SERVER,
        GGUF,
    ):
        if not path.exists():
            raise RuntimeError(f"missing={path}")
    if md5_file(SERVER) != REFERENCE_SERVER_MD5:
        raise RuntimeError("REFERENCE_SERVER_MD5_MISMATCH")
    if md5_file(GGUF) != GGUF_MD5:
        raise RuntimeError("GGUF_MD5_MISMATCH")
    actual = subprocess.check_output(
        ["git", "-C", str(CONTROL_REPO), "rev-parse", "HEAD"], text=True
    ).strip()
    if (
        actual != CONTROL_HEAD
        or subprocess.check_output(
            ["git", "-C", str(CONTROL_REPO), "status", "--porcelain"], text=True
        ).strip()
    ):
        raise RuntimeError(f"CONTROL_SOURCE_STATE_MISMATCH actual={actual}")
    if not (CONTROL_PYROOT / "mlx/lib/libmlx.so").exists():
        raise RuntimeError("CONTROL_LIBRARY_MISSING")
    if md5_file(CONTROL_PYROOT / "mlx/lib/libmlx.so") != CONTROL_WHEEL:
        raise RuntimeError("CONTROL_WHEEL_MISMATCH")


def dry_run():
    commands = {
        "R1": reference_command(),
        "O": our_command(),
        "R2": reference_command(),
    }
    for phase, command in commands.items():
        log(
            f"R242-DRY-RUN phase={phase} command={json.dumps(command)} reference_server_md5={REFERENCE_SERVER_MD5} gguf_md5={GGUF_MD5} control_wheel_md5={CONTROL_WHEEL}"
        )
    return {
        "status": "PASS",
        "commands": commands,
        "reference_server_md5": REFERENCE_SERVER_MD5,
        "gguf_md5": GGUF_MD5,
        "control_wheel_md5": CONTROL_WHEEL,
        "prompt_n": 978,
        "configuration_deviation": "--ctx-size 2048 -cram 512; MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES=2147483648",
    }


def ref_request(ids, phase, index):
    body = json.dumps(
        {
            "prompt": ids,
            "max_tokens": 1,
            "stream": False,
            "ignore_eos": True,
            "temperature": 0,
            "cache_prompt": False,
        }
    ).encode()
    started = time.monotonic()
    with urllib.request.urlopen(
        f"http://127.0.0.1:{PORT}/completions",
        data=body,
        timeout=max(1, min(30, phase_remaining(START_MONO))),
    ) as response:
        payload = json.loads(response.read())
    http_wall = (time.monotonic() - started) * 1000
    timings = payload.get("timings", {})
    if int(timings.get("prompt_n", -1)) != 978:
        raise RuntimeError(f"REFERENCE_PROMPT_N_{timings.get('prompt_n')}")
    if timings.get("prompt_ms") is None:
        raise RuntimeError("REFERENCE_PROMPT_MS_MISSING")
    wall = float(timings["prompt_ms"])
    log(
        f"R242-REF-REP phase={phase} rep={index} prompt_n={timings.get('prompt_n')} prompt_ms={wall} predicted_ms={timings.get('predicted_ms')} cache_n={timings.get('cache_n')} tokens_predicted={timings.get('tokens_predicted')} http_wall_ms={http_wall}"
    )
    return wall


def stop_server(proc):
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


def reference_phase(label, ids, warmups, measured):
    started = time.monotonic()
    start_iso = iso_now()
    pre = guard(label)
    command = reference_command()
    log(
        f"R242-PHASE-START phase={label} command={json.dumps(command)} reference_server_md5={REFERENCE_SERVER_MD5} gguf_md5={GGUF_MD5} start_iso={start_iso}"
    )
    proc = None
    walls = []
    error = None
    try:
        log_path = ROOT / f"{label}-server.log"
        with log_path.open("w") as handle:
            proc = subprocess.Popen(
                command,
                cwd=REFERENCE_CWD,
                stdout=handle,
                stderr=subprocess.STDOUT,
            )
        ready = False
        for _ in range(90):
            if phase_remaining(started) <= 0:
                raise RuntimeError("PHASE_BOUND")
            if proc.poll() is not None:
                break
            text = log_path.read_text(errors="replace")
            if "listening on" in text:
                ready = True
                break
            time.sleep(0.5)
        if not ready:
            raise RuntimeError("REFERENCE_SERVER_NOT_READY")
        for index in range(warmups + measured):
            if phase_remaining(started) <= 0 or remaining() <= 0:
                raise RuntimeError("PHASE_BOUND")
            wall = ref_request(ids, label, index)
            if index >= warmups:
                walls.append(wall)
        stop_server(proc)
        proc = None
        settled = poll_settled(label + "-teardown", pre.get("free_bytes"))
        stats = summarize(walls)
        data = {
            "label": label,
            "status": "COMPLETE",
            "error": None,
            "start_iso": start_iso,
            "end_iso": iso_now(),
            "elapsed_s": time.monotonic() - started,
            "command": command,
            "reference_server_md5": REFERENCE_SERVER_MD5,
            "gguf_md5": GGUF_MD5,
            "prompt_n": 978,
            "warmups_discarded": warmups,
            "walls_ms": walls,
            **stats,
            "device_pre_phase": pre,
            "device_settled": settled,
        }
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
        log(f"R242-PHASE-ERROR phase={label} {error}")
        stop_server(proc)
        try:
            settled = poll_settled(label + "-error-teardown", pre.get("free_bytes"))
        except Exception as poll_exc:  # noqa: BLE001
            settled = {"error": str(poll_exc)}
        data = {
            "label": label,
            "status": "GATE_FAIL",
            "error": error,
            "start_iso": start_iso,
            "end_iso": iso_now(),
            "elapsed_s": time.monotonic() - started,
            "command": command,
            "reference_server_md5": REFERENCE_SERVER_MD5,
            "gguf_md5": GGUF_MD5,
            "prompt_n": 978,
            "warmups_discarded": warmups,
            "walls_ms": walls,
            **summarize(walls),
            "device_pre_phase": pre,
            "device_settled": settled,
        }
    return write_phase(label, data)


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
        "cap_stated": any(
            isinstance(record.get("effective_cap"), int) for record in records
        ),
        "expected_reps": expected_reps,
        "reps_printed": len(records),
        "all_reps_present": len(records) == expected_reps,
        "memory_fields_present": len(records) == expected_reps
        and all(all(key in record for key in required) for record in records),
        "per_rep": per_rep,
    }


def our_phase(label="O", arm="control", reps=22, steady_required=21):
    started = time.monotonic()
    start_iso = iso_now()
    pre = guard(label)
    command = our_command(label)
    env = our_env(label, arm, reps)
    log(
        f"R242-PHASE-START phase={label} command={json.dumps(command)} control_wheel_md5={CONTROL_WHEEL} control_head={CONTROL_HEAD} start_iso={start_iso}"
    )
    rc = 1
    error = None
    data = {}
    text = ""
    try:
        out = ROOT / label
        out.mkdir(parents=True, exist_ok=True)
        log_path = ROOT / f"{label}.log"
        with log_path.open("w") as handle:
            try:
                proc = subprocess.run(
                    command,
                    cwd=CONTROL_REPO,
                    env=env,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    timeout=max(1, phase_remaining(started)),
                    check=False,
                )
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                rc = 124
                error = "PHASE_BOUND"
        produced = out / "phi4-mini-unprofiled.json"
        try:
            data = (
                json.loads(produced.read_text())
                if produced.exists()
                else {"complete": False, "reps": []}
            )
        except (OSError, json.JSONDecodeError):
            data = {
                "complete": False,
                "reps": [],
                "parse_error": "RESULT_JSON_UNREADABLE",
            }
        text = log_path.read_text(errors="replace")
        records = data.get("reps", []) or printed_reps(text)
        memory = memory_summary(records, reps)
        steady = [
            record
            for record in records
            if not record.get("cold") and not record.get("error")
        ]
        walls = [
            record.get("wall_ms")
            for record in steady
            if isinstance(record.get("wall_ms"), (int, float))
        ]
        gate = data.get("output_gate") or {}
        identity8 = gate.get("identity_8token") or gate
        identity1 = gate.get("identity_1token") or {}
        banked = BANKED["faces"]["phi4-mini"]
        checks = {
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
        provenance = {
            "wheel": data.get("wheel_so_md5") == CONTROL_WHEEL,
            "repo_head": data.get("repo_head") == CONTROL_HEAD,
        }
        evaluable = bool(
            identity1 and identity8 and gate.get("count") == 8 and not gate.get("error")
        )
        if not evaluable:
            identity_status = "IDENTITY_UNEVALUABLE"
        elif not all(provenance.values()):
            identity_status = "IDENTITY_GATE_FAIL"
        elif not all(checks.values()):
            identity_status = "OUTPUT_MOVE"
        else:
            identity_status = "MATCH"
        deaths = [record for record in records if record.get("error")]
        hsa = "HSA exception" in text or "HSA_STATUS_ERROR_MEMORY_FAULT" in text
        complete = bool(
            rc == 0
            and not hsa
            and data.get("complete") is True
            and data.get("valid") is True
            and len(records) == reps
            and not deaths
            and memory["all_reps_present"]
            and memory["memory_fields_present"]
            and identity_status == "MATCH"
        )
        stats = summarize(walls)
        if not complete or len(walls) < steady_required:
            stats["median_ms"] = stats["spread_ms"] = stats["mad_ms"] = "NOT_RUN"
        settled = poll_settled(label + "-teardown", pre.get("free_bytes"))
        result = {
            "label": label,
            "status": "COMPLETE" if complete else "GATE_FAIL",
            "error": error,
            "start_iso": start_iso,
            "end_iso": iso_now(),
            "elapsed_s": time.monotonic() - started,
            "rc": rc,
            "command": command,
            "control_wheel_md5": CONTROL_WHEEL,
            "control_head": CONTROL_HEAD,
            "library_md5": md5_file(CONTROL_PYROOT / "mlx/lib/libmlx.so"),
            "prompt_sha256": data.get("prompt_sha256"),
            "prompt_tokens": data.get("prompt_tokens"),
            "identity": {
                "status": identity_status,
                "evaluable": evaluable,
                "checks": checks,
                "provenance_checks": provenance,
            },
            "output_gate": gate,
            "complete": complete,
            "walls_ms": walls,
            **stats,
            "memory": memory,
            "death_list": deaths,
            "device_pre_phase": pre,
            "device_settled": settled,
        }
        if not complete and not error:
            result["error"] = "CONTROL_GATE_FAIL"
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
        log(f"R242-PHASE-ERROR phase={label} {error}")
        try:
            settled = poll_settled(label + "-error-teardown", pre.get("free_bytes"))
        except Exception as poll_exc:  # noqa: BLE001
            settled = {"error": str(poll_exc)}
        result = {
            "label": label,
            "status": "GATE_FAIL",
            "error": error,
            "start_iso": start_iso,
            "end_iso": iso_now(),
            "elapsed_s": time.monotonic() - started,
            "rc": rc,
            "command": command,
            "control_wheel_md5": CONTROL_WHEEL,
            "control_head": CONTROL_HEAD,
            "device_pre_phase": pre,
            "device_settled": settled,
        }
    return write_phase(label, result)


def evaluate(phases):
    by_label = {item["label"]: item for item in phases}
    if set(by_label) != {"R1", "O", "R2"} or any(
        item.get("status") != "COMPLETE" for item in phases
    ):
        return {"status": "NOT_EVALUATED"}
    r1 = by_label["R1"]["median_ms"]
    r2 = by_label["R2"]["median_ms"]
    our = by_label["O"]["median_ms"]
    ref_ok = all(
        abs(value - REFERENCE_FACE_MS) / REFERENCE_FACE_MS * 100 <= 5
        for value in (r1, r2)
    )
    our_bank_ok = abs(our - BANK_MID_MS) / BANK_MID_MS * 100 <= 3
    our_off10 = abs(our - BANK_MID_MS) / BANK_MID_MS * 100 >= 10
    both_ref_off = all(
        abs(value - REFERENCE_FACE_MS) / REFERENCE_FACE_MS * 100 > 5
        for value in (r1, r2)
    )
    bracket_disagree = abs(r2 - r1) / r1 * 100 > 3
    conditions = {
        "a": ref_ok and our_bank_ok,
        "b": ref_ok and our_off10,
        "c": both_ref_off and not our_bank_ok,
        "d": (not ref_ok) and our_bank_ok,
        "e": bracket_disagree,
    }
    if conditions["e"]:
        screening = "E_REFERENCE_BRACKET_UNSTABLE"
    elif conditions["d"]:
        screening = "D_REFERENCE_VEHICLE_OFF"
    elif conditions["c"]:
        screening = "C_SURROUNDING_STATE_MOVED"
    elif conditions["b"]:
        screening = "B_HARNESS_NOT"
    elif conditions["a"]:
        screening = "A_BANKED_STATE"
    else:
        screening = "C_UNRESOLVED"
    return {
        "status": "EVALUATED",
        "screening_class": screening,
        "conditions": conditions,
        "reads": {
            "a": {
                "condition_met": conditions["a"],
                "outcome": "BANKED_STATE" if conditions["a"] else "NOT_MET",
            },
            "b": {
                "condition_met": conditions["b"],
                "outcome": "HARNESS_NOT" if conditions["b"] else "NOT_MET",
            },
            "c": {
                "condition_met": conditions["c"],
                "outcome": "SURROUNDING_STATE_MOVED" if conditions["c"] else "NOT_MET",
            },
            "d": {
                "condition_met": conditions["d"],
                "outcome": "REFERENCE_VEHICLE_OFF" if conditions["d"] else "NOT_MET",
            },
            "e": {
                "condition_met": conditions["e"],
                "outcome": "REFERENCE_BRACKET_UNSTABLE" if conditions["e"] else "PASS",
            },
        },
        "reference_face_ms": REFERENCE_FACE_MS,
        "bank_range_ms": [BANK_LOW_MS, BANK_HIGH_MS],
        "R1_median_ms": r1,
        "R2_median_ms": r2,
        "O_median_ms": our,
    }


def main():
    global SESSION_LOG, BANKED
    preflight()
    BANKED = json.loads(BANKED_FILE.read_text())
    payload = prompt_ids()
    ids = payload["ids"]
    ROOT.mkdir(parents=True)
    SESSION_LOG = ROOT / "session.log"
    (ROOT / "run-plan.json").write_text(
        json.dumps(
            {
                "start_iso": START_ISO,
                "cap_s": CAP_S,
                "phase_cap_s": PHASE_CAP_S,
                "executed_phase_order": ["R1", "O", "R2"],
                "reference_server_md5": REFERENCE_SERVER_MD5,
                "gguf_md5": GGUF_MD5,
                "control_wheel_md5": CONTROL_WHEEL,
                "control_head": CONTROL_HEAD,
                "prompt_sha256": payload["prompt_sha256"],
                "prompt_n": 978,
                "configuration_deviation": "--ctx-size 2048 -cram 512; MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES=2147483648",
                "reference_face_ms": REFERENCE_FACE_MS,
                "bank_range_ms": [BANK_LOW_MS, BANK_HIGH_MS],
                "memory_floor_bytes": MEMORY_FLOOR_BYTES,
                "occupant_scope": "TARGET_CARD_ONLY",
                "cause_line": "CAUSE=UNNAMED",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    dry = dry_run()
    (ROOT / "dry-run.json").write_text(json.dumps(dry, indent=2, sort_keys=True) + "\n")
    lock = (AHOME / "gpu.lock.1").open("a")
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("GPU_LOCK")
        lock.write("r242-repeat-control\n")
        lock.flush()
        log(
            f"R242-SESSION-START iso={START_ISO} cap_s={CAP_S} phase_cap_s={PHASE_CAP_S} executed_phase_order=R1,O,R2"
        )
        phases = []
        stop_reason = None
        for label in ("R1", "O", "R2"):
            if remaining() <= 0:
                stop_reason = "CARD_HARD_STOP"
                break
            EXECUTED_PHASES.append(label)
            if label == "O":
                result = our_phase()
            else:
                result = reference_phase(label, ids, 3 if label == "R1" else 0, 11)
            phases.append(result)
            if result.get("status") != "COMPLETE":
                stop_reason = f"FIRST_FAILED_PHASE:{label}"
                break
        final_settled = None
        if not stop_reason:
            try:
                final_settled = poll_settled(
                    "session-teardown",
                    phases[-1].get("device_settled", {}).get("free_bytes"),
                )
            except Exception as exc:  # noqa: BLE001
                stop_reason = f"FINAL_VRAM:{exc}"
        evaluation = evaluate(phases)
        status = (
            "COMPLETE"
            if not stop_reason and evaluation.get("status") == "EVALUATED"
            else "GATE_FAIL"
        )
        done_iso = iso_now()
        elapsed = time.monotonic() - START_MONO
        log(
            f"R242-SESSION-DONE iso={done_iso} elapsed_s={elapsed:.6f} executed_phase_order={json.dumps(EXECUTED_PHASES)}"
        )
        analysis = {
            "status": status,
            "error": stop_reason,
            "cause_line": "CAUSE=UNNAMED",
            "session": {
                "start_iso": START_ISO,
                "done_iso": done_iso,
                "elapsed_s": elapsed,
                "executed_phase_order": EXECUTED_PHASES,
            },
            "phases": phases,
            "read_evaluation": evaluation,
            "dry_run": dry,
            "final_settled": final_settled,
            "reference_face_ms": REFERENCE_FACE_MS,
            "bank_range_ms": [BANK_LOW_MS, BANK_HIGH_MS],
            "percentage": "NOT_RUN",
            "anchor_percentage": "NOT_RUN",
            "decode": "FROZEN",
            "anchors": "UNCHANGED",
            "vllm": "UNTOUCHED",
            "pr": "UNCHANGED",
            "actual_elapsed_s": elapsed,
        }
        (ROOT / "analysis.json").write_text(
            json.dumps(analysis, indent=2, sort_keys=True) + "\n"
        )
        log(
            f"R242-RESULT {json.dumps({'status': status, 'error': stop_reason, 'elapsed_s': elapsed, 'phases': EXECUTED_PHASES}, sort_keys=True)}"
        )
        return 0 if status == "COMPLETE" else 1
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
