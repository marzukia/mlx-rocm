#!/usr/bin/env python3
"""R160 paired phi4-mini prefill confirmation battery; standard library only."""

import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import time
import traceback
from pathlib import Path

HOME = Path.home()
OUT = HOME / "r160-paired-confirmation-20261222-attempt2"
SOURCE_SCRIPTS = HOME / "r40r-denominator-board-20261222-attempt3/scripts"
VENV = HOME / ".venvs/mlx-rocm-p13"
PYROOT = VENV / "lib/python3.14/site-packages"
PY = VENV / "bin/python"
PROBE = OUT / "scripts/r115_probe.py"
WRAPPER = OUT / "scripts/prompt_override_runner.py"
EXPECTED_FILE = OUT / "scripts/expected_pins.json"
PROBE_MD5 = "827fc065c4d507d7549af16a45b98846"
WRAPPER_MD5 = "a000331642195c939c6a850417ff4fb9"
EXPECTED_MD5 = "cae31023519db3aa26ae732f507fdaf5"
CAP_S = 420
FACE = "phi4-mini"
MODEL = HOME / "models/Phi-4-mini-instruct-q8full"
PROMPT = HOME / "r141-phi4-attempt3/phi4-prompt.json"
START_EPOCH = int(time.time())
START_ISO = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(START_EPOCH))
FAILED = 0
CAP_STOPPED = 0
BATTERY_COMPLETE = 0
RAN = []
NOT_RUN = []
FAILED_CELLS = []
LOCK_HANDLE = None
DRIVER_LOG = OUT / "logs/driver.log"
for directory in (OUT, OUT / "logs", OUT / "results", OUT / "raw", OUT / "scripts"):
    directory.mkdir(parents=True, exist_ok=True)

WHEELS = {
    "pr": {
        "repo": HOME / "r72-pr-control-20261222",
        "target": HOME / "r72-pr-target-20261221",
        "head": "ff7bb2589018cc079e375d65d5d44e89dc19fffc",
        "md5": "637ff91e27b1ed966bec41335bd6e674",
    },
    "restored": {
        "repo": HOME / "r72-packed-read-v2-pr",
        "target": HOME / "r112-final-target-20261222",
        "head": "573233c96e954578636116f867351707b407f989",
        "md5": "0af191d941185962de2ba32eb3b8503f",
    },
}
ARMS = []
for round_number in (1, 2, 3):
    order = ("restored", "pr") if round_number % 2 else ("pr", "restored")
    for wheel in order:
        ARMS.append(
            {
                "wheel": wheel,
                "round": round_number,
                "label": f"{wheel}-A-phi4-mini-r{round_number}",
            }
        )


def log(message):
    line = f"{message}\n"
    with DRIVER_LOG.open("a") as handle:
        handle.write(line)
        handle.flush()
    print(line, end="", flush=True)


def md5(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_head(repo):
    return subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()


def remaining():
    return CAP_S - (int(time.time()) - START_EPOCH)


def base_env():
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("MLX_ROCM_", "R40R_", "R160_", "R70_")):
            del env[key]
    for key in (
        "FA_PROFILE",
        "PYTHONPATH",
        "R115_TIMER_ARM",
        "R140_PROMPT_JSON",
        "R141_PROMPT_JSON",
    ):
        env.pop(key, None)
    env.update(
        {
            "TMPDIR": "/var/tmp",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "ROCR_VISIBLE_DEVICES": "0",
        }
    )
    return env


BASE_ENV = base_env()
EXPECTED = None


def write_start_files():
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    resolved = []
    for spec in ARMS:
        config = WHEELS[spec["wheel"]]
        raw_out = OUT / "raw" / spec["label"] / f"{FACE}-raw"
        command = [str(PY), str(WRAPPER), FACE, str(MODEL), str(raw_out), "unprofiled"]
        resolved.append(
            {
                "label": spec["label"],
                "wheel": spec["wheel"],
                "round": spec["round"],
                "command": command,
                "cwd": str(config["repo"]),
                "repo": str(config["repo"]),
                "target": str(config["target"]),
                "library": str(config["target"] / "mlx/lib/libmlx.so"),
                "library_md5": config["md5"],
                "source_head": config["head"],
                "probe": str(PROBE),
                "probe_md5": PROBE_MD5,
                "wrapper": str(WRAPPER),
                "wrapper_md5": WRAPPER_MD5,
                "expected_pins": str(EXPECTED_FILE),
                "expected_pins_md5": EXPECTED_MD5,
                "prompt_override": str(PROMPT),
                "reps_total": 21,
                "steady_reps": 20,
                "cold_excluded": 1,
                "route": (
                    "MLX_ROCM_R159=1" if spec["wheel"] == "restored" else "PR_DEFAULT"
                ),
            }
        )
    (OUT / "results/resolved-commands.json").write_text(
        json.dumps(resolved, indent=2, sort_keys=True) + "\n"
    )
    (OUT / "results/start.env").write_text(
        f"start_iso={START_ISO}\nstart_epoch={START_EPOCH}\n"
        f"cap_s={CAP_S}\narm_count=6\nsteady_reps=20\ncold_excluded=1\n"
        "decode=FROZEN\nbuild=NOT_RUN\nstatus=STARTED\n"
    )
    (OUT / "results/run-plan.json").write_text(
        json.dumps(
            {
                "status": "STARTED",
                "build": "NOT_RUN",
                "decode": "FROZEN",
                "face": FACE,
                "window": "A",
                "cap_s": CAP_S,
                "arm_count": 6,
                "reps_total": 21,
                "steady_reps": 20,
                "cold_excluded": 1,
                "tmpdir": "/var/tmp",
                "rotation": "restored,pr; pr,restored; restored,pr",
                "arms": resolved,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    (OUT / "terminal.md").write_text(
        "# R160 paired confirmation terminal\n\n"
        "STATUS=R160_STARTED\n"
        f"START iso={START_ISO} CAP_S={CAP_S} ARM_COUNT=6 STEADY_REPS=20 COLD_EXCLUDED=1\n"
        "DECODE=FROZEN BUILD=NOT_RUN NO_PERCENTAGE_IN_TERMINAL=TRUE\n"
        "START_RECORD=results/start.env RESOLVED_COMMANDS=results/resolved-commands.json\n"
    )
    log(
        f"R160-START iso={START_ISO} cap_s={CAP_S} arms=6 steady_reps=20 cold_excluded=1"
    )


def finish(rc):
    global BATTERY_COMPLETE
    done_epoch = int(time.time())
    done_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(done_epoch))
    elapsed = max(0, done_epoch - START_EPOCH)
    not_run = [spec["label"] for spec in ARMS if spec["label"] not in RAN]
    NOT_RUN.extend(not_run)
    if len(RAN) == 6 and not CAP_STOPPED:
        BATTERY_COMPLETE = 1
    values = {
        "start_iso": START_ISO,
        "start_epoch": str(START_EPOCH),
        "done_iso": done_iso,
        "done_epoch": str(done_epoch),
        "elapsed_s": str(elapsed),
        "failed": str(FAILED),
        "rc": str(rc),
        "cap_s": str(CAP_S),
        "cap_stopped": str(CAP_STOPPED),
        "decode": "FROZEN",
        "build": "NOT_RUN",
        "arm_count": "6",
        "ran_count": str(len(RAN)),
        "not_run_count": str(len(not_run)),
        "battery_complete": str(BATTERY_COMPLETE),
        "ran_cells": ",".join(RAN),
        "not_run_cells": ",".join(not_run),
        "failed_cells": ",".join(FAILED_CELLS),
        "standing_label": "CANDIDATE_DENOMINATOR_NOT_YET_GRADED",
        "tag": "R160-PAIRED-CONFIRMATION",
        "pr_wheel_md5": WHEELS["pr"]["md5"],
        "restored_wheel_md5": WHEELS["restored"]["md5"],
        "pr_source_head": WHEELS["pr"]["head"],
        "restored_source_head": WHEELS["restored"]["head"],
    }
    (OUT / "results/session.env").write_text(
        "".join(f"{key}={value}\n" for key, value in values.items())
    )
    (OUT / "terminal.md").write_text(
        "# R160 paired confirmation terminal\n\n"
        f"STATUS=R160_SESSION_RC_{rc}\n"
        f"START iso={START_ISO} DONE iso={done_iso} ELAPSED_S={elapsed} RC={rc} FAILED={FAILED} CAP_S={CAP_S} CAP_STOPPED={CAP_STOPPED}\n"
        f"ARM_COUNT=6 RAN_COUNT={len(RAN)} NOT_RUN_COUNT={len(not_run)} BATTERY_COMPLETE={BATTERY_COMPLETE}\n"
        f"RAN_CELLS={','.join(RAN)}\nNOT_RUN_CELLS={','.join(not_run)}\nFAILED_CELLS={','.join(FAILED_CELLS)}\n"
        "DECODE=FROZEN BUILD=NOT_RUN NO_PERCENTAGE_IN_TERMINAL=TRUE STANDING_LABEL=CANDIDATE_DENOMINATOR_NOT_YET_GRADED\n"
    )
    log(
        f"R160-SESSION-DONE iso={done_iso} elapsed_s={elapsed} rc={rc} failed={FAILED} cap_stopped={CAP_STOPPED}"
    )


def prepare():
    if (OUT / "results/session.env").exists():
        raise RuntimeError("prior R160 session output present")
    for directory in (OUT, OUT / "logs", OUT / "results", OUT / "raw", OUT / "scripts"):
        directory.mkdir(parents=True, exist_ok=True)
    for name, expected in (
        ("r115_probe.py", PROBE_MD5),
        ("prompt_override_runner.py", WRAPPER_MD5),
        ("expected_pins.json", EXPECTED_MD5),
    ):
        source = SOURCE_SCRIPTS / name
        if not source.is_file() or md5(source) != expected:
            raise RuntimeError(f"frozen script mismatch: {source}")
        shutil.copy2(source, OUT / "scripts" / name)
    for path, expected in (
        (PROBE, PROBE_MD5),
        (WRAPPER, WRAPPER_MD5),
        (EXPECTED_FILE, EXPECTED_MD5),
    ):
        if md5(path) != expected:
            raise RuntimeError(f"staged script mismatch: {path}")
    if not MODEL.is_dir() or not PROMPT.is_file() or not PY.is_file():
        raise RuntimeError("model, frozen prompt, or venv missing")
    for config in WHEELS.values():
        if git_head(config["repo"]) != config["head"]:
            raise RuntimeError(f"source head mismatch: {config['repo']}")
        library = config["target"] / "mlx/lib/libmlx.so"
        if not library.is_file() or md5(library) != config["md5"]:
            raise RuntimeError(f"wheel mismatch: {library}")
    global EXPECTED
    EXPECTED = json.loads(EXPECTED_FILE.read_text())[FACE]
    prompt = json.loads(PROMPT.read_text())
    prompt_expected = EXPECTED["pr"]
    if (
        prompt.get("prompt_tokens") != prompt_expected["prompt_tokens"]
        or prompt.get("prompt_sha256") != prompt_expected["prompt_sha256"]
    ):
        raise RuntimeError("frozen prompt does not match expected pins")
    global LOCK_HANDLE
    LOCK_HANDLE = (HOME / "gpu.lock.1").open("a")
    try:
        fcntl.flock(LOCK_HANDLE, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("GPU lock held") from exc
    LOCK_HANDLE.write("r160-paired-confirmation\n")
    LOCK_HANDLE.flush()
    write_start_files()


def assess(payload, spec):
    config = WHEELS[spec["wheel"]]
    expected = EXPECTED[spec["wheel"]]
    gate = payload.get("output_gate") or {}
    identity_1 = gate.get("identity_1token") or {}
    identity_8 = gate.get("identity_8token") or {}
    reps = payload.get("reps") or []
    steady = reps[1:]
    phase_names = ("prompt_build_ms", "first_decode_enqueue_ms", "first_token_sync_ms")
    checks = {
        "wheel_md5": payload.get("wheel_so_md5") == config["md5"],
        "repo_head": payload.get("repo_head") == config["head"],
        "prompt_sha": payload.get("prompt_sha256") == expected["prompt_sha256"],
        "prompt_tokens": payload.get("prompt_tokens") == expected["prompt_tokens"],
        "logits_pin": gate.get("logits_sha256") == expected["logits_sha256"],
        "stream_1_pin": identity_1.get("stream_sha") == expected["stream_1"],
        "stream_8_pin": (identity_8.get("stream_sha") or gate.get("stream_sha"))
        == expected["stream_8"],
        "tokens_8_pin": (
            identity_8.get("generated_token_ids") or gate.get("generated_token_ids")
        )
        == expected["tokens_8"],
        "complete_valid": bool(payload.get("complete") and payload.get("valid")),
        "twenty_one_reps": len(reps) == 21,
        "twenty_steady_reps": len(steady) == 20,
        "steady_evictions_zero": bool(steady)
        and all(rep.get("evictions") == 0 for rep in steady),
        "phase_fields_present": bool(reps)
        and all(
            all(name in (rep.get("phase_ms") or {}) for name in phase_names)
            for rep in reps
        ),
        "job_form": payload.get("job_form") == "identity_run_gen_tokens_1",
        "output_gate_count": gate.get("count") == 8,
    }
    failures = [name for name, ok in checks.items() if not ok]
    return checks, failures


def run_arm(spec):
    global FAILED, CAP_STOPPED
    left = remaining()
    if left <= 0:
        CAP_STOPPED = 1
        NOT_RUN.append(spec["label"])
        log(f"R160-CAP-STOP label={spec['label']}")
        return False
    config = WHEELS[spec["wheel"]]
    label = spec["label"]
    root = OUT / "raw" / label
    raw_out = root / f"{FACE}-raw"
    results = root / "results"
    raw_out.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    logfile = root / f"{FACE}.log"
    env = BASE_ENV.copy()
    env.update(
        {
            "PYTHONPATH": f"{config['target']}:{PYROOT}",
            "R89_PYROOT": str(PYROOT),
            "R70_REPO": str(config["repo"]),
            "R70_EXPECTED_SO_MD5": config["md5"],
            "R70_BINARY_SOURCE": f"R160_{label}",
            "R70_REQUIRE_RESIDENCY": "1",
            "R70_REPS": "21",
            "R70_OUTPUT_GATE": "1",
            "R115_TIMER_ARM": "1",
            "R160_LABEL": label,
            "R40R_PROBE_PATH": str(PROBE),
            "R140_PROMPT_JSON": str(PROMPT),
            "R141_PROMPT_JSON": str(PROMPT),
        }
    )
    if spec["wheel"] == "restored":
        env["MLX_ROCM_R159"] = "1"
    command = [str(PY), str(WRAPPER), FACE, str(MODEL), str(raw_out), "unprofiled"]
    header = (
        f"R160-ARM-ENV label={label} wheel={spec['wheel']} round={spec['round']} "
        f"repo={config['repo']} target={config['target']} wheel_md5={config['md5']} "
        f"probe={PROBE} probe_md5={PROBE_MD5} wrapper={WRAPPER} wrapper_md5={WRAPPER_MD5} "
        f"prompt={PROMPT} route={'MLX_ROCM_R159=1' if spec['wheel'] == 'restored' else 'PR_DEFAULT'}\n"
        f"R160-RESOLVED-COMMAND={json.dumps(command, sort_keys=True)}\n"
    )
    with logfile.open("a") as handle:
        handle.write(header)
        handle.flush()
    log(f"R160-ARM-START label={label} remaining_s={left} wheel_md5={config['md5']}")
    try:
        with logfile.open("a") as handle:
            proc = subprocess.run(
                command,
                cwd=str(config["repo"]),
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=max(1, left),
                check=False,
            )
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        with logfile.open("a") as handle:
            handle.write("R160-PROCESS-TIMEOUT\n")
        rc = 124
        CAP_STOPPED = 1
    (results / f"{FACE}.rc").write_text(f"{rc}\n")
    produced = raw_out / f"{FACE}-unprofiled.json"
    payload = None
    if produced.exists():
        (results / f"{FACE}.json").write_bytes(produced.read_bytes())
        try:
            payload = json.loads(produced.read_text())
        except Exception as exc:
            log(f"R160-METRICS-ERROR label={label} {type(exc).__name__}: {exc}")
    checks = {}
    failures = ["missing_result"]
    if payload is not None:
        checks, failures = assess(payload, spec)
    instrument_death = payload is None or rc not in (0, 2)
    if instrument_death:
        status = "INSTRUMENT_DEATH"
        if "instrument_death" not in failures:
            failures.append("instrument_death")
    else:
        status = "PASS" if rc == 0 and not failures else "VOID"
    gates = {
        "rc_zero": rc == 0,
        "checks": checks,
        "failures": failures,
        "status": status,
        "rc": rc,
        "instrument_death": instrument_death,
    }
    (results / "gates.json").write_text(
        json.dumps(gates, indent=2, sort_keys=True) + "\n"
    )
    RAN.append(label)
    if status != "PASS":
        FAILED += 1
        FAILED_CELLS.append(label)
    steady = (payload or {}).get("steady") or {}
    log(
        f"R160-ARM-{status} label={label} rc={rc} steady_n={steady.get('n')} "
        f"median_ms={steady.get('median_ms')} failures={failures}"
    )
    if rc == 124 and CAP_STOPPED:
        return False
    return True


def main():
    prepare()
    for spec in ARMS:
        if not run_arm(spec):
            break
    return 1 if FAILED or CAP_STOPPED or len(RAN) != 6 else 0


if __name__ == "__main__":
    signal.signal(
        signal.SIGTERM,
        lambda signum, frame: (_ for _ in ()).throw(RuntimeError(f"signal {signum}")),
    )
    signal.signal(
        signal.SIGINT,
        lambda signum, frame: (_ for _ in ()).throw(RuntimeError(f"signal {signum}")),
    )
    rc = 1
    try:
        rc = main()
    except Exception as exc:
        FAILED += 1
        tb = traceback.format_exc()
        (OUT / "traceback.txt").write_text(tb)
        try:
            log(f"R160-EXCEPTION {type(exc).__name__}: {exc}")
            log(tb)
        except Exception:
            pass
        rc = 1
    finally:
        try:
            if LOCK_HANDLE is not None:
                fcntl.flock(LOCK_HANDLE, fcntl.LOCK_UN)
            finish(rc)
        finally:
            if LOCK_HANDLE is not None:
                LOCK_HANDLE.close()
    raise SystemExit(rc)
