#!/usr/bin/env python3
"""R40o allocator-clear variants on the restored window-A state."""

import fcntl
import hashlib
import json
import os
import signal
import subprocess
import time
import traceback
from pathlib import Path

HOME = Path("<HOME>")
OUT = HOME / "r40o-clears-20261222"
VENV = HOME / ".venvs/mlx-rocm-p13"
PYROOT = VENV / "lib/python3.14/site-packages"
PY = VENV / "bin/python"
MODEL = HOME / "models/Phi-4-mini-instruct-q8full"
REPO = HOME / "r72-packed-read-v2-pr"
TARGET = HOME / "r112-final-target-20261222"
HEAD = "573233c96e954578636116f867351707b407f989"
WHEEL_MD5 = "0af191d941185962de2ba32eb3b8503f"
DRIVERS = {
    "O1": OUT / "scripts/r115_probe.py",
    "O2": OUT / "scripts/r115_probe.py",
    "O3": OUT / "scripts/r115_probe_env_guard.py",
}
A_MD5 = "827fc065c4d507d7549af16a45b98846"
GUARD_MD5 = "ecc2f33d6afd4e9e592906cb1eff0306"
GUARD_LINE = (
    'if os.environ.get("MLX_ROCM_PREFILL_CACHE_RELEASE", "1") != "0": mx.clear_cache()'
)
PROMPT_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
PINS = {
    "logits": "6fe69fcffe3f499153cd499fc239710f9d1e783d701e2f1ffc51175046decb74",
    "stream_1": "bd94717d91260895",
    "stream_8": "8d3892b72d6fff2d",
    "tokens_8": [705, 5130, 258, 279, 705, 5130, 258, 279],
}
CAP_S = 420
START_EPOCH = int(time.time())
START_ISO = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(START_EPOCH))
FAILED = 0
CAP_STOPPED = 0
DRIVER_LOG = OUT / "logs/driver.log"
for directory in (OUT, OUT / "logs", OUT / "results", OUT / "raw", OUT / "scripts"):
    directory.mkdir(parents=True, exist_ok=True)


def log(message):
    line = f"{message}\n"
    with DRIVER_LOG.open("a") as handle:
        handle.write(line)
        handle.flush()
    print(line, end="", flush=True)


def md5(path):
    digest = hashlib.md5()
    with path.open("rb") as handle:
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
        if key.startswith("MLX_ROCM_"):
            del env[key]
    for key in (
        "FA_PROFILE",
        "PYTHONPATH",
        "R115_TIMER_ARM",
        "MLX_ROCM_PREFILL_CACHE_RELEASE",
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
            "MLX_ROCM_R159": "1",
        }
    )
    return env


BASE_ENV = base_env()
LOCK_HANDLE = None


def spec(variant, round_no):
    return {
        "variant": variant,
        "round": round_no,
        "label": f"{variant.lower()}r{round_no}",
    }


ARMS = [
    spec("O1", 1),
    spec("O2", 1),
    spec("O3", 1),
    spec("O3", 2),
    spec("O2", 2),
    spec("O1", 2),
]


def finish(rc):
    done_epoch = int(time.time())
    done_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(done_epoch))
    elapsed = max(0, done_epoch - START_EPOCH)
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
        "python_only": "true",
        "route": "MLX_ROCM_R159=1",
        "arm_count": str(len(ARMS)),
        "steady_n": "9",
        "restored_wheel_md5": WHEEL_MD5,
        "restored_source_head": HEAD,
    }
    (OUT / "results/session.env").write_text(
        "".join(f"{k}={v}\n" for k, v in values.items())
    )
    (OUT / "terminal.md").write_text(
        "# R40o allocator-clear terminal\n\n"
        f"STATUS=R40O_SESSION_RC_{rc}\n"
        f"START iso={START_ISO} DONE iso={done_iso} ELAPSED_S={elapsed} RC={rc} FAILED={FAILED} CAP_S={CAP_S} CAP_STOPPED={CAP_STOPPED}\n"
        f"ARM_COUNT={len(ARMS)} BUILD=NOT_RUN PYTHON_ONLY=true DECODE=FROZEN STEADY_N=9\n"
        "NO_PERCENTAGE_IN_TERMINAL\n"
    )
    log(
        f"R40O-SESSION-DONE iso={done_iso} elapsed_s={elapsed} rc={rc} failed={FAILED} cap_stopped={CAP_STOPPED}"
    )


def append_metrics(logfile, payload):
    with logfile.open("a") as handle:
        for rep in payload.get("reps", []):
            handle.write(
                "R40O-REP-COUNTERS rep={rep} evictions={evictions} cache_peak={cache_peak} "
                "non_cache_active_bytes={non_cache_active_bytes}\n".format(
                    rep=rep.get("rep"),
                    evictions=rep.get("evictions"),
                    cache_peak=rep.get("cache_peak"),
                    non_cache_active_bytes=rep.get("non_cache_active_bytes"),
                )
            )
            phases = rep.get("phase_ms") or {}
            total = sum(
                float(phases.get(key, 0.0) or 0.0)
                for key in (
                    "prompt_build_ms",
                    "first_decode_enqueue_ms",
                    "first_token_sync_ms",
                )
            ) + float(rep.get("allocator_cache_snapshot_ms", 0.0) or 0.0)
            handle.write(
                "R40O-PHASE-SUM rep={rep} prompt_build_ms={prompt} first_decode_enqueue_ms={enqueue} "
                "first_token_sync_ms={sync} allocator_cache_snapshot_ms={snapshot} phase_total_ms={total}\n".format(
                    rep=rep.get("rep"),
                    prompt=phases.get("prompt_build_ms"),
                    enqueue=phases.get("first_decode_enqueue_ms"),
                    sync=phases.get("first_token_sync_ms"),
                    snapshot=rep.get("allocator_cache_snapshot_ms"),
                    total=total,
                )
            )


def assess(payload):
    gate = payload.get("output_gate") or {}
    identity_1 = gate.get("identity_1token") or {}
    identity_8 = gate.get("identity_8token") or {}
    reps = payload.get("reps", [])
    checks = {
        "wheel_md5": payload.get("wheel_so_md5") == WHEEL_MD5,
        "repo_head": payload.get("repo_head") == HEAD,
        "prompt_sha": payload.get("prompt_sha256") == PROMPT_SHA,
        "prompt_tokens": payload.get("prompt_tokens") == 978,
        "logits_pin": gate.get("logits_sha256") == PINS["logits"],
        "stream_1_pin": identity_1.get("stream_sha") == PINS["stream_1"],
        "stream_8_pin": (identity_8.get("stream_sha") or gate.get("stream_sha"))
        == PINS["stream_8"],
        "tokens_8_pin": (
            identity_8.get("generated_token_ids") or gate.get("generated_token_ids")
        )
        == PINS["tokens_8"],
        "complete_valid": bool(payload.get("complete") and payload.get("valid")),
        "ten_reps": len(reps) == 10,
        "evictions_zero": bool(reps) and all(rep.get("evictions") == 0 for rep in reps),
        "job_form": payload.get("job_form") == "identity_run_gen_tokens_1",
    }
    return checks, [name for name, ok in checks.items() if not ok]


def run_arm(item):
    global FAILED, CAP_STOPPED
    left = remaining()
    if left <= 0:
        CAP_STOPPED = 1
        FAILED += 1
        log(f"R40O-CAP-STOP label={item['label']}")
        return 124
    variant = item["variant"]
    driver = DRIVERS[variant]
    label = item["label"]
    root = OUT / "raw" / label
    raw_out = root / "phi4-mini-raw"
    results = root / "results"
    raw_out.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    logfile = root / "phi4-mini.log"
    actual_driver_md5 = md5(driver)
    env = BASE_ENV.copy()
    env.update(
        {
            "PYTHONPATH": f"{TARGET}:{PYROOT}",
            "R89_PYROOT": str(PYROOT),
            "R70_REPO": str(REPO),
            "R70_EXPECTED_SO_MD5": WHEEL_MD5,
            "R70_BINARY_SOURCE": f"R40O_{label}",
            "R70_REQUIRE_RESIDENCY": "1",
            "R70_REPS": "10",
            "R70_OUTPUT_GATE": "1",
            "R115_TIMER_ARM": "1",
        }
    )
    if variant in ("O2", "O3"):
        env["MLX_ROCM_PREFILL_CACHE_RELEASE"] = "0"
    clears = {
        "O1": "pre_chunk=ON post_chunk=ON",
        "O2": "pre_chunk=OFF post_chunk=ON",
        "O3": "pre_chunk=OFF post_chunk=OFF",
    }[variant]
    header = (
        f"R40O-ARM-ENV label={label} variant={variant} round={item['round']} repo={REPO} target={TARGET} "
        f"wheel_md5={WHEEL_MD5} driver={driver} driver_md5={actual_driver_md5} route=MLX_ROCM_R159=1\n"
        f"R40O-DRIVER-MD5 label={label} actual={actual_driver_md5}\n"
        f"R40O-CLEARS-ACTIVE label={label} {clears}\n"
        f"R40O-REGION-DEFINITION label={label} r115_probe.py:424-437 -> timed_identity_run:265-311\n"
    )
    if variant == "O3":
        header += f"R40O-GUARD-LINE label={label} {GUARD_LINE}\n"
    with logfile.open("a") as handle:
        handle.write(header)
        handle.flush()
        log(
            f"R40O-ARM-START label={label} remaining_s={left} driver_md5={actual_driver_md5} clears={clears}"
        )
        try:
            proc = subprocess.run(
                [
                    "timeout",
                    str(max(1, left)),
                    str(PY),
                    str(driver),
                    "phi4-mini",
                    str(MODEL),
                    str(raw_out),
                    "unprofiled",
                ],
                cwd=str(REPO),
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=max(1, left + 15),
                check=False,
            )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            handle.write("R40O-PROCESS-TIMEOUT\n")
            rc = 124
    (results / "phi4-mini.rc").write_text(f"{rc}\n")
    produced = raw_out / "phi4-mini-unprofiled.json"
    payload = None
    if produced.exists():
        (results / "phi4-mini.json").write_bytes(produced.read_bytes())
        try:
            payload = json.loads(produced.read_text())
            append_metrics(logfile, payload)
        except Exception as exc:  # noqa: BLE001
            log(f"R40O-METRICS-ERROR {type(exc).__name__}: {exc}")
    checks = {}
    failures = ["missing_result"]
    if payload is not None:
        checks, failures = assess(payload)
    gates = {
        "rc_zero": rc == 0,
        "checks": checks,
        "failures": failures,
        "status": "PASS" if rc == 0 and not failures else "VOID",
    }
    (results / "gates.json").write_text(
        json.dumps(gates, indent=2, sort_keys=True) + "\n"
    )
    if rc != 0 or failures:
        FAILED += 1
        log(f"R40O-ARM-VOID label={label} rc={rc} failures={failures}")
        return rc or 2
    log(f"R40O-ARM-DONE label={label} rc=0 gates=PASS")
    return 0


def main():
    global LOCK_HANDLE
    if (OUT / "results/session.env").exists():
        raise RuntimeError("prior R40o session output present")
    if git_head(REPO) != HEAD:
        raise RuntimeError("restored source head mismatch")
    if md5(TARGET / "mlx/lib/libmlx.so") != WHEEL_MD5:
        raise RuntimeError("restored wheel mismatch")
    if md5(DRIVERS["O1"]) != A_MD5 or md5(DRIVERS["O3"]) != GUARD_MD5:
        raise RuntimeError("driver md5 mismatch")
    LOCK_HANDLE = (HOME / "gpu.lock.1").open("a")
    try:
        fcntl.flock(LOCK_HANDLE, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("GPU lock held")
    LOCK_HANDLE.write("r40o-clears\n")
    LOCK_HANDLE.flush()
    log(f"R40O-START iso={START_ISO} cap_s={CAP_S} arms={len(ARMS)}")
    (OUT / "results/run-plan.json").write_text(
        json.dumps(
            {
                "status": "STARTED",
                "build": "NOT_RUN",
                "python_only": True,
                "decode": "FROZEN",
                "route": "MLX_ROCM_R159=1",
                "cap_s": CAP_S,
                "tmpdir": "/var/tmp",
                "steady_n": 9,
                "restored_source_head": HEAD,
                "restored_wheel_md5": WHEEL_MD5,
                "drivers": {
                    key: {"path": str(path), "md5": md5(path)}
                    for key, path in DRIVERS.items()
                },
                "guard_line": GUARD_LINE,
                "arms": ARMS,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    for item in ARMS:
        rc = run_arm(item)
        if rc != 0:
            return rc
    return FAILED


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
    except Exception as exc:  # noqa: BLE001
        FAILED += 1
        tb = traceback.format_exc()
        (OUT / "traceback.txt").write_text(tb)
        log(f"R40O-EXCEPTION {type(exc).__name__}: {exc}")
        log(tb)
        rc = 1
    finally:
        finish(rc)
        if LOCK_HANDLE is not None:
            LOCK_HANDLE.close()
    raise SystemExit(rc)
