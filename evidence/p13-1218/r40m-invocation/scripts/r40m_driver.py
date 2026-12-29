#!/usr/bin/env python3
"""R40m rotated harness/region comparison on the PR shipping wheel."""

import fcntl
import hashlib
import json
import signal
import subprocess
import time
import traceback
from pathlib import Path

HOME = Path("<HOME>")
OUT = HOME / "r40m-invocation-20261222"
REPO = HOME / "r72-pr-control-20261222"
TARGET = HOME / "r72-pr-target-20261221"
VENV = HOME / ".venvs/mlx-rocm-p13"
PYROOT = VENV / "lib/python3.14/site-packages"
PY = VENV / "bin/python"
MODEL = HOME / "models/Phi-4-mini-instruct-q8full"
DRIVERS = {
    "A": OUT / "scripts/r115_probe.py",
    "B": OUT / "scripts/r70_probe.py",
}
PR_HEAD = "ff7bb2589018cc079e375d65d5d44e89dc19fffc"
PR_MD5 = "637ff91e27b1ed966bec41335bd6e674"
A_MD5 = "827fc065c4d507d7549af16a45b98846"
B_MD5 = "5d146fba2cac726ffa50c913740d6821"
PROMPT_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
LOGITS_SHA = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
STREAM_1 = "3cb65cad26f0a517"
STREAM_8 = "adc48af7fc0a03dc"
TOKENS_8 = [976, 88835, 540, 52186, 382, 261, 9800, 3675]
CAP_S = 420
START_EPOCH = int(time.time())
START_ISO = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(START_EPOCH))
FAILED = 0
CAP_STOPPED = 0
DRIVER_LOG = OUT / "logs/driver.log"
for directory in (OUT, OUT / "logs", OUT / "results", OUT / "raw"):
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
    env = __import__("os").environ.copy()
    for key in list(env):
        if key.startswith("MLX_ROCM_"):
            del env[key]
    for key in ("FA_PROFILE", "PYTHONPATH", "R115_TIMER_ARM"):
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
        "route": "MLX_ROCM_R159=1",
        "rounds": "3",
        "steady_n": "9",
        "pr_wheel_md5": PR_MD5,
        "pr_source_head": PR_HEAD,
    }
    (OUT / "results/session.env").write_text(
        "".join(f"{k}={v}\n" for k, v in values.items())
    )
    (OUT / "terminal.md").write_text(
        "# R40m rotated harness/region terminal\n\n"
        f"STATUS=R40M_SESSION_RC_{rc}\n"
        f"START iso={START_ISO} DONE iso={done_iso} ELAPSED_S={elapsed} RC={rc} FAILED={FAILED} CAP_S={CAP_S} CAP_STOPPED={CAP_STOPPED}\n"
        "BUILD=NOT_RUN DECODE=FROZEN ROUTE=MLX_ROCM_R159=1 STEADY_N=9\n"
        "NO_PERCENTAGE_IN_TERMINAL\n"
    )
    log(
        f"R40M-SESSION-DONE iso={done_iso} elapsed_s={elapsed} rc={rc} failed={FAILED} cap_stopped={CAP_STOPPED}"
    )


def append_metrics(logfile, payload, arm):
    reps = payload.get("reps", [])
    with logfile.open("a") as handle:
        for rep in reps:
            handle.write(
                "R40M-REP-COUNTERS rep={rep} evictions={evictions} cache_peak={cache_peak} "
                "non_cache_active_bytes={non_cache_active_bytes}\n".format(
                    rep=rep.get("rep"),
                    evictions=rep.get("evictions"),
                    cache_peak=rep.get("cache_peak"),
                    non_cache_active_bytes=rep.get("non_cache_active_bytes"),
                )
            )
            if arm == "A":
                phases = rep.get("phase_ms") or {}
                total = sum(
                    float(phases.get(key, 0.0) or 0.0)
                    for key in (
                        "prompt_build_ms",
                        "first_decode_enqueue_ms",
                        "first_token_sync_ms",
                        "allocator_cache_snapshot_ms",
                    )
                )
                handle.write(
                    "R40M-PHASE-SUM rep={rep} prompt_build_ms={prompt} first_decode_enqueue_ms={enqueue} "
                    "first_token_sync_ms={sync} allocator_cache_snapshot_ms={snapshot} phase_total_ms={total}\n".format(
                        rep=rep.get("rep"),
                        prompt=phases.get("prompt_build_ms"),
                        enqueue=phases.get("first_decode_enqueue_ms"),
                        sync=phases.get("first_token_sync_ms"),
                        snapshot=rep.get("allocator_cache_snapshot_ms"),
                        total=total,
                    )
                )
        if arm == "B":
            handle.write(
                "R40M-REGION-DEFINITION B=r70_probe.py:330-344 -> harness/run.py:252-257 -> generate_step; extra next-step enqueue mlx_lm/generate.py:481-483 before first-token eval :485\n"
            )
        else:
            handle.write(
                "R40M-REGION-DEFINITION A=r115_probe.py:424-437 -> timed_identity_run:265-311; explicit cache eval and first-token eval\n"
            )


def assess(payload):
    failures = []
    gate = payload.get("output_gate") or {}
    identity_1 = gate.get("identity_1token") or {}
    identity_8 = gate.get("identity_8token") or {}
    checks = {
        "wheel_md5": payload.get("wheel_so_md5") == PR_MD5,
        "repo_head": payload.get("repo_head") == PR_HEAD,
        "prompt_sha": payload.get("prompt_sha256") == PROMPT_SHA,
        "prompt_tokens": payload.get("prompt_tokens") == 978,
        "logits_pin": gate.get("logits_sha256") == LOGITS_SHA,
        "stream_1_pin": identity_1.get("stream_sha") == STREAM_1,
        "stream_8_pin": identity_8.get("stream_sha") == STREAM_8
        or gate.get("stream_sha") == STREAM_8,
        "tokens_8_pin": identity_8.get("generated_token_ids") == TOKENS_8
        or gate.get("generated_token_ids") == TOKENS_8,
        "complete_valid": bool(payload.get("complete") and payload.get("valid")),
        "ten_reps": len(payload.get("reps", [])) == 10,
        "evictions_zero": bool(payload.get("reps"))
        and all(rep.get("evictions") == 0 for rep in payload["reps"]),
    }
    failures.extend(name for name, ok in checks.items() if not ok)
    return checks, failures


def run_arm(round_no, arm):
    global FAILED, CAP_STOPPED
    left = remaining()
    if left <= 0:
        CAP_STOPPED = 1
        FAILED += 1
        log(f"R40M-CAP-STOP round={round_no} arm={arm}")
        return 124
    label = f"round{round_no}-{arm}"
    root = OUT / "raw" / label
    raw_out = root / "phi4-mini-raw"
    results = root / "results"
    raw_out.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    logfile = root / "phi4-mini.log"
    driver = DRIVERS[arm]
    expected_driver_md5 = A_MD5 if arm == "A" else B_MD5
    actual_driver_md5 = md5(driver)
    env = BASE_ENV.copy()
    env.update(
        {
            "PYTHONPATH": f"{TARGET}:{PYROOT}",
            "R89_PYROOT": str(PYROOT),
            "R70_REPO": str(REPO),
            "R70_EXPECTED_SO_MD5": PR_MD5,
            "R70_BINARY_SOURCE": f"R40M_{label}",
            "R70_REQUIRE_RESIDENCY": "1",
            "R70_REPS": "10",
            "R70_OUTPUT_GATE": "1",
            "R115_TIMER_ARM": "1" if arm == "A" else "0",
        }
    )
    header = (
        f"R40M-ARM-ENV round={round_no} arm={arm} repo={REPO} target={TARGET} wheel_md5={PR_MD5} "
        f"driver={driver} driver_md5={actual_driver_md5} route=MLX_ROCM_R159=1\n"
        f"R40M-DRIVER-MD5 arm={arm} expected={expected_driver_md5} actual={actual_driver_md5}\n"
        f"R40M-REGION-DEFINITION arm={arm} "
        + (
            "r115_probe.py:424-437 -> timed_identity_run:265-311"
            if arm == "A"
            else "r70_probe.py:330-344 -> harness/run.py:252-257 -> generate_step; extra next-step enqueue mlx_lm/generate.py:481-483 before first-token eval :485"
        )
        + "\n"
    )
    with logfile.open("a") as handle:
        handle.write(header)
        handle.flush()
        log(
            f"R40M-ARM-START round={round_no} arm={arm} remaining_s={left} driver_md5={actual_driver_md5}"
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
            handle.write("R40M-PROCESS-TIMEOUT\n")
            rc = 124
    (results / "phi4-mini.rc").write_text(f"{rc}\n")
    produced = raw_out / "phi4-mini-unprofiled.json"
    payload = None
    if produced.exists():
        (results / "phi4-mini.json").write_bytes(produced.read_bytes())
        try:
            payload = json.loads(produced.read_text())
            append_metrics(logfile, payload, arm)
        except Exception as exc:  # noqa: BLE001
            log(f"R40M-METRICS-ERROR {type(exc).__name__}: {exc}")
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
        log(f"R40M-ARM-VOID round={round_no} arm={arm} rc={rc} failures={failures}")
        return rc or 2
    log(f"R40M-ARM-DONE round={round_no} arm={arm} rc=0 gates=PASS")
    return 0


def main():
    global LOCK_HANDLE
    if (OUT / "results/session.env").exists():
        raise RuntimeError("prior R40m session output present")
    if git_head(REPO) != PR_HEAD:
        raise RuntimeError("PR source head mismatch")
    if md5(TARGET / "mlx/lib/libmlx.so") != PR_MD5:
        raise RuntimeError("PR wheel mismatch")
    if md5(DRIVERS["A"]) != A_MD5 or md5(DRIVERS["B"]) != B_MD5:
        raise RuntimeError("tracked driver md5 mismatch")
    LOCK_HANDLE = (HOME / "gpu.lock.1").open("a")
    try:
        fcntl.flock(LOCK_HANDLE, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("GPU lock held")
    LOCK_HANDLE.write("r40m-invocation\n")
    LOCK_HANDLE.flush()
    log(f"R40M-START iso={START_ISO} cap_s={CAP_S} pr_head={PR_HEAD} pr_wheel={PR_MD5}")
    (OUT / "results/run-plan.json").write_text(
        json.dumps(
            {
                "status": "STARTED",
                "build": "NOT_RUN",
                "decode": "FROZEN",
                "pr_source_head": PR_HEAD,
                "pr_wheel_md5": PR_MD5,
                "driver_A": str(DRIVERS["A"]),
                "driver_A_md5": A_MD5,
                "driver_B": str(DRIVERS["B"]),
                "driver_B_md5": B_MD5,
                "route": "MLX_ROCM_R159=1",
                "cap_s": CAP_S,
                "tmpdir": "/var/tmp",
                "rotation": ["A B", "B A", "A B"],
                "steady_n": 9,
                "one_arm_per_process": True,
                "gates": [
                    "evictions=0 in every rep",
                    "graded pins",
                    "per-rep non_cache_active_bytes and cache_peak",
                ],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    for round_no, order in enumerate((("A", "B"), ("B", "A"), ("A", "B")), 1):
        for arm in order:
            rc = run_arm(round_no, arm)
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
        log(f"R40M-EXCEPTION {type(exc).__name__}: {exc}")
        log(tb)
        rc = 1
    finally:
        finish(rc)
        if LOCK_HANDLE is not None:
            LOCK_HANDLE.close()
    raise SystemExit(rc)
