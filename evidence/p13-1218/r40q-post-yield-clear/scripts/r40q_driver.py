#!/usr/bin/env python3
"""R40q paired window-B post-yield-clear measurement."""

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
OUT = HOME / "r40q-post-yield-20261222"
VENV = HOME / ".venvs/mlx-rocm-p13"
PYROOT = VENV / "lib/python3.14/site-packages"
PY = VENV / "bin/python"
MODEL = HOME / "models/Phi-4-mini-instruct-q8full"
INSTALLED_GENERATE = PYROOT / "mlx_lm/generate.py"
STAMPED_ROOT = OUT / "stamped"
STAMPED_GENERATE = STAMPED_ROOT / "mlx_lm/generate.py"
CONTROL_DRIVER = OUT / "scripts/r70_probe.py"
LAUNCHER = OUT / "scripts/r40q_launcher.py"
PR = {
    "repo": HOME / "r72-pr-control-20261222",
    "target": HOME / "r72-pr-target-20261221",
    "head": "ff7bb2589018cc079e375d65d5d44e89dc19fffc",
    "md5": "637ff91e27b1ed966bec41335bd6e674",
    "pin_set": "graded",
}
RESTORED = {
    "repo": HOME / "r72-packed-read-v2-pr",
    "target": HOME / "r112-final-target-20261222",
    "head": "573233c96e954578636116f867351707b407f989",
    "md5": "0af191d941185962de2ba32eb3b8503f",
    "pin_set": "restored",
}
INSTALLED_MD5 = "b6d0fc6763a7cabedff830e8ea7ab1e7"
STAMPED_MD5 = "8de9b412dcb5c37f8de3fea5184b741f"
CONTROL_MD5 = "5d146fba2cac726ffa50c913740d6821"
PROMPT_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
GRADED = {
    "logits": "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4",
    "stream_1": "3cb65cad26f0a517",
    "stream_8": "adc48af7fc0a03dc",
    "tokens_8": [976, 88835, 540, 52186, 382, 261, 9800, 3675],
}
RESTORED_PINS = {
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
        if key.startswith(("MLX_ROCM_", "R40Q_")):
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
ARMS = [
    {
        "wheel": "restored",
        "round": 1,
        "suppressed": False,
        "label": "fast-r1-control",
        "pair": "fast-r1",
    },
    {
        "wheel": "restored",
        "round": 1,
        "suppressed": True,
        "label": "fast-r1-suppressed",
        "pair": "fast-r1",
    },
    {
        "wheel": "restored",
        "round": 2,
        "suppressed": False,
        "label": "fast-r2-control",
        "pair": "fast-r2",
    },
    {
        "wheel": "restored",
        "round": 2,
        "suppressed": True,
        "label": "fast-r2-suppressed",
        "pair": "fast-r2",
    },
    {
        "wheel": "pr",
        "round": 1,
        "suppressed": False,
        "label": "pr-r1-control",
        "pair": "pr-r1",
    },
    {
        "wheel": "pr",
        "round": 1,
        "suppressed": True,
        "label": "pr-r1-suppressed",
        "pair": "pr-r1",
    },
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
        "restored_wheel_md5": RESTORED["md5"],
        "pr_wheel_md5": PR["md5"],
        "installed_generate_md5": INSTALLED_MD5,
        "stamped_generate_md5": STAMPED_MD5,
    }
    (OUT / "results/session.env").write_text(
        "".join(f"{k}={v}\n" for k, v in values.items())
    )
    (OUT / "terminal.md").write_text(
        "# R40q paired window-B terminal\n\n"
        f"STATUS=R40Q_SESSION_RC_{rc}\n"
        f"START iso={START_ISO} DONE iso={done_iso} ELAPSED_S={elapsed} RC={rc} FAILED={FAILED} CAP_S={CAP_S} CAP_STOPPED={CAP_STOPPED}\n"
        f"ARM_COUNT={len(ARMS)} BUILD=NOT_RUN PYTHON_ONLY=true DECODE=FROZEN STEADY_N=9\n"
        "NO_PERCENTAGE_IN_TERMINAL\n"
    )
    log(
        f"R40Q-SESSION-DONE iso={done_iso} elapsed_s={elapsed} rc={rc} failed={FAILED} cap_stopped={CAP_STOPPED}"
    )


def config_for(spec):
    return PR if spec["wheel"] == "pr" else RESTORED


def expected_pins(pin_set):
    return GRADED if pin_set == "graded" else RESTORED_PINS


def append_metrics(logfile, payload, spec):
    with logfile.open("a") as handle:
        for rep in payload.get("reps", []):
            handle.write(
                "R40Q-REP-COUNTERS rep={rep} evictions={evictions} cache_peak={cache_peak} "
                "non_cache_active_bytes={non_cache_active_bytes}\n".format(
                    rep=rep.get("rep"),
                    evictions=rep.get("evictions"),
                    cache_peak=rep.get("cache_peak"),
                    non_cache_active_bytes=rep.get("non_cache_active_bytes"),
                )
            )
        handle.write(
            "R40Q-REGION-DEFINITION B=r70_probe.py:330-344 -> harness/run.py:252-257 -> generate_step; "
            f"suppressed={spec['suppressed']}\n"
        )


def guard_checks(logfile):
    lines = logfile.read_text().splitlines()
    first_rep = next(
        (i for i, line in enumerate(lines) if line.startswith("R70-REP ")), len(lines)
    )
    executed = [line for line in lines if line.startswith("R40Q-EXECUTED-GENERATE ")]
    greps = [line for line in lines if line.startswith("R40Q-GUARD-GREP ")]
    imports = [line for line in lines if line.startswith("R40Q_GUARD_FIRED ")]
    fired = [line for line in lines if line.startswith("R40Q_GUARD_FIRED_EXECUTED ")]
    checks = {
        "executed_generate_line": len(executed) == 1
        and f"installed_md5={INSTALLED_MD5}" in executed[0]
        and f"executed_md5={STAMPED_MD5}" in executed[0],
        "guard_grep": len(greps) == 1 and "R40Q_SUPPRESS_POST_YIELD_CLEAR" in greps[0],
        "guard_import_before_first_rep": len(imports) == 1
        and lines.index(imports[0]) < first_rep,
        "guard_fired_once_before_first_rep": len(fired) == 1
        and lines.index(fired[0]) < first_rep,
    }
    return checks, [name for name, ok in checks.items() if not ok]


def assess(payload, spec, config, logfile):
    gate = payload.get("output_gate") or {}
    identity_1 = gate.get("identity_1token") or {}
    identity_8 = gate.get("identity_8token") or {}
    pins = expected_pins(config["pin_set"])
    reps = payload.get("reps", [])
    checks = {
        "wheel_md5": payload.get("wheel_so_md5") == config["md5"],
        "repo_head": payload.get("repo_head") == config["head"],
        "prompt_sha": payload.get("prompt_sha256") == PROMPT_SHA,
        "prompt_tokens": payload.get("prompt_tokens") == 978,
        "logits_pin": gate.get("logits_sha256") == pins["logits"],
        "stream_1_pin": identity_1.get("stream_sha") == pins["stream_1"],
        "stream_8_pin": (identity_8.get("stream_sha") or gate.get("stream_sha"))
        == pins["stream_8"],
        "tokens_8_pin": (
            identity_8.get("generated_token_ids") or gate.get("generated_token_ids")
        )
        == pins["tokens_8"],
        "complete_valid": bool(payload.get("complete") and payload.get("valid")),
        "ten_reps": len(reps) == 10,
        "evictions_zero": bool(reps) and all(rep.get("evictions") == 0 for rep in reps),
        "job_form": payload.get("job_form") == "identity_run_gen_tokens_1",
    }
    failures = [name for name, ok in checks.items() if not ok]
    if spec["suppressed"]:
        guard, guard_failures = guard_checks(logfile)
        checks.update(guard)
        failures.extend("guard:" + name for name in guard_failures)
    else:
        checks["guard_absent"] = "R40Q_GUARD_FIRED" not in logfile.read_text()
        if not checks["guard_absent"]:
            failures.append("guard:guard_absent")
    return checks, failures


def run_arm(spec):
    global FAILED, CAP_STOPPED
    left = remaining()
    if left <= 0:
        CAP_STOPPED = 1
        FAILED += 1
        log(f"R40Q-CAP-STOP label={spec['label']}")
        return 124
    config = config_for(spec)
    suppressed = spec["suppressed"]
    driver = LAUNCHER if suppressed else CONTROL_DRIVER
    label = spec["label"]
    root = OUT / "raw" / label
    raw_out = root / "phi4-mini-raw"
    results = root / "results"
    raw_out.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    logfile = root / "phi4-mini.log"
    env = BASE_ENV.copy()
    env.update(
        {
            "PYTHONPATH": f"{config['target']}:{PYROOT}",
            "R89_PYROOT": str(PYROOT),
            "R70_REPO": str(config["repo"]),
            "R70_EXPECTED_SO_MD5": config["md5"],
            "R70_BINARY_SOURCE": f"R40Q_{label}",
            "R70_REQUIRE_RESIDENCY": "1",
            "R70_REPS": "10",
            "R70_OUTPUT_GATE": "1",
            "R115_TIMER_ARM": "0",
            "R40Q_LABEL": label,
        }
    )
    if suppressed:
        env.update(
            {
                "PYTHONPATH": f"{STAMPED_ROOT}:{config['target']}:{PYROOT}",
                "R40Q_STAMPED_ROOT": str(STAMPED_ROOT),
                "R40Q_PROBE": str(CONTROL_DRIVER),
                "R40Q_INSTALLED_GENERATE": str(INSTALLED_GENERATE),
                "R40Q_SUPPRESS_POST_YIELD_CLEAR": "1",
            }
        )
        command = [
            str(PY),
            str(LAUNCHER),
            "phi4-mini",
            str(MODEL),
            str(raw_out),
            "unprofiled",
        ]
        executed_md5 = md5(STAMPED_GENERATE)
    else:
        command = [
            str(PY),
            str(CONTROL_DRIVER),
            "phi4-mini",
            str(MODEL),
            str(raw_out),
            "unprofiled",
        ]
        executed_md5 = md5(INSTALLED_GENERATE)
    header = (
        f"R40Q-ARM-ENV label={label} pair={spec['pair']} round={spec['round']} wheel={spec['wheel']} "
        f"suppressed={suppressed} repo={config['repo']} target={config['target']} wheel_md5={config['md5']} "
        f"driver={driver} driver_md5={md5(driver)} installed_generate_md5={INSTALLED_MD5} "
        f"executed_generate_md5={executed_md5} route=MLX_ROCM_R159=1\n"
        "R40Q-REGION-DEFINITION B=r70_probe.py:330-344 -> harness/run.py:252-257 -> generate_step\n"
    )
    with logfile.open("a") as handle:
        handle.write(header)
        handle.flush()
        log(
            f"R40Q-ARM-START label={label} remaining_s={left} driver_md5={md5(driver)} suppressed={suppressed}"
        )
        try:
            proc = subprocess.run(
                command,
                cwd=str(config["repo"]),
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=max(1, left + 15),
                check=False,
            )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            handle.write("R40Q-PROCESS-TIMEOUT\n")
            rc = 124
    (results / "phi4-mini.rc").write_text(f"{rc}\n")
    produced = raw_out / "phi4-mini-unprofiled.json"
    payload = None
    if produced.exists():
        (results / "phi4-mini.json").write_bytes(produced.read_bytes())
        try:
            payload = json.loads(produced.read_text())
            append_metrics(logfile, payload, spec)
        except Exception as exc:  # noqa: BLE001
            log(f"R40Q-METRICS-ERROR {type(exc).__name__}: {exc}")
    checks = {}
    failures = ["missing_result"]
    if payload is not None:
        checks, failures = assess(payload, spec, config, logfile)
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
        log(f"R40Q-ARM-VOID label={label} rc={rc} failures={failures}")
        return rc or 2
    log(f"R40Q-ARM-DONE label={label} rc=0 gates=PASS")
    return 0


def main():
    global LOCK_HANDLE
    if (OUT / "results/session.env").exists():
        raise RuntimeError("prior R40q session output present")
    for config in (PR, RESTORED):
        if git_head(config["repo"]) != config["head"]:
            raise RuntimeError(f"source head mismatch: {config['repo']}")
        if md5(config["target"] / "mlx/lib/libmlx.so") != config["md5"]:
            raise RuntimeError(f"wheel mismatch: {config['target']}")
    if md5(CONTROL_DRIVER) != CONTROL_MD5:
        raise RuntimeError("control driver md5 mismatch")
    if md5(INSTALLED_GENERATE) != INSTALLED_MD5 or md5(STAMPED_GENERATE) != STAMPED_MD5:
        raise RuntimeError("generate.py md5 mismatch")
    LOCK_HANDLE = (HOME / "gpu.lock.1").open("a")
    try:
        fcntl.flock(LOCK_HANDLE, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("GPU lock held")
    LOCK_HANDLE.write("r40q-post-yield\n")
    LOCK_HANDLE.flush()
    log(f"R40Q-START iso={START_ISO} cap_s={CAP_S} arms={len(ARMS)}")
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
                "arm_count": len(ARMS),
                "installed_generate_md5": INSTALLED_MD5,
                "stamped_generate_md5": STAMPED_MD5,
                "control_driver_md5": CONTROL_MD5,
                "drivers": {
                    "control": {
                        "path": str(CONTROL_DRIVER),
                        "md5": md5(CONTROL_DRIVER),
                    },
                    "launcher": {"path": str(LAUNCHER), "md5": md5(LAUNCHER)},
                    "installed_generate": {
                        "path": str(INSTALLED_GENERATE),
                        "md5": md5(INSTALLED_GENERATE),
                    },
                    "stamped_generate": {
                        "path": str(STAMPED_GENERATE),
                        "md5": md5(STAMPED_GENERATE),
                    },
                },
                "arms": ARMS,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    for spec in ARMS:
        rc = run_arm(spec)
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
        log(f"R40Q-EXCEPTION {type(exc).__name__}: {exc}")
        log(tb)
        rc = 1
    finally:
        finish(rc)
        if LOCK_HANDLE is not None:
            LOCK_HANDLE.close()
    raise SystemExit(rc)
