#!/usr/bin/env python3
"""R40k churn-free paired phi4-mini test; no build."""

import fcntl
import importlib.util
import json
import signal
import time
import traceback
from pathlib import Path

HOME = Path("<HOME>")
OUT = HOME / "r40k-paired-20261222"
DRIVER = HOME / "r40i_third_driver.py"
RESTORED_MD5 = "0af191d941185962de2ba32eb3b8503f"
PR_MD5 = "637ff91e27b1ed966bec41335bd6e674"
RESTORED_HEAD = "573233c96e954578636116f867351707b407f989"
PR_HEAD = "ff7bb2589018cc079e375d65d5d44e89dc19fffc"

spec = importlib.util.spec_from_file_location("r40i_third", DRIVER)
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)

d.OUT = OUT
d.DRIVER_LOG = OUT / "logs/driver.log"
d.CAP_S = 420
now = int(time.time())
d.START_EPOCH = now
d.START_ISO = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))
d.FAILED = 0
d.CAP_STOPPED = 0
d.BATTERY_TRIGGERED = 0
d.RESTORED_MD5 = RESTORED_MD5
d.PR_MD5 = PR_MD5
d.BASE_ENV = d.base_env()
for directory in (OUT, OUT / "logs", OUT / "results"):
    directory.mkdir(parents=True, exist_ok=True)

lock_handle = None
original_run_process = d.run_process


def run_process(command, env, logfile, cwd, timeout_s, arm_header=None, expected=None):
    env["R70_REQUIRE_RESIDENCY"] = "1"
    return original_run_process(
        command, env, logfile, cwd, timeout_s, arm_header, expected
    )


d.run_process = run_process


def finish(rc):
    done_epoch = int(time.time())
    done_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(done_epoch))
    elapsed = max(0, done_epoch - d.START_EPOCH)
    (OUT / "results/session.env").write_text(
        f"start_iso={d.START_ISO}\nstart_epoch={d.START_EPOCH}\ndone_iso={done_iso}\ndone_epoch={done_epoch}\n"
        f"elapsed_s={elapsed}\nfailed={d.FAILED}\nrc={rc}\n"
        f"restored_wheel_md5={RESTORED_MD5}\npr_wheel_md5={PR_MD5}\n"
        f"restored_source_head={RESTORED_HEAD}\npr_source_head={PR_HEAD}\n"
        f"cap_s={d.CAP_S}\ncap_stopped={d.CAP_STOPPED}\ndecode=FROZEN\nbuild=NOT_RUN\n"
        "route=MLX_ROCM_R159=1\nsteady_n=9\n"
    )
    (OUT / "terminal.md").write_text(
        "# R40k paired phi4-mini terminal\n\n"
        f"STATUS=R40K_SESSION_RC_{rc}\n"
        f"ELAPSED_S={elapsed} CAP_S={d.CAP_S} CAP_STOPPED={d.CAP_STOPPED} FAILED={d.FAILED} RC={rc} DECODE=FROZEN BUILD=NOT_RUN\n"
        f"DONE iso={done_iso}\n"
    )
    d.log(
        f"R40K-SESSION-DONE iso={done_iso} elapsed_s={elapsed} rc={rc} failed={d.FAILED} cap_stopped={d.CAP_STOPPED}"
    )


def main():
    global lock_handle
    if (OUT / "results/session.env").exists():
        raise RuntimeError("prior R40k session output present")
    if d.git_head(d.REPO) != RESTORED_HEAD or d.git_head(d.PR_REPO) != PR_HEAD:
        raise RuntimeError("source head mismatch")
    if d.verify_wheels() != 0:
        return d.FAILED or 2
    lock_handle = (HOME / "gpu.lock.1").open("a")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("GPU lock held")
    lock_handle.write("r40k-paired-phi4\n")
    lock_handle.flush()
    d.log(
        f"R40K-START iso={d.START_ISO} cap_s={d.CAP_S} restored_head={RESTORED_HEAD} pr_head={PR_HEAD} build=NOT_RUN"
    )
    (OUT / "results/run-plan.json").write_text(
        json.dumps(
            {
                "status": "STARTED",
                "build": "NOT_RUN",
                "decode": "FROZEN",
                "restored_wheel_md5": RESTORED_MD5,
                "pr_wheel_md5": PR_MD5,
                "restored_source_head": RESTORED_HEAD,
                "pr_source_head": PR_HEAD,
                "cap_s": d.CAP_S,
                "tmpdir": "/var/tmp",
                "rounds": [1, 2],
                "steady_n": 9,
                "one_arm_per_process": True,
                "route": "MLX_ROCM_R159=1",
                "churn_gate": "evictions=0 in every rep of both arms",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    face, model, prompt = d.phi_args()
    for round_number in (1, 2):
        for label, repo, target, wheel in (
            ("restored", d.REPO, d.TARGET, RESTORED_MD5),
            ("pr", d.PR_REPO, d.PR_TARGET, PR_MD5),
        ):
            group = f"paired/{label}-round{round_number}"
            d.log(f"R40K-ARM-START group={group} face={face} route=MLX_ROCM_R159=1")
            rc = d.run_arm(group, face, model, prompt, repo, target, wheel, "on")
            d.log(f"R40K-ARM-DONE group={group} face={face} rc={rc}")
            if rc != 0:
                return rc
    return d.FAILED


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
        d.FAILED += 1
        tb = traceback.format_exc()
        (OUT / "traceback.txt").write_text(tb)
        d.log(f"R40K-EXCEPTION {type(exc).__name__}: {exc}")
        d.log(tb)
        rc = 1
    finally:
        finish(rc)
        if lock_handle is not None:
            lock_handle.close()
    raise SystemExit(rc)
