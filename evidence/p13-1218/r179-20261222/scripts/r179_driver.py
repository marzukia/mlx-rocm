#!/usr/bin/env python3
"""Run two rotated R179 pairs on one wheel under the GPU lock."""

import fcntl
import json
import os
import resource
import shutil
import signal
import subprocess
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

HOME = Path(os.environ.get("R179_REMOTE_HOME", "<HOME>"))
ROOT = Path(os.environ.get("R179_ROOT", "/var/tmp/r179-20261222"))
SCRIPTS = Path(os.environ.get("R179_SCRIPTS", "/var/tmp/r179-scripts"))
REPO = HOME / "r72-pr-control-20261222"
TARGET = HOME / "r72-pr-target-20261221"
PY = HOME / ".venvs/mlx-rocm-p13/bin/python"
PYROOT = HOME / ".venvs/mlx-rocm-p13/lib/python3.14/site-packages"
PROFILER = Path(
    os.environ.get(
        "R179_PROFILER",
        "<MODELS>/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3",
    )
)
MODEL = HOME / "models/Phi-4-mini-instruct-q8full"
EXPECTED_MD5 = "637ff91e27b1ed966bec41335bd6e674"
EXPECTED_HEAD = "ff7bb2589018cc079e375d65d5d44e89dc19fffc"
CAP_S = 300
START_EPOCH = int(time.time())
START_ISO = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
FAILED = 0
CAP_STOPPED = 0
LOCK_HANDLE = None


def iso(epoch):
    return datetime.fromtimestamp(epoch, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(message):
    line = f"{message} iso={iso(int(time.time()))}"
    with (ROOT / "logs/driver.log").open("a") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


def finish(rc):
    done_epoch = int(time.time())
    elapsed = max(0, done_epoch - START_EPOCH)
    (ROOT / "results").mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/session.env").write_text(
        f"start_iso={START_ISO}\nstart_epoch={START_EPOCH}\n"
        f"done_iso={iso(done_epoch)}\ndone_epoch={done_epoch}\nelapsed_s={elapsed}\n"
        f"rc={rc}\nfailed={FAILED}\ncap_s={CAP_S}\ncap_stopped={CAP_STOPPED}\n"
        f"wheel_md5={EXPECTED_MD5}\nsource_head={EXPECTED_HEAD}\n"
        "decode=FROZEN\nbuild=NOT_RUN\ngpu_used=true\n"
        f"lock_file={HOME / 'gpu.lock.1'}\nlock_acquired=true\n"
    )
    log(
        f"R179-SESSION-DONE elapsed_s={elapsed} rc={rc} failed={FAILED} "
        f"cap_stopped={CAP_STOPPED}"
    )


def run_arm(session, flag):
    global FAILED, CAP_STOPPED
    label = f"{session}-{flag}"
    result = ROOT / "results" / f"{label}.json"
    logfile = ROOT / "logs" / f"{label}.log"
    trace = ROOT / "traces" / label
    trace.mkdir(parents=True, exist_ok=True)
    remaining = CAP_S - (int(time.time()) - START_EPOCH)
    if remaining <= 0:
        CAP_STOPPED = 1
        log(f"R179-CAP-STOP label={label}")
        return 124
    env = os.environ.copy()
    for name in (
        "MLX_ROCM_QMV_NO_TILED",
        "MLX_ROCM_QMV_TILE_N",
        "MLX_ROCM_QMV_6BIT_SLOW",
        "MLX_ROCM_QMM_DEQUANT_GEMM",
        "MLX_ROCM_QMM_DEQUANT_M_THRESHOLD",
        "MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES",
        "MLX_ROCM_QMM_DEQUANT_CACHE_SIZE",
        "MLX_ROCM_QMM_FUSED_UNPACK",
        "MLX_ROCM_QMM_ROW_REUSE",
        "MLX_ROCM_WMMA_QMM",
        "MLX_ROCM_LAST_POS_LOGITS",
        "MLX_ROCM_LAST_POS_DEBUG",
        "R140_PROMPT_JSON",
        "R141_PROMPT_JSON",
        "R115_TIMER_ARM",
        "FA_PROFILE",
    ):
        env.pop(name, None)
    env.update(
        {
            "HOME": "/var/tmp",
            "TMPDIR": "/var/tmp",
            "XDG_CACHE_HOME": "/var/tmp",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "ROCR_VISIBLE_DEVICES": "0",
            "PYTHONPATH": f"{TARGET}:{PYROOT}",
            "R179_REPO": str(REPO),
            "R179_EXPECTED_SO_MD5": EXPECTED_MD5,
            "R179_OUTPUT_REFERENCE": str(ROOT / "reference/graded-phi4.json"),
            "R179_LABEL": label,
            "R179_FLAG_ON": "1" if flag == "on" else "0",
            "MLX_ROCM_QMV_USE_WARP": "1" if flag == "on" else "0",
            "MLX_ROCM_QMM_PATH_TRACE": "1",
            "MLX_ROCM_RETILE_ATTENTION": "0",
        }
    )
    command = [
        "timeout",
        "-k",
        "5",
        str(remaining),
        str(PROFILER),
        "--kernel-trace",
        "-d",
        str(trace),
        "-f",
        "csv",
        "--",
        str(PY),
        str(SCRIPTS / "r179_probe.py"),
        str(MODEL),
        str(result),
    ]
    log(
        f"R179-ARM-START label={label} flag={flag} wheel_md5={EXPECTED_MD5} "
        f"reps=5 remaining_s={remaining}"
    )
    with logfile.open("w") as handle:
        completed = subprocess.run(
            command,
            cwd=REPO,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    rc = completed.returncode
    if rc == 124:
        CAP_STOPPED = 1
    if not result.exists():
        result.write_text(
            json.dumps(
                {
                    "status": "ERROR",
                    "label": label,
                    "complete": False,
                    "output_gate_passed": False,
                    "driver_rc": rc,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
    if rc != 0:
        FAILED += 1
    log(f"R179-ARM-DONE label={label} rc={rc} remaining_s={remaining}")
    return rc


def main():
    global LOCK_HANDLE
    if ROOT.exists() and any(ROOT.iterdir()):
        raise RuntimeError(f"output directory not empty: {ROOT}")
    for path in (PY, PROFILER, MODEL, REPO, TARGET / "mlx/lib/libmlx.so"):
        if not path.exists():
            raise RuntimeError(f"missing required path: {path}")
    actual_md5 = subprocess.check_output(
        ["md5sum", str(TARGET / "mlx/lib/libmlx.so")], text=True
    ).split()[0]
    actual_head = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual_md5 != EXPECTED_MD5 or actual_head != EXPECTED_HEAD:
        raise RuntimeError("wheel or source head mismatch")
    if subprocess.check_output(
        ["git", "-C", str(REPO), "status", "--porcelain"], text=True
    ).strip():
        raise RuntimeError("reference repo is not clean")
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    (ROOT / "results").mkdir(parents=True, exist_ok=True)
    (ROOT / "reference").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SCRIPTS / "graded-phi4.json", ROOT / "reference/graded-phi4.json")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    LOCK_HANDLE = (HOME / "gpu.lock.1").open("a")
    try:
        fcntl.flock(LOCK_HANDLE, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("GPU lock held")
    log(
        f"R179-START cap_s={CAP_S} wheel_md5={EXPECTED_MD5} "
        f"source_head={EXPECTED_HEAD} build=NOT_RUN decode=FROZEN"
    )
    plan = {
        "status": "STARTED",
        "build": "NOT_RUN",
        "decode": "FROZEN",
        "cap_s": CAP_S,
        "wheel_md5": EXPECTED_MD5,
        "wheel_source_head": EXPECTED_HEAD,
        "record_base": "9cedc895686f76560e075473667242cac0498bef",
        "reference": "reference/graded-phi4.json",
        "prompt_tokens": 978,
        "reps_per_arm": 5,
        "wall_statistic": "median_of_all_five_prompt_only_reps",
        "output_gate": "untimed eight-token stream plus full last-logits SHA256",
        "route_proof": "rocprofv3 full kernel trace; qmv_tiled_kernel launches overlapping each rep interval",
        "profiler_filter": "none_full_kernel_trace",
        "order": [
            {"session": "session1", "arms": ["off", "on"]},
            {"session": "session2", "arms": ["on", "off"]},
        ],
        "common_env": {
            "MLX_ROCM_QMM_PATH_TRACE": "1",
            "MLX_ROCM_RETILE_ATTENTION": "0",
        },
        "flag_env": {"off": "MLX_ROCM_QMV_USE_WARP=0", "on": "MLX_ROCM_QMV_USE_WARP=1"},
        "hard_stop_s": CAP_S,
    }
    (ROOT / "results/run-plan.json").write_text(
        json.dumps(plan, indent=2, sort_keys=True) + "\n"
    )
    for session, order in (("session1", ("off", "on")), ("session2", ("on", "off"))):
        for flag in order:
            run_arm(session, flag)
    return 1 if FAILED else 0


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
        if ROOT.exists():
            (ROOT / "traceback.txt").write_text(tb)
        print(f"R179-EXCEPTION {type(exc).__name__}: {exc}", flush=True)
        rc = 1
    finally:
        if ROOT.exists():
            finish(rc)
        if LOCK_HANDLE is not None:
            LOCK_HANDLE.close()
    raise SystemExit(rc)
