#!/usr/bin/env python3
"""R40i C9 minimal-rebuild session. Standard library only."""

import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

OUT = Path("<HOME>/r40i-session-20261222")
REPO = Path("<HOME>/r72-packed-read-v2-pr")
PR_REPO = Path("<HOME>/r72-pr-control-20261222")
TARGET = Path("<HOME>/r112-pristine-target-20261222")
PR_TARGET = Path("<HOME>/r72-pr-target-20261221")
BUILD = Path("<HOME>/r112-pristine-build-20261222")
VENV = Path("<HOME>/.venvs/mlx-rocm-p13")
PY = VENV / "bin/python"
PYROOT = VENV / "lib/python3.14/site-packages"
PROBE = Path("<HOME>/r168-build/r168_probe.py")
UV = Path("<HOME>/.local/bin/uv")
RESTORED_HEAD = "573233c96e954578636116f867351707b407f989"
PR_HEAD = "ff7bb2589018cc079e375d65d5d44e89dc19fffc"
KNOWN_GOOD_HEAD = "ba7c28dfcd769a49b804f5d7c5306606d000cd55"
PR_MD5 = "637ff91e27b1ed966bec41335bd6e674"
CAP_S = 600
START_EPOCH = int(time.time())
START_ISO = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(START_EPOCH))
FAILED = 0
CAP_STOPPED = 0
RESTORED_MD5 = "NOT_BUILT"
(OUT / "logs").mkdir(parents=True, exist_ok=True)
(OUT / "results").mkdir(parents=True, exist_ok=True)
DRIVER_LOG = OUT / "logs/driver.log"


def log(message):
    line = f"{message}\n"
    try:
        with DRIVER_LOG.open("a") as handle:
            handle.write(line)
            handle.flush()
    except OSError:
        pass
    try:
        print(line, end="", flush=True)
    except OSError:
        pass


def remaining():
    return CAP_S - (int(time.time()) - START_EPOCH)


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


def base_env():
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("MLX_ROCM_"):
            del env[key]
    for key in (
        "FA_PROFILE",
        "R28_PHASE",
        "R140_PROMPT_JSON",
        "R141_PROMPT_JSON",
        "PYTHONPATH",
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


def run_process(command, env, logfile, cwd, timeout_s, arm_header=None):
    logfile.parent.mkdir(parents=True, exist_ok=True)
    with logfile.open("a") as handle:
        if arm_header:
            handle.write(arm_header)
            mlx_vars = {key: env[key] for key in env if key.startswith("MLX_ROCM_")}
            for key in sorted(mlx_vars):
                handle.write(f"{key}={mlx_vars[key]}\n")
            handle.write(
                "MLX_ROCM_VARS=" + ("EMPTY" if not mlx_vars else "NOT_EMPTY") + "\n"
            )
            handle.write(
                "ASSERTION=" + ("PASS" if not mlx_vars else "FAIL_VOID") + "\n"
            )
            handle.write(
                "DEFAULT_ROUTE="
                + ("no" if env.get("MLX_ROCM_R159") == "1" else "yes")
                + "\n"
            )
            handle.flush()
        try:
            proc = subprocess.run(
                command,
                cwd=str(cwd),
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=max(1, timeout_s + 15),
                check=False,
            )
            return proc.returncode
        except subprocess.TimeoutExpired:
            handle.write("R40I-PROCESS-TIMEOUT\n")
            return 124


def run_arm(group, repo, target, wheel_md5, route="off"):
    global FAILED, CAP_STOPPED
    left = remaining()
    if left <= 0:
        CAP_STOPPED = 1
        FAILED += 1
        log(f"R40I-CAP-STOP group={group} elapsed_s={CAP_S - left}")
        return 124
    root = OUT / group
    out = root / "phi4-mini-raw"
    results = root / "results"
    results.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    logfile = root / "phi4-mini.log"
    env = BASE_ENV.copy()
    env.update(
        {
            "PYTHONPATH": f"{target}:{PYROOT}",
            "R89_PYROOT": str(PYROOT),
            "R70_REPO": str(repo),
            "R70_EXPECTED_SO_MD5": wheel_md5,
            "R70_BINARY_SOURCE": f"R40I_{group}",
            "R70_REQUIRE_RESIDENCY": "0",
            "R70_REPS": "10",
            "R70_OUTPUT_GATE": "1",
            "R70_ENGINE_CHANGE": "R40I_C9_MINIMAL_REBUILD" if repo == REPO else "NONE",
            "R140_PROMPT_JSON": str(
                Path.home() / "r141-phi4-attempt3/phi4-prompt.json"
            ),
            "R141_PROMPT_JSON": str(
                Path.home() / "r141-phi4-attempt3/phi4-prompt.json"
            ),
        }
    )
    if route == "bad":
        env["MLX_ROCM_R159"] = "1"
    header = (
        f"R40I-ARM-ENV group={group} face=phi4-mini repo={repo} target={target} "
        f"wheel_md5={wheel_md5} route_mode={route}\n"
    )
    log(f"R40I-ARM-START group={group} route={route} remaining_s={left}")
    mlx_vars = {key: env[key] for key in env if key.startswith("MLX_ROCM_")}
    if mlx_vars:
        with logfile.open("a") as handle:
            handle.write(header)
            for key in sorted(mlx_vars):
                handle.write(f"{key}={mlx_vars[key]}\n")
            handle.write("MLX_ROCM_VARS=NOT_EMPTY\nASSERTION=FAIL_VOID\n")
        (results / "phi4-mini.rc").write_text("1\n")
        log(
            f"R40I-ARM-VOID group={group} expected_bad_case={route == 'bad'} mlx_vars={json.dumps(mlx_vars, sort_keys=True)}"
        )
        if route != "bad":
            FAILED += 1
        return 1
    rc = run_process(
        [
            "timeout",
            str(max(1, left)),
            str(PY),
            str(PROBE),
            "phi4-mini",
            str(Path.home() / "models/Phi-4-mini-instruct-q8full"),
            str(out),
            "unprofiled",
        ],
        env,
        logfile,
        repo,
        left,
        header,
    )
    (results / "phi4-mini.rc").write_text(f"{rc}\n")
    produced = out / "phi4-mini-unprofiled.json"
    if produced.exists():
        (results / "phi4-mini.json").write_bytes(produced.read_bytes())
    if rc != 0:
        FAILED += 1
    log(f"R40I-ARM-DONE group={group} route={route} rc={rc}")
    return rc


def build_restored():
    global FAILED, RESTORED_MD5
    left = remaining()
    if left <= 0:
        return 124
    if TARGET.exists() and any(TARGET.iterdir()):
        log(f"R40I-BUILD-ABORT target_not_empty={TARGET}")
        FAILED += 1
        return 2
    build_dir = BUILD / "temp.linux-x86_64-cpython-314/mlx.core"
    cmake = [
        "cmake",
        "-S",
        str(REPO),
        "-B",
        str(build_dir),
        "-DMLX_BUILD_ROCM=ON",
        "-DCMAKE_HIP_ARCHITECTURES=gfx1201",
        "-DMLX_BUILD_PYTHON_BINDINGS=ON",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_PREFIX_PATH=/opt/rocm",
        "-DPython_EXECUTABLE=" + str(PY),
    ]
    log(f"R40I-CONFIGURE-START remaining_s={left}")
    rc = run_process(cmake, BASE_ENV, OUT / "logs/configure.log", REPO, min(180, left))
    if rc != 0:
        FAILED += 1
        log(f"R40I-CONFIGURE-DONE rc={rc}")
        return rc
    left = remaining()
    install = [
        str(UV),
        "pip",
        "install",
        "--python",
        str(PY),
        "--no-deps",
        "--reinstall",
        "--no-cache",
        "--target",
        str(TARGET),
        str(REPO),
    ]
    install_env = BASE_ENV.copy()
    install_env["CMAKE_ARGS"] = (
        "-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm"
    )
    log(f"R40I-BUILD-START remaining_s={left}")
    rc = run_process(install, install_env, OUT / "logs/build.log", REPO, min(300, left))
    library = TARGET / "mlx/lib/libmlx.so"
    RESTORED_MD5 = md5(library) if library.exists() else "MISSING"
    symbols = 0
    if library.exists():
        symbols = sum(
            "rocm" in line
            for line in subprocess.check_output(
                ["nm", "-D", str(library)], text=True
            ).splitlines()
        )
    (OUT / "results/restored-build.env").write_text(
        f"build_rc={rc}\nlibrary={library}\nlibrary_md5={RESTORED_MD5}\nrocm_symbol_count={symbols}\nsource_head={git_head(REPO)}\n"
    )
    if rc != 0 or RESTORED_MD5 == "MISSING" or symbols <= 0:
        FAILED += 1
        log(f"R40I-BUILD-GATES FAIL rc={rc} md5={RESTORED_MD5} symbols={symbols}")
        return rc or 2
    log(f"R40I-BUILD-GATES PASS rc=0 md5={RESTORED_MD5} symbols={symbols}")
    return 0


def acceptance_checks():
    flash = "mlx/backend/rocm/flash_attention_wmma.hip"
    qmm = "mlx/backend/rocm/quantized/qmm.hip"
    known = subprocess.run(
        [
            "git",
            "-C",
            str(REPO),
            "diff",
            "--exit-code",
            KNOWN_GOOD_HEAD,
            "HEAD",
            "--",
            flash,
        ],
        check=False,
    ).returncode
    qmm_diff = subprocess.run(
        ["git", "-C", str(REPO), "diff", "--exit-code", PR_HEAD, "HEAD", "--", qmm],
        check=False,
    ).returncode
    names = subprocess.check_output(
        ["git", "-C", str(REPO), "diff", "--name-only", PR_HEAD, "HEAD", "--", "mlx/"],
        text=True,
    ).splitlines()
    valid = known == 0 and qmm_diff == 0 and names == [flash]
    (OUT / "results/acceptance.env").write_text(
        f"restored_head={git_head(REPO)}\npr_head={git_head(PR_REPO)}\nflash_vs_known_good={'PASS' if known == 0 else 'FAIL'}\nqmm_vs_pr={'PASS' if qmm_diff == 0 else 'FAIL'}\nrestore_vs_pr_files={','.join(names)}\npr_wheel_md5={md5(PR_TARGET / 'mlx/lib/libmlx.so')}\n"
    )
    if not valid:
        raise RuntimeError(f"acceptance failed: {names}")
    log("R40I-ACCEPTANCE PASS")


def main():
    global FAILED
    if (OUT / "results/session.env").exists():
        log(f"R40I-ABORT prior_session={OUT / 'results/session.env'}")
        return 2
    if git_head(REPO) != RESTORED_HEAD or git_head(PR_REPO) != PR_HEAD:
        log("R40I-PREFLIGHT FAIL source_head")
        return 2
    if md5(PR_TARGET / "mlx/lib/libmlx.so") != PR_MD5:
        log("R40I-PREFLIGHT FAIL pr_wheel")
        return 2
    acceptance_checks()
    lock = (Path.home() / "gpu.lock.1").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("R40I-ABORT gpu_lock_held")
        return 4
    lock.write("r40i-c9-minimal-rebuild\n")
    lock.flush()
    log(
        f"R40I-START iso={START_ISO} cap_s={CAP_S} restored_head={RESTORED_HEAD} pr_head={PR_HEAD}"
    )
    log("R40I-PREFLIGHT PASS")
    build_rc = build_restored()
    if build_rc == 0:
        for round_number in (1, 2):
            run_arm(f"paired/pr-round{round_number}", PR_REPO, PR_TARGET, PR_MD5)
            run_arm(f"paired/restored-round{round_number}", REPO, TARGET, RESTORED_MD5)
        run_arm("bad-case", REPO, TARGET, RESTORED_MD5, "bad")
    else:
        FAILED += 1
        log(f"R40I-STAGE2-SKIP build_rc={build_rc}")
    return FAILED


def finish(rc):
    done_epoch = int(time.time())
    done_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(done_epoch))
    elapsed = done_epoch - START_EPOCH
    (OUT / "results/session.env").write_text(
        f"start_iso={START_ISO}\nstart_epoch={START_EPOCH}\ndone_iso={done_iso}\ndone_epoch={done_epoch}\n"
        f"elapsed_s={elapsed}\nfailed={FAILED}\nrc={rc}\nrestored_wheel_md5={RESTORED_MD5}\n"
        f"pr_wheel_md5={PR_MD5}\nrestored_source_head={RESTORED_HEAD}\npr_source_head={PR_HEAD}\n"
        f"cap_s={CAP_S}\ncap_stopped={CAP_STOPPED}\ndecode=FROZEN\n"
    )
    log(
        f"R40I-SESSION-DONE iso={done_iso} elapsed_s={elapsed} rc={rc} failed={FAILED} cap_stopped={CAP_STOPPED}"
    )


def signal_exit(signum, _frame):
    raise RuntimeError(f"signal {signum}")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal_exit)
    signal.signal(signal.SIGINT, signal_exit)
    rc = 1
    try:
        rc = main()
    except Exception as exc:  # noqa: BLE001
        FAILED += 1
        log(f"R40I-EXCEPTION {type(exc).__name__}: {exc}")
        rc = 1
    finally:
        finish(rc)
    sys.exit(rc)
