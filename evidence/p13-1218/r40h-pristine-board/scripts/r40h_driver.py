#!/usr/bin/env python3
"""R40f two-stage capped session. No third-party imports."""

import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

OUT = Path("<HOME>/r40h-session-20261221")
PR_REPO = Path("<HOME>/r72-packed-read-v2-pr")
PR_TARGET = Path("<HOME>/r72-pr-target-20261221")
R159_REPO = Path("<HOME>/r159-window")
R159_TARGET = Path("<HOME>/r40f-r159-target-20261221")
R159_BUILD = Path("<HOME>/r40f-r159-build-20261221")
VENV = Path("<HOME>/.venvs/mlx-rocm-p13")
PY = VENV / "bin/python"
PYROOT = VENV / "lib/python3.14/site-packages"
PROBE = Path("<HOME>/r168-build/r168_probe.py")
UV = Path("<HOME>/.local/bin/uv")
PR_HEAD = "ff7bb2589018cc079e375d65d5d44e89dc19fffc"
PR_MD5 = "637ff91e27b1ed966bec41335bd6e674"
R159_HEAD = "ba7c28dfcd769a49b804f5d7c5306606d000cd55"
R159_MD5 = "ede5192c6c827d3df51bf70b3ec4537b"
CAP_S = 420
START_EPOCH = int(time.time())
START_ISO = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(START_EPOCH))
FAILED = 0
CAP_STOPPED = 0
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
    import hashlib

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
            for key in sorted(env):
                if key.startswith("MLX_ROCM_"):
                    handle.write(f"{key}={env[key]}\n")
            mlx_vars = {key: env[key] for key in env if key.startswith("MLX_ROCM_")}
            handle.write(
                "MLX_ROCM_VARS=" + ("EMPTY" if not mlx_vars else "NOT_EMPTY") + "\n"
            )
            handle.write(
                "ASSERTION=" + ("PASS" if not mlx_vars else "FAIL_VOID") + "\n"
            )
            default_route = "no" if env.get("MLX_ROCM_R159") == "1" else "yes"
            handle.write(f"DEFAULT_ROUTE={default_route}\n")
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
            handle.write("R40H-PROCESS-TIMEOUT\n")
            return 124


def run_arm(group, face, model, prompt, repo, target, wheel_md5, route):
    global FAILED, CAP_STOPPED
    left = remaining()
    if left <= 0:
        CAP_STOPPED = 1
        FAILED += 1
        log(f"R40H-CAP-STOP group={group} face={face} elapsed_s={CAP_S - left}")
        return 124
    root = OUT / group
    out = root / f"{face}-raw"
    results = root / "results"
    results.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    logfile = root / f"{face}.log"
    env = BASE_ENV.copy()
    env.update(
        {
            "PYTHONPATH": f"{target}:{PYROOT}",
            "R89_PYROOT": str(PYROOT),
            "R70_REPO": str(repo),
            "R70_EXPECTED_SO_MD5": wheel_md5,
            "R70_BINARY_SOURCE": f"R40H_{group}_{face}",
            "R70_REQUIRE_RESIDENCY": "0",
            "R70_REPS": "10",
            "R70_OUTPUT_GATE": "1",
            "R140_PROMPT_JSON": prompt,
            "R141_PROMPT_JSON": prompt,
        }
    )
    if route in ("on", "bad"):
        env["MLX_ROCM_R159"] = "1"
    header = (
        f"R40H-ARM-ENV group={group} face={face} repo={repo} target={target} "
        f"wheel_md5={wheel_md5} route_mode={route}\n"
    )
    log(f"R40H-ARM-START group={group} face={face} route={route} remaining_s={left}")
    mlx_vars = {key: env[key] for key in env if key.startswith("MLX_ROCM_")}
    if mlx_vars:
        with logfile.open("a") as handle:
            handle.write(header)
            for key in sorted(mlx_vars):
                handle.write(f"{key}={mlx_vars[key]}\n")
            handle.write("MLX_ROCM_VARS=NOT_EMPTY\nASSERTION=FAIL_VOID\n")
        (results / f"{face}.rc").write_text("1\n")
        log(
            f"R40H-ARM-VOID group={group} face={face} expected_bad_case={route == 'bad'} mlx_vars={json.dumps(mlx_vars, sort_keys=True)}"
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
            face,
            model,
            str(out),
            "unprofiled",
        ],
        env,
        logfile,
        repo,
        left,
        header,
    )
    (results / f"{face}.rc").write_text(f"{rc}\n")
    produced = out / f"{face}-unprofiled.json"
    if produced.exists():
        (results / f"{face}.json").write_bytes(produced.read_bytes())
    if rc != 0:
        FAILED += 1
    log(f"R40H-ARM-DONE group={group} face={face} route={route} rc={rc}")
    return rc


def build_r159():
    global FAILED
    left = remaining()
    if left <= 0:
        return 124
    if R159_TARGET.exists() and any(R159_TARGET.iterdir()):
        log(f"R40H-BUILD-ABORT target_not_empty={R159_TARGET}")
        FAILED += 1
        return 2
    build_dir = R159_BUILD / "temp.linux-x86_64-cpython-314/mlx.core"
    cmake = [
        "cmake",
        "-S",
        str(R159_REPO),
        "-B",
        str(build_dir),
        "-DMLX_BUILD_ROCM=ON",
        "-DCMAKE_HIP_ARCHITECTURES=gfx1201",
        "-DMLX_BUILD_PYTHON_BINDINGS=ON",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_PREFIX_PATH=/opt/rocm",
        "-DPython_EXECUTABLE=" + str(PY),
    ]
    log(f"R40H-R159-CONFIGURE-START remaining_s={left}")
    rc = run_process(
        cmake, BASE_ENV, OUT / "logs/r159-configure.log", R159_REPO, min(180, left)
    )
    if rc != 0:
        FAILED += 1
        log(f"R40H-R159-CONFIGURE-DONE rc={rc}")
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
        str(R159_TARGET),
        str(R159_REPO),
    ]
    install_env = BASE_ENV.copy()
    install_env["CMAKE_ARGS"] = (
        "-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm"
    )
    log(f"R40H-R159-BUILD-START remaining_s={left}")
    rc = run_process(
        install, install_env, OUT / "logs/r159-build.log", R159_REPO, min(240, left)
    )
    library = R159_TARGET / "mlx/lib/libmlx.so"
    actual_md5 = md5(library) if library.exists() else "MISSING"
    symbols = 0
    if library.exists():
        symbols = sum(
            "rocm" in line
            for line in subprocess.check_output(
                ["nm", "-D", str(library)], text=True
            ).splitlines()
        )
    (OUT / "results/r159-build.env").write_text(
        f"build_rc={rc}\nlibrary={library}\nlibrary_md5={actual_md5}\nrocm_symbol_count={symbols}\nsource_head={git_head(R159_REPO)}\n"
    )
    if rc != 0 or actual_md5 != R159_MD5 or symbols <= 0:
        FAILED += 1
        log(f"R40H-R159-BUILD-GATES FAIL rc={rc} md5={actual_md5} symbols={symbols}")
        return rc or 2
    log(f"R40H-R159-BUILD-GATES PASS rc=0 md5={actual_md5} symbols={symbols}")
    return 0


def main():
    if (OUT / "results/session.env").exists():
        log(f"R40H-ABORT prior_session={OUT / 'results/session.env'}")
        return 2
    if git_head(PR_REPO) != PR_HEAD or md5(PR_TARGET / "mlx/lib/libmlx.so") != PR_MD5:
        log("R40H-PREFLIGHT FAIL pr_source_or_wheel")
        return 2
    if (
        git_head(R159_REPO) != R159_HEAD
        or md5(R159_TARGET / "mlx/lib/libmlx.so") != R159_MD5
    ):
        log("R40H-PREFLIGHT FAIL r159_source_or_wheel")
        return 2
    lock = (Path.home() / "gpu.lock.1").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("R40H-ABORT gpu_lock_held")
        return 4
    lock.write("r40h-pristine\n")
    lock.flush()
    log(
        f"R40H-START iso={START_ISO} cap_s={CAP_S} pr_head={PR_HEAD} pr_wheel={PR_MD5} r159_head={R159_HEAD}"
    )
    log("R40H-PREFLIGHT PASS")
    models = {
        "llama32-3b": (
            str(
                Path.home()
                / ".cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e"
            ),
            str(Path.home() / "r140-partition/llama32-prompt.json"),
        ),
        "phi4-mini": (
            str(Path.home() / "models/Phi-4-mini-instruct-q8full"),
            str(Path.home() / "r141-phi4-attempt3/phi4-prompt.json"),
        ),
        "mistral-7b": (
            str(
                Path.home()
                / ".cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5"
            ),
            "",
        ),
        "llama31-8b": (
            str(
                Path.home()
                / ".cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/90215b22ec18e72f623dde2ea7af4097025160e2"
            ),
            "",
        ),
        "gemma-4-e4b": (str(Path.home() / "models/gemma-4-e4b-it-4bit"), ""),
        "qwen35-4b": (
            str(
                Path.home()
                / ".cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-4bit/snapshots/0e7ffd5c629ef7719d4cbc04069232580bfa9d9c"
            ),
            "",
        ),
        "nemotron-e4b": (str(Path.home() / "models/Nemotron-3.5-Bolt-E4B-4bit"), ""),
    }
    for round_number in (1, 2):
        for face, (model, prompt) in models.items():
            run_arm(
                f"stage1/round{round_number}",
                face,
                model,
                prompt,
                PR_REPO,
                PR_TARGET,
                PR_MD5,
                "off",
            )
    phi_model, phi_prompt = models["phi4-mini"]
    for round_number in (1, 2):
        run_arm(
            f"stage2/r159-pristine-round{round_number}",
            "phi4-mini",
            phi_model,
            phi_prompt,
            R159_REPO,
            R159_TARGET,
            R159_MD5,
            "off",
        )
    run_arm(
        "bad-case",
        "phi4-mini",
        phi_model,
        phi_prompt,
        PR_REPO,
        PR_TARGET,
        PR_MD5,
        "bad",
    )
    return FAILED


def finish(rc):
    done_epoch = int(time.time())
    done_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(done_epoch))
    elapsed = done_epoch - START_EPOCH
    (OUT / "results/session.env").write_text(
        f"start_iso={START_ISO}\nstart_epoch={START_EPOCH}\ndone_iso={done_iso}\ndone_epoch={done_epoch}\n"
        f"elapsed_s={elapsed}\nfailed={FAILED}\nrc={rc}\npr_wheel_md5={PR_MD5}\n"
        f"pr_source_head={PR_HEAD}\nr159_source_head={R159_HEAD}\ncap_s={CAP_S}\ncap_stopped={CAP_STOPPED}\ndecode=FROZEN\n"
    )
    log(
        f"R40H-SESSION-DONE iso={done_iso} elapsed_s={elapsed} rc={rc} failed={FAILED} cap_stopped={CAP_STOPPED}"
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
        log(f"R40H-EXCEPTION {type(exc).__name__}: {exc}")
        rc = 1
    finally:
        finish(rc)
    sys.exit(rc)
