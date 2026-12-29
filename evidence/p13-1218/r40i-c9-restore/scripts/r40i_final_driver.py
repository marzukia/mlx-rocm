#!/usr/bin/env python3
"""R40i final 2x2 and trace-pair session. Standard library only."""

import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

OUT = Path("<HOME>/r40i-final-session-20261222")
REPO = Path("<HOME>/r72-packed-read-v2-pr")
PR_REPO = Path("<HOME>/r72-pr-control-20261222")
TARGET = Path("<HOME>/r112-final-target-20261222")
PR_TARGET = Path("<HOME>/r72-pr-target-20261221")
BUILD = Path("<HOME>/r112-final-build-20261222")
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
BATTERY_TRIGGERED = 0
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


def expected_vars(route):
    if route == "flag":
        return {"MLX_ROCM_R159": "1"}
    if route == "trace":
        return {"MLX_ROCM_R159": "1", "MLX_ROCM_QMM_PATH_TRACE": "1"}
    return {}


def run_process(command, env, logfile, cwd, timeout_s, arm_header=None, expected=None):
    logfile.parent.mkdir(parents=True, exist_ok=True)
    with logfile.open("a") as handle:
        if arm_header:
            handle.write(arm_header)
            actual = {key: env[key] for key in env if key.startswith("MLX_ROCM_")}
            wanted = expected or {}
            matches = actual == wanted
            state = (
                "EMPTY"
                if not actual
                else ("EXPECTED_FLAGS" if matches else "UNEXPECTED_FLAGS")
            )
            for key in sorted(actual):
                handle.write(f"{key}={actual[key]}\n")
            handle.write(f"MLX_ROCM_VARS={state}\n")
            handle.write("ASSERTION=" + ("PASS" if matches else "FAIL_VOID") + "\n")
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


def run_arm(group, face, model, prompt, repo, target, wheel_md5, route="off"):
    global FAILED, CAP_STOPPED
    left = remaining()
    if left <= 0:
        CAP_STOPPED = 1
        FAILED += 1
        log(f"R40I-CAP-STOP group={group} face={face} elapsed_s={CAP_S - left}")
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
            "R70_BINARY_SOURCE": f"R40I_{group}_{face}",
            "R70_REQUIRE_RESIDENCY": "0",
            "R70_REPS": "10",
            "R70_OUTPUT_GATE": "1",
            "R70_ENGINE_CHANGE": "R40I_C9_MINIMAL_REBUILD" if repo == REPO else "NONE",
            "R140_PROMPT_JSON": prompt,
            "R141_PROMPT_JSON": prompt,
        }
    )
    wanted = expected_vars(route)
    if route in ("flag", "trace", "bad"):
        env["MLX_ROCM_R159"] = "1"
    if route == "trace":
        env["MLX_ROCM_QMM_PATH_TRACE"] = "1"
    header = (
        f"R40I-ARM-ENV group={group} face={face} repo={repo} target={target} "
        f"wheel_md5={wheel_md5} route_mode={route}\n"
    )
    log(f"R40I-ARM-START group={group} face={face} route={route} remaining_s={left}")
    actual = {key: env[key] for key in env if key.startswith("MLX_ROCM_")}
    if actual != wanted:
        with logfile.open("a") as handle:
            handle.write(header)
            for key in sorted(actual):
                handle.write(f"{key}={actual[key]}\n")
            handle.write("MLX_ROCM_VARS=UNEXPECTED_FLAGS\nASSERTION=FAIL_VOID\n")
        (results / f"{face}.rc").write_text("1\n")
        log(
            f"R40I-ARM-VOID group={group} face={face} expected_bad_case={route == 'bad'} actual={json.dumps(actual, sort_keys=True)} expected={json.dumps(wanted, sort_keys=True)}"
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
        wanted,
    )
    (results / f"{face}.rc").write_text(f"{rc}\n")
    produced = out / f"{face}-unprofiled.json"
    if produced.exists():
        (results / f"{face}.json").write_bytes(produced.read_bytes())
    if rc != 0:
        FAILED += 1
    log(f"R40I-ARM-DONE group={group} face={face} route={route} rc={rc}")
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


def phi_args():
    return (
        "phi4-mini",
        str(Path.home() / "models/Phi-4-mini-instruct-q8full"),
        str(Path.home() / "r141-phi4-attempt3/phi4-prompt.json"),
    )


def run_cells():
    face, model, prompt = phi_args()
    for round_number in (1, 2):
        run_arm(
            f"cells/restored-noflag-round{round_number}",
            face,
            model,
            prompt,
            REPO,
            TARGET,
            RESTORED_MD5,
            "off",
        )
        run_arm(
            f"cells/restored-flag-round{round_number}",
            face,
            model,
            prompt,
            REPO,
            TARGET,
            RESTORED_MD5,
            "flag",
        )
        run_arm(
            f"cells/pr-noflag-round{round_number}",
            face,
            model,
            prompt,
            PR_REPO,
            PR_TARGET,
            PR_MD5,
            "off",
        )
        run_arm(
            f"cells/pr-flag-round{round_number}",
            face,
            model,
            prompt,
            PR_REPO,
            PR_TARGET,
            PR_MD5,
            "flag",
        )


def run_trace_pair():
    face, model, prompt = phi_args()
    for round_number in (1, 2):
        run_arm(
            f"trace/restored-flag-round{round_number}",
            face,
            model,
            prompt,
            REPO,
            TARGET,
            RESTORED_MD5,
            "flag",
        )
        run_arm(
            f"trace/restored-trace-round{round_number}",
            face,
            model,
            prompt,
            REPO,
            TARGET,
            RESTORED_MD5,
            "trace",
        )


def flag_mean():
    values = []
    for round_number in (1, 2):
        path = OUT / f"cells/restored-flag-round{round_number}/results/phi4-mini.json"
        if path.exists():
            payload = json.loads(path.read_text())
            value = (payload.get("steady") or {}).get("median_ms")
            if value is not None:
                values.append(value)
    return sum(values) / len(values) if len(values) == 2 else None


def run_conditional_battery():
    global BATTERY_TRIGGERED
    mean = flag_mean()
    triggered = mean is not None and abs(mean - 138.32497491966933) <= 3
    BATTERY_TRIGGERED = int(triggered)
    (OUT / "results/conditional-battery.env").write_text(
        f"triggered={int(triggered)}\nrestored_flag_mean_ms={mean if mean is not None else 'MISSING'}\nreference_ms=138.32497491966933\ntolerance_ms=3\n"
    )
    if not triggered:
        log(f"R40I-BATTERY-SKIP restored_flag_mean_ms={mean}")
        return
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
    log(f"R40I-BATTERY-START restored_flag_mean_ms={mean}")
    for round_number in (1, 2):
        for face, (model, prompt) in models.items():
            run_arm(
                f"battery/round{round_number}",
                face,
                model,
                prompt,
                REPO,
                TARGET,
                RESTORED_MD5,
                "off",
            )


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
    lock.write("r40i-final-2x2\n")
    lock.flush()
    log(
        f"R40I-START iso={START_ISO} cap_s={CAP_S} restored_head={RESTORED_HEAD} pr_head={PR_HEAD}"
    )
    log("R40I-PREFLIGHT PASS")
    build_rc = build_restored()
    if build_rc == 0:
        run_cells()
        run_trace_pair()
        run_conditional_battery()
        face, model, prompt = phi_args()
        run_arm("bad-case", face, model, prompt, REPO, TARGET, RESTORED_MD5, "bad")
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
        f"cap_s={CAP_S}\ncap_stopped={CAP_STOPPED}\ndecode=FROZEN\nconditional_battery_triggered={BATTERY_TRIGGERED}\n"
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
