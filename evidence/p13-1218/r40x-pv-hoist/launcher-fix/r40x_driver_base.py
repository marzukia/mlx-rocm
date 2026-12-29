#!/usr/bin/env python3
"""R40r: one capped build and one paired 2x2 session."""

import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HOME = Path(os.environ.get("R40_HOME", "<HOME>"))
OUT = HOME / "r40x-session"
REPO = HOME / "r40x-candidate"
PR_REPO = HOME / "r72-pr-control-20261222"
TARGET = HOME / "r40x-target"
PR_TARGET = HOME / "r72-pr-target-20261221"
BUILD = HOME / "r40x-build"
VENV = HOME / ".venvs/mlx-rocm-p13"
PY = VENV / "bin/python"
PYROOT = VENV / "lib/python3.14/site-packages"
PROBE = HOME / "r40x-tools/r40x_probe.py"
UV = HOME / ".local/bin/uv"
MODEL = HOME / "models/Phi-4-mini-instruct-q8full"
PROMPT = HOME / "r141-phi4-attempt3/phi4-prompt.json"
PR_HEAD = "ff7bb2589018cc079e375d65d5d44e89dc19fffc"
RESTORE_HEAD = "573233c96e954578636116f867351707b407f989"
REPAIR_SOURCE = "95e085ccac3b38eb863db3bffa9d80bf49b71322"
CANDIDATE_HEAD = "49782295e401f0f9c8c5f781bae7672a0dc18115"
PR_WHEEL_MD5 = "637ff91e27b1ed966bec41335bd6e674"
EXPECTED_IDS = [976, 88835, 540, 52186, 382, 261, 9800, 3675]
EXPECTED_STREAM_1 = "3cb65cad26f0a517"
EXPECTED_STREAM_8 = "adc48af7fc0a03dc"
EXPECTED_LOGITS = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
FLASH = "mlx/backend/rocm/flash_attention_wmma.hip"
QMM = "mlx/backend/rocm/quantized/qmm.hip"
CAP_S = 300
LABEL = "R40X"
START_EPOCH = int(time.time())
START_ISO = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(START_EPOCH))
FAILED = 0
CAP_STOPPED = 0
CANDIDATE_MD5 = "NOT_BUILT"
PR_MD5 = PR_WHEEL_MD5
LOCK_HANDLE = None
(OUT / "logs").mkdir(parents=True, exist_ok=True)
(OUT / "results").mkdir(parents=True, exist_ok=True)
DRIVER_LOG = OUT / "logs/driver.log"


def log(message):
    line = f"{message}\n"
    with DRIVER_LOG.open("a") as handle:
        handle.write(line)
        handle.flush()
    try:
        print(line, end="", flush=True)
    except BrokenPipeError:
        # The durable log is authoritative when the launcher closes stdout.
        sys.stdout = open(os.devnull, "w")  # noqa: SIM115


def remaining():
    return CAP_S - (int(time.time()) - START_EPOCH)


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


def git_blob(repo, rev, path):
    return subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", f"{rev}:{path}"], text=True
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


def run_process(command, env, logfile, cwd, timeout_s, arm_header=None, expected=None):
    logfile.parent.mkdir(parents=True, exist_ok=True)
    timeout_s = max(1, int(timeout_s))
    with logfile.open("a") as handle:
        if arm_header:
            handle.write(arm_header)
            actual = {key: env[key] for key in env if key.startswith("MLX_ROCM_")}
            wanted = expected or {}
            matches = actual == wanted
            handle.write(
                f"MLX_ROCM_VARS={'EMPTY' if not actual else ('EXPECTED_FLAGS' if matches else 'UNEXPECTED_FLAGS')}\n"
            )
            handle.write("ASSERTION=" + ("PASS" if matches else "FAIL_VOID") + "\n")
            handle.write(
                "DEFAULT_ROUTE="
                + ("no" if env.get("MLX_ROCM_PV_HOIST") == "1" else "yes")
                + "\n"
            )
            for key in sorted(actual):
                handle.write(f"{key}={actual[key]}\n")
            handle.flush()
        try:
            proc = subprocess.run(
                ["timeout", str(timeout_s)] + [str(value) for value in command],
                cwd=str(cwd),
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=timeout_s + 5,
                check=False,
            )
            return proc.returncode
        except subprocess.TimeoutExpired:
            handle.write("R40X-PROCESS-TIMEOUT\n")
            return 124


def preflight():
    global PR_MD5
    if git_head(REPO) != CANDIDATE_HEAD:
        raise RuntimeError(f"candidate head mismatch: {git_head(REPO)}")
    if git_head(PR_REPO) != PR_HEAD:
        raise RuntimeError(f"PR head mismatch: {git_head(PR_REPO)}")
    if subprocess.check_output(
        ["git", "-C", str(REPO), "status", "--porcelain"], text=True
    ).strip():
        raise RuntimeError("candidate worktree is not clean")
    names = subprocess.check_output(
        ["git", "-C", str(REPO), "diff", "--name-only", PR_HEAD, "HEAD", "--", "mlx/"],
        text=True,
    ).splitlines()
    if names != [FLASH]:
        raise RuntimeError(f"unexpected PR-tree delta: {names}")
    if git_blob(REPO, "HEAD", QMM) != git_blob(PR_REPO, PR_HEAD, QMM):
        raise RuntimeError("QMM differs from PR tip")
    if git_blob(REPO, "HEAD", FLASH) != git_blob(REPO, REPAIR_SOURCE, FLASH):
        raise RuntimeError("flash is not the banked R162 repair")
    library = PR_TARGET / "mlx/lib/libmlx.so"
    PR_MD5 = md5(library)
    if PR_MD5 != PR_WHEEL_MD5:
        raise RuntimeError(f"PR wheel mismatch: {PR_MD5}")
    for path in (PY, PROBE, UV, MODEL, PROMPT, library):
        if not path.exists():
            raise RuntimeError(f"missing preflight input: {path}")
    log(
        f"R40X-PREFLIGHT PASS candidate={CANDIDATE_HEAD} pr={PR_HEAD} restore={RESTORE_HEAD} repair_source={REPAIR_SOURCE}"
    )


def build_candidate():
    global FAILED, CAP_STOPPED, CANDIDATE_MD5
    left = remaining()
    if left <= 0:
        CAP_STOPPED = 1
        return 124
    if TARGET.exists() and any(TARGET.iterdir()):
        raise RuntimeError(f"target not empty: {TARGET}")
    build_dir = BUILD / "temp.linux-x86_64-cpython-314/mlx.core"
    cmake = [
        "cmake",
        "-S",
        REPO,
        "-B",
        build_dir,
        "-DMLX_BUILD_ROCM=ON",
        "-DCMAKE_HIP_ARCHITECTURES=gfx1201",
        "-DMLX_BUILD_PYTHON_BINDINGS=ON",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_PREFIX_PATH=/opt/rocm",
        "-DPython_EXECUTABLE=" + str(PY),
    ]
    log(f"{LABEL}-CONFIGURE-START remaining_s={left}")
    rc = run_process(cmake, BASE_ENV, OUT / "logs/configure.log", REPO, min(180, left))
    if rc != 0:
        FAILED += 1
        if rc == 124:
            CAP_STOPPED = 1
        log(f"R40X-CONFIGURE-DONE rc={rc}")
        return rc
    left = remaining()
    install = [
        UV,
        "pip",
        "install",
        "--python",
        PY,
        "--no-deps",
        "--reinstall",
        "--no-cache",
        "--target",
        TARGET,
        REPO,
    ]
    install_env = BASE_ENV.copy()
    install_env["CMAKE_ARGS"] = (
        "-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm"
    )
    log(f"{LABEL}-BUILD-START remaining_s={left}")
    rc = run_process(install, install_env, OUT / "logs/build.log", REPO, min(240, left))
    library = TARGET / "mlx/lib/libmlx.so"
    CANDIDATE_MD5 = md5(library) if library.exists() else "MISSING"
    symbols = 0
    if library.exists():
        symbols = sum(
            "rocm" in line
            for line in subprocess.check_output(
                ["nm", "-D", str(library)], text=True
            ).splitlines()
        )
    (OUT / "results/build.env").write_text(
        f"build_rc={rc}\nlibrary={library}\nlibrary_md5={CANDIDATE_MD5}\nrocm_symbol_count={symbols}\n"
        f"source_head={git_head(REPO)}\nbase_pr_head={PR_HEAD}\nrestore_head={RESTORE_HEAD}\nrepair_source={REPAIR_SOURCE}\n"
    )
    if rc != 0 or CANDIDATE_MD5 == "MISSING" or symbols <= 0:
        FAILED += 1
        if rc == 124:
            CAP_STOPPED = 1
        log(f"{LABEL}-BUILD-GATES FAIL rc={rc} md5={CANDIDATE_MD5} symbols={symbols}")
        return rc or 2
    log(f"{LABEL}-BUILD-GATES PASS rc=0 md5={CANDIDATE_MD5} symbols={symbols}")
    return 0


def expected_vars(route):
    return {"MLX_ROCM_PV_HOIST": "1"} if route == "flag" else {}


def run_arm(label, repo, target, wheel_md5, route):
    global FAILED, CAP_STOPPED
    left = remaining()
    if left <= 0:
        CAP_STOPPED = 1
        FAILED += 1
        log(f"R40X-CAP-STOP arm={label} elapsed_s={CAP_S - left}")
        return 124
    root = OUT / "arms" / label
    out = root / "raw"
    results = root / "results"
    out.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    logfile = root / "phi4-mini.log"
    env = BASE_ENV.copy()
    env.update(
        {
            "PYTHONPATH": f"{target}:{PYROOT}",
            "R89_PYROOT": str(PYROOT),
            "R70_REPO": str(repo),
            "R70_EXPECTED_SO_MD5": wheel_md5,
            "R70_BINARY_SOURCE": f"R40X_{label}",
            "R70_REQUIRE_RESIDENCY": "1",
            "R70_REPS": "10",
            "R70_OUTPUT_GATE": "1",
            "R70_ENGINE_CHANGE": "R40X_DW64_REPAIR" if repo == REPO else "NONE",
            "R140_PROMPT_JSON": str(PROMPT),
            "R141_PROMPT_JSON": str(PROMPT),
        }
    )
    wanted = expected_vars(route)
    if route == "flag":
        env["MLX_ROCM_PV_HOIST"] = "1"
    header = f"R40X-ARM-ENV arm={label} repo={repo} target={target} wheel_md5={wheel_md5} route_mode={route} prompt_tokens=978\n"
    actual = {key: env[key] for key in env if key.startswith("MLX_ROCM_")}
    if actual != wanted:
        with logfile.open("a") as handle:
            handle.write(header)
            handle.write("MLX_ROCM_VARS=UNEXPECTED_FLAGS\nASSERTION=FAIL_VOID\n")
        (results / "phi4-mini.rc").write_text("1\n")
        FAILED += 1
        log(
            f"R40X-ARM-VOID arm={label} actual={json.dumps(actual, sort_keys=True)} expected={json.dumps(wanted, sort_keys=True)}"
        )
        return 1
    log(
        f"R40X-ARM-START arm={label} route={route} remaining_s={left} reps=10 steady_n=9"
    )
    rc = run_process(
        [PY, PROBE, "phi4-mini", MODEL, out, "unprofiled"],
        env,
        logfile,
        repo,
        left,
        header,
        wanted,
    )
    (results / "phi4-mini.rc").write_text(f"{rc}\n")
    produced = out / "phi4-mini-unprofiled.json"
    if produced.exists():
        (results / "phi4-mini.json").write_bytes(produced.read_bytes())
    if rc != 0:
        FAILED += 1
    if rc == 124:
        CAP_STOPPED = 1
    if produced.exists():
        payload = json.loads(produced.read_text())
        gate = payload.get("output_gate") or {}
        steady = payload.get("steady") or {}
        summary = {
            "arm": label,
            "rc": rc,
            "valid": payload.get("valid"),
            "steady_n": steady.get("n"),
            "median_ms": steady.get("median_ms"),
            "spread_ms": steady.get("spread_ms"),
            "stream_sha": gate.get("stream_sha"),
            "logits_sha256": gate.get("logits_sha256"),
            "generated_token_ids": gate.get("generated_token_ids"),
            "top1_value": gate.get("top1_value"),
            "top1_minus_top10_margin": gate.get("top1_minus_top10_margin"),
            "hits": sum(
                (rep.get("hits") or 0)
                for rep in payload.get("reps", [])
                if not rep.get("cold")
            ),
            "inserts": sum(
                (rep.get("inserts") or 0)
                for rep in payload.get("reps", [])
                if not rep.get("cold")
            ),
            "evictions": sum(
                (rep.get("evictions") or 0)
                for rep in payload.get("reps", [])
                if not rep.get("cold")
            ),
        }
        log("R40X-ARM-RESULT " + json.dumps(summary, sort_keys=True))
    log(
        f"R40X-ARM-DONE arm={label} rc={rc} iso={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}"
    )
    return rc


def output_gate_pass(payload):
    gate = payload.get("output_gate") or {}
    margin = gate.get("top1_minus_top10_margin")
    return bool(
        payload.get("valid")
        and payload.get("complete")
        and gate.get("generated_token_ids") == EXPECTED_IDS
        and gate.get("stream_sha") == EXPECTED_STREAM_8
        and gate.get("logits_sha256") == EXPECTED_LOGITS
        and isinstance(gate.get("top1_value"), (int, float))
        and isinstance(margin, (int, float))
        and margin > 0
    )


def analyze():
    arms = {}
    for label in ("candidate-noflag", "candidate-flag", "pr-noflag", "pr-flag"):
        path = OUT / "arms" / label / "results/phi4-mini.json"
        if not path.exists():
            arms[label] = {"present": False, "output_gate_pass": False}
            continue
        payload = json.loads(path.read_text())
        steady = payload.get("steady") or {}
        gate = payload.get("output_gate") or {}
        reps = payload.get("reps", [])
        arms[label] = {
            "present": True,
            "valid": payload.get("valid"),
            "complete": payload.get("complete"),
            "steady_n": steady.get("n"),
            "median_ms": steady.get("median_ms"),
            "spread_ms": steady.get("spread_ms"),
            "walls_ms": steady.get("walls_ms"),
            "stream_sha": gate.get("stream_sha"),
            "logits_sha256": gate.get("logits_sha256"),
            "generated_token_ids": gate.get("generated_token_ids"),
            "top1_value": gate.get("top1_value"),
            "top1_minus_top10_margin": gate.get("top1_minus_top10_margin"),
            "top10_values": gate.get("top10_values"),
            "output_gate_pass": output_gate_pass(payload),
            "hits": sum((rep.get("hits") or 0) for rep in reps if not rep.get("cold")),
            "inserts": sum(
                (rep.get("inserts") or 0) for rep in reps if not rep.get("cold")
            ),
            "evictions": sum(
                (rep.get("evictions") or 0) for rep in reps if not rep.get("cold")
            ),
            "wheel_md5": payload.get("wheel_so_md5"),
            "repo_head": payload.get("repo_head"),
        }

    def median(label):
        return (arms.get(label) or {}).get("median_ms")

    def delta(left, right):
        a, b = median(left), median(right)
        return a - b if a is not None and b is not None else None

    comparisons = {
        "primary_pr_noflag_minus_candidate_flag_ms": delta(
            "pr-noflag", "candidate-flag"
        ),
        "alternate_pr_flag_minus_candidate_flag_ms": delta("pr-flag", "candidate-flag"),
        "candidate_noflag_minus_pr_noflag_ms": delta("candidate-noflag", "pr-noflag"),
        "candidate_noflag_minus_candidate_flag_ms": delta(
            "candidate-noflag", "candidate-flag"
        ),
        "pr_noflag_minus_pr_flag_ms": delta("pr-noflag", "pr-flag"),
    }
    primary = comparisons["primary_pr_noflag_minus_candidate_flag_ms"]
    all_valid = all((arm.get("valid") and arm.get("complete")) for arm in arms.values())
    all_outputs_pass = all(arm.get("output_gate_pass") for arm in arms.values())
    live = primary is not None and primary >= 12 and all_valid and all_outputs_pass
    dead = primary is None or primary < 12 or not all_outputs_pass
    analysis = {
        "status": "R40X_MEASURED",
        "cap_s": CAP_S,
        "primary_comparison": "pr_noflag_minus_candidate_flag",
        "arms": arms,
        "comparisons_ms": comparisons,
        "all_arms_valid": all_valid,
        "all_output_gates_pass": all_outputs_pass,
        "stack_live_candidate": live,
        "lever_evidenced_dead": dead,
        "minimum_gain_ms": 12,
        "measured_reference_ms": 14.528370,
        "decode": "FROZEN",
        "expected": {
            "token_ids": EXPECTED_IDS,
            "stream_1": EXPECTED_STREAM_1,
            "stream_8": EXPECTED_STREAM_8,
            "logits": EXPECTED_LOGITS,
        },
    }
    (OUT / "results/analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R40r paired 2x2 terminal",
        "",
        f"STATUS={analysis['status']} STACK_LIVE_CANDIDATE={live} LEVER_EVIDENCED_DEAD={dead}",
        f"PRIMARY_COMPARISON=pr_noflag_minus_candidate_flag GAIN_MS={primary}",
        f"ALTERNATE_COMPARISON=pr_flag_minus_candidate_flag GAIN_MS={comparisons['alternate_pr_flag_minus_candidate_flag_ms']}",
        f"ALL_ARMS_VALID={all_valid} ALL_OUTPUT_GATES_PASS={all_outputs_pass} DECODE=FROZEN",
        "ARMS=" + json.dumps(arms, sort_keys=True),
        "COMPARISONS_MS=" + json.dumps(comparisons, sort_keys=True),
        "ASSERTIONS: one build; one paired session; no percentages in this terminal.",
        "",
    ]
    (OUT / "terminal.md").write_text("\n".join(lines))
    log(
        "R40X-ANALYSIS "
        + json.dumps(
            {
                "stack_live_candidate": live,
                "lever_evidenced_dead": dead,
                "primary_gain_ms": primary,
                "all_output_gates_pass": all_outputs_pass,
            },
            sort_keys=True,
        )
    )


def finish(rc):
    done_epoch = int(time.time())
    done_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(done_epoch))
    (OUT / "results/session.env").write_text(
        f"start_iso={START_ISO}\nstart_epoch={START_EPOCH}\ndone_iso={done_iso}\ndone_epoch={done_epoch}\n"
        f"elapsed_s={done_epoch - START_EPOCH}\nfailed={FAILED}\nrc={rc}\ncap_s={CAP_S}\ncap_stopped={CAP_STOPPED}\n"
        f"candidate_wheel_md5={CANDIDATE_MD5}\npr_wheel_md5={PR_MD5}\ncandidate_source_head={CANDIDATE_HEAD}\n"
        f"pr_source_head={PR_HEAD}\nrestore_source_head={RESTORE_HEAD}\nrepair_source={REPAIR_SOURCE}\ndecode=FROZEN\n"
    )
    log(
        f"R40X-SESSION-DONE iso={done_iso} elapsed_s={done_epoch - START_EPOCH} rc={rc} failed={FAILED} cap_stopped={CAP_STOPPED}"
    )


def main():
    global FAILED
    if (OUT / "results/session.env").exists():
        raise RuntimeError("prior R40r session output present")
    preflight()
    global LOCK_HANDLE
    LOCK_HANDLE = (HOME / "gpu.lock.1").open("a")
    try:
        fcntl.flock(LOCK_HANDLE, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("GPU lock held")
    LOCK_HANDLE.write("r40x-dw64-paired-2x2\n")
    LOCK_HANDLE.flush()
    log(
        f"R40X-START iso={START_ISO} cap_s={CAP_S} candidate={CANDIDATE_HEAD} pr={PR_HEAD}"
    )
    build_rc = build_candidate()
    if build_rc == 0:
        run_arm("candidate-noflag", REPO, TARGET, CANDIDATE_MD5, "off")
        run_arm("candidate-flag", REPO, TARGET, CANDIDATE_MD5, "flag")
        run_arm("pr-noflag", PR_REPO, PR_TARGET, PR_MD5, "off")
        run_arm("pr-flag", PR_REPO, PR_TARGET, PR_MD5, "flag")
        analyze()
    else:
        FAILED += 1
        log(f"R40X-ARMS-SKIP build_rc={build_rc}")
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
        log(f"R40X-EXCEPTION {type(exc).__name__}: {exc}")
        rc = 1
    finally:
        finish(rc)
        if LOCK_HANDLE is not None:
            LOCK_HANDLE.close()
    sys.exit(rc)
