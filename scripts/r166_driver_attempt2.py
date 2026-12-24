#!/usr/bin/env python3
"""R166 one-line width repair build and six-arm paired session."""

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
RESTORED_REPO = HOME / "r166-host-allocation-20261222"
PR_REPO = HOME / "r72-pr-control-20261222"
PR_TARGET = HOME / "r72-pr-target-20261221"
BASE_HEAD = "573233c96e954578636116f867351707b407f989"
PR_HEAD = "ff7bb2589018cc079e375d65d5d44e89dc19fffc"
PR_MD5 = "637ff91e27b1ed966bec41335bd6e674"
SOURCE_SCRIPTS = HOME / "r40r-denominator-board-20261222-attempt3/scripts"
BUILD_ROOT = HOME / "r166-host-build-20261222"
BUILD_VENV = BUILD_ROOT / "venv"
CANDIDATE_TARGET = HOME / "r166-host-target-20261222"
P13 = HOME / ".venvs/mlx-rocm-p13"
P13_PYROOT = P13 / "lib/python3.14/site-packages"
PY = P13 / "bin/python"
UV = HOME / ".local/bin/uv"
OUT = HOME / "r166-host-session-20261222-attempt2"
PROBE = OUT / "scripts/r166_probe.py"
WRAPPER = OUT / "scripts/prompt_override_runner.py"
EXPECTED_FILE = OUT / "scripts/expected_pins.json"
MODEL = HOME / "models/Phi-4-mini-instruct-q8full"
PROMPT = HOME / "r141-phi4-attempt3/phi4-prompt.json"
FACE = "phi4-mini"
CAP_S = 420
START_EPOCH = int(time.time())
START_ISO = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(START_EPOCH))
DRIVER_LOG = OUT / "logs/driver.log"
BUILD_LOG = OUT / "logs/build.log"
LOCK_HANDLE = None
FAILED = 0
CAP_STOPPED = 0
RAN = []
FAILED_CELLS = []
EXPECTED = None
CANDIDATE_HEAD = None
CANDIDATE_MD5 = None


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


def log(message):
    with DRIVER_LOG.open("a") as handle:
        handle.write(message + "\n")
        handle.flush()
    try:
        print(message, flush=True)
    except BrokenPipeError:
        pass


def base_env():
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("MLX_ROCM_", "R40R_", "R70_", "R166_")):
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


def write_terminal(rc, done_iso, elapsed):
    (OUT / "terminal.md").write_text(
        "# R166 machine terminal\n\n"
        f"R166-START iso={START_ISO} CAP_S={CAP_S}\n"
        f"R166-DONE iso={done_iso} ELAPSED_S={elapsed} RC={rc} CAP_STOPPED={CAP_STOPPED}\n"
        f"BUILD_RC={0 if CANDIDATE_MD5 else 1} EXCEPTION_COUNT={FAILED} RAN_COUNT={len(RAN)} NOT_RUN_COUNT={6-len(RAN)}\n"
        "DECODE=FROZEN NO_PERCENTAGE_IN_TERMINAL=TRUE NO_VERDICT_WORD_IN_TERMINAL=TRUE PULL_REQUEST=NONE MERGE=NONE VLLM=UNTOUCHED\n"
    )


def finish(rc):
    global FAILED
    done_epoch = int(time.time())
    done_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(done_epoch))
    elapsed = max(0, done_epoch - START_EPOCH)
    not_run = [spec["label"] for spec in ARMS if spec["label"] not in RAN]
    values = {
        "start_iso": START_ISO,
        "start_epoch": str(START_EPOCH),
        "done_iso": done_iso,
        "done_epoch": str(done_epoch),
        "elapsed_s": str(elapsed),
        "rc": str(rc),
        "failed": str(FAILED),
        "cap_s": str(CAP_S),
        "cap_stopped": str(CAP_STOPPED),
        "decode": "FROZEN",
        "arm_count": "6",
        "ran_count": str(len(RAN)),
        "not_run_count": str(len(not_run)),
        "ran_cells": ",".join(RAN),
        "not_run_cells": ",".join(not_run),
        "failed_cells": ",".join(FAILED_CELLS),
        "candidate_source_head": str(CANDIDATE_HEAD),
        "candidate_library_md5": str(CANDIDATE_MD5),
        "pr_source_head": PR_HEAD,
        "pr_library_md5": PR_MD5,
        "no_percentage_in_terminal": "true",
        "no_verdict_word_in_terminal": "true",
    }
    (OUT / "results/session.env").write_text(
        "".join(f"{k}={v}\n" for k, v in values.items())
    )
    write_terminal(rc, done_iso, elapsed)
    log(
        f"R166-SESSION-DONE iso={done_iso} elapsed_s={elapsed} rc={rc} failed={FAILED} cap_stopped={CAP_STOPPED}"
    )


def run_logged(command, logfile, env, cwd, timeout_s, start_line, done_line):
    left = max(1, timeout_s)
    with logfile.open("a") as handle:
        handle.write(start_line + "\n")
        handle.write("R166-COMMAND=" + json.dumps(command, sort_keys=True) + "\n")
        handle.flush()
        try:
            proc = subprocess.run(
                command,
                cwd=str(cwd),
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=left,
                check=False,
            )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            handle.write("R166-PROCESS-TIMEOUT\n")
            rc = 124
        handle.write(done_line.format(rc=rc) + "\n")
        handle.flush()
    return rc


def prepare_scripts():
    for name in ("prompt_override_runner.py", "expected_pins.json"):
        shutil.copy2(SOURCE_SCRIPTS / name, OUT / "scripts" / name)
    source = SOURCE_SCRIPTS / "r115_probe.py"
    if md5(source) != "827fc065c4d507d7549af16a45b98846":
        raise RuntimeError("frozen probe digest mismatch")
    text = source.read_text()
    needle = "    model, tok, model_dir = R.load_engine(model_src)\n"
    if text.count(needle) != 1:
        raise RuntimeError("probe load site mismatch")
    instrument = needle + (
        '    config_path = Path(model_dir) / "config.json"\n'
        "    model_config = json.loads(config_path.read_text())\n"
        '    head_width = model_config["hidden_size"] // model_config["num_attention_heads"]\n'
        '    print("R166-LOADED-HEAD-WIDTH " + json.dumps({\n'
        '        "head_width": head_width, "hidden_size": model_config["hidden_size"],\n'
        '        "num_attention_heads": model_config["num_attention_heads"],\n'
        '        "model_dir": str(model_dir),\n'
        '        "repo_head": subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip(),\n'
        '        "wheel_so_md5": wheel_md5,\n'
        "    }, sort_keys=True), flush=True)\n"
    )
    if not (os.environ.get("R166_REUSE_BUILD") == "1" and PROBE.exists()):
        PROBE.write_text(text.replace(needle, instrument))
    global EXPECTED
    EXPECTED = json.loads(EXPECTED_FILE.read_text())[FACE]


def build_candidate():
    global CANDIDATE_HEAD, CANDIDATE_MD5
    CANDIDATE_HEAD = git_head(RESTORED_REPO)
    if git_head(PR_REPO) != PR_HEAD:
        raise RuntimeError("PR source head mismatch")
    names = subprocess.check_output(
        [
            "git",
            "-C",
            str(RESTORED_REPO),
            "diff",
            "--name-only",
            f"{BASE_HEAD}..{CANDIDATE_HEAD}",
        ],
        text=True,
    ).splitlines()
    numstat = subprocess.check_output(
        [
            "git",
            "-C",
            str(RESTORED_REPO),
            "diff",
            "--numstat",
            f"{BASE_HEAD}..{CANDIDATE_HEAD}",
        ],
        text=True,
    ).splitlines()
    if (
        names != ["mlx/backend/rocm/flash_attention_wmma.hip"]
        or len(numstat) != 1
        or not numstat[0].startswith("1\t1\t")
    ):
        raise RuntimeError(f"R166 diff is not one line: {names} {numstat}")
    if os.environ.get("R166_REUSE_BUILD") == "1":
        if not BUILD_VENV.exists() or not CANDIDATE_TARGET.exists():
            raise RuntimeError("R166 reuse requested but build output missing")
        package = CANDIDATE_TARGET / "mlx"
        if not (package / "lib/libmlx.so").is_file():
            raise RuntimeError("reused libmlx.so missing")
        CANDIDATE_MD5 = md5(package / "lib/libmlx.so")
        original_build_log = HOME / "r166-host-session-20261222/logs/build.log"
        if original_build_log.is_file() and not BUILD_LOG.exists():
            shutil.copy2(original_build_log, BUILD_LOG)
        (OUT / "results/build.env").write_text(
            f"start_iso={START_ISO}\ncandidate_source_head={CANDIDATE_HEAD}\n"
            f"candidate_library_md5={CANDIDATE_MD5}\npr_source_head={PR_HEAD}\npr_library_md5={PR_MD5}\n"
            f"build_rc=0\nbuild_reused=true\noriginal_build_log={original_build_log}\ncap_s={CAP_S}\n"
        )
        log(
            f"R166-BUILD-REUSE candidate_head={CANDIDATE_HEAD} candidate_md5={CANDIDATE_MD5} original_build_log={original_build_log}"
        )
        return
    if BUILD_VENV.exists() or CANDIDATE_TARGET.exists():
        raise RuntimeError("prior R166 build output present")
    BUILD_ROOT.mkdir(parents=True, exist_ok=True)
    venv_cmd = [str(UV), "venv", "--python", "/usr/bin/python3.14", str(BUILD_VENV)]
    rc = run_logged(
        venv_cmd,
        BUILD_LOG,
        BASE_ENV,
        HOME,
        remaining(),
        "R166-BUILD-START iso=" + START_ISO + " phase=venv",
        "R166-BUILD-DONE phase=venv rc={rc}",
    )
    if rc != 0:
        raise RuntimeError(f"venv creation rc={rc}")
    env = BASE_ENV.copy()
    env["CMAKE_ARGS"] = (
        "-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm"
    )
    command = [
        "timeout",
        str(max(1, remaining())),
        str(UV),
        "pip",
        "install",
        "--python",
        str(BUILD_VENV / "bin/python"),
        "--no-deps",
        "--reinstall",
        str(RESTORED_REPO),
    ]
    rc = run_logged(
        command,
        BUILD_LOG,
        env,
        RESTORED_REPO,
        remaining(),
        "R166-BUILD-START iso=" + START_ISO + " phase=wheel head=" + CANDIDATE_HEAD,
        "R166-BUILD-DONE phase=wheel rc={rc}",
    )
    if rc != 0:
        raise RuntimeError(f"wheel build rc={rc}")
    package = BUILD_VENV / "lib/python3.14/site-packages/mlx"
    if not (package / "lib/libmlx.so").is_file():
        raise RuntimeError("built libmlx.so missing")
    CANDIDATE_TARGET.mkdir(parents=True)
    shutil.copytree(package, CANDIDATE_TARGET / "mlx", symlinks=True)
    CANDIDATE_MD5 = md5(CANDIDATE_TARGET / "mlx/lib/libmlx.so")
    (OUT / "results/build.env").write_text(
        f"start_iso={START_ISO}\ncandidate_source_head={CANDIDATE_HEAD}\n"
        f"candidate_library_md5={CANDIDATE_MD5}\npr_source_head={PR_HEAD}\npr_library_md5={PR_MD5}\n"
        f"build_rc={rc}\ncap_s={CAP_S}\n"
    )
    log(
        f"R166-BUILD-PROVENANCE candidate_head={CANDIDATE_HEAD} candidate_md5={CANDIDATE_MD5} pr_head={PR_HEAD} pr_md5={PR_MD5}"
    )


def resolved_commands():
    commands = []
    for spec in ARMS:
        config = WHEELS[spec["wheel"]]
        raw_out = OUT / "raw" / spec["label"] / f"{FACE}-raw"
        commands.append(
            {
                "label": spec["label"],
                "wheel": spec["wheel"],
                "round": spec["round"],
                "command": [
                    str(PY),
                    str(WRAPPER),
                    FACE,
                    str(MODEL),
                    str(raw_out),
                    "unprofiled",
                ],
                "cwd": str(config["repo"]),
                "repo_head": config["head"],
                "library": str(config["target"] / "mlx/lib/libmlx.so"),
                "library_md5": config["md5"],
                "probe": str(PROBE),
                "probe_md5": md5(PROBE),
                "wrapper": str(WRAPPER),
                "wrapper_md5": md5(WRAPPER),
                "prompt": str(PROMPT),
                "reps_total": 21,
                "steady_reps": 20,
                "cold_excluded": 1,
                "route": (
                    "MLX_ROCM_R159=1" if spec["wheel"] == "candidate" else "PR_DEFAULT"
                ),
            }
        )
    (OUT / "results/resolved-commands.json").write_text(
        json.dumps(commands, indent=2, sort_keys=True) + "\n"
    )


def run_arm(spec):
    global FAILED, CAP_STOPPED
    left = remaining()
    if left <= 0:
        CAP_STOPPED = 1
        log(f"R166-CAP-STOP label={spec['label']}")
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
            "PYTHONPATH": f"{config['target']}:{P13_PYROOT}",
            "R89_PYROOT": str(P13_PYROOT),
            "R70_REPO": str(config["repo"]),
            "R70_EXPECTED_SO_MD5": config["md5"],
            "R70_BINARY_SOURCE": f"R166_{label}",
            "R70_REQUIRE_RESIDENCY": "1",
            "R70_REPS": "21",
            "R70_OUTPUT_GATE": "1",
            "R115_TIMER_ARM": "1",
            "R40R_PROBE_PATH": str(PROBE),
            "R140_PROMPT_JSON": str(PROMPT),
            "R141_PROMPT_JSON": str(PROMPT),
            "MLX_ROCM_RETILE_ATTENTION": "0",
            "R166_LABEL": label,
        }
    )
    if spec["wheel"] == "candidate":
        env["MLX_ROCM_R159"] = "1"
    command = [str(PY), str(WRAPPER), FACE, str(MODEL), str(raw_out), "unprofiled"]
    header = (
        f"R166-ARM-START label={label} wheel={spec['wheel']} round={spec['round']} remaining_s={left}\n"
        f"R166-PROVENANCE candidate_head={CANDIDATE_HEAD} candidate_md5={CANDIDATE_MD5} "
        f"pr_head={PR_HEAD} pr_md5={PR_MD5} current_head={config['head']} current_md5={config['md5']}\n"
        f"R166-RESOLVED-COMMAND={json.dumps(command, sort_keys=True)}\n"
    )
    rc = 1
    try:
        with logfile.open("a") as handle:
            handle.write(header)
            handle.flush()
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
        rc = 124
        CAP_STOPPED = 1
        with logfile.open("a") as handle:
            handle.write("R166-PROCESS-TIMEOUT\n")
    except Exception as exc:
        with logfile.open("a") as handle:
            handle.write(f"R166-ARM-EXCEPTION {type(exc).__name__}: {exc}\n")
    with logfile.open("a") as handle:
        handle.write(f"R166-ARM-DONE label={label} rc={rc}\n")
    (results / f"{FACE}.rc").write_text(f"{rc}\n")
    produced = raw_out / f"{FACE}-unprofiled.json"
    payload = None
    if produced.exists():
        (results / f"{FACE}.json").write_bytes(produced.read_bytes())
        try:
            payload = json.loads(produced.read_text())
        except Exception as exc:
            log(f"R166-METRICS-ERROR label={label} {type(exc).__name__}: {exc}")
    accepted = False
    steady_n = 0
    median_ms = None
    all_evictions_zero = False
    phase_fields = False
    if payload is not None:
        gate = payload.get("output_gate") or {}
        identity = gate.get("identity_8token") or {}
        ids = gate.get("generated_token_ids") or identity.get("generated_token_ids")
        stream = gate.get("stream_sha") or identity.get("stream_sha")
        logits = gate.get("logits_sha256")
        accepted_ids = EXPECTED["pr"]["tokens_8"]
        accepted = bool(
            ids == accepted_ids
            and len(set(ids or [])) == 8
            and stream == EXPECTED["pr"]["stream_8"]
            and logits == EXPECTED["pr"]["logits_sha256"]
        )
        reps = payload.get("reps") or []
        steady = [rep for rep in reps if not rep.get("cold") and "error" not in rep]
        steady_n = len(steady)
        median_ms = (payload.get("steady") or {}).get("median_ms")
        all_evictions_zero = bool(reps) and all(
            rep.get("evictions") == 0 for rep in reps
        )
        phase_fields = bool(reps) and all(
            all(
                name in (rep.get("phase_ms") or {})
                for name in (
                    "prompt_build_ms",
                    "first_decode_enqueue_ms",
                    "first_token_sync_ms",
                )
            )
            for rep in reps
        )
        assessment = dict(payload)
        assessment["r166_assessment"] = {
            "ACCEPTED_CLASS_MATCH": "yes" if accepted else "no",
            "accepted_stream_sha": EXPECTED["pr"]["stream_8"],
            "accepted_logits_sha256": EXPECTED["pr"]["logits_sha256"],
            "eight_distinct_tokens": len(set(ids or [])) == 8,
            "evictions_zero_every_rep": all_evictions_zero,
            "steady_n": steady_n,
            "phase_fields_present": phase_fields,
        }
        (results / f"{FACE}.json").write_text(
            json.dumps(assessment, indent=2, sort_keys=True) + "\n"
        )
        log(
            f"R166-OUTPUT-GATE label={label} first8={ids} stream_sha={stream} logits_sha256={logits} ACCEPTED_CLASS_MATCH={'yes' if accepted else 'no'}"
        )
    instrument_death = payload is None or rc not in (0, 2)
    checks = {
        "rc_zero": rc == 0,
        "result_present": payload is not None,
        "ACCEPTED_CLASS_MATCH": accepted,
        "evictions_zero_every_rep": all_evictions_zero,
        "twenty_one_reps": bool(payload and len(payload.get("reps") or []) == 21),
        "twenty_steady_reps": steady_n == 20,
        "phase_fields_present": phase_fields,
    }
    gates = {
        "checks": checks,
        "rc": rc,
        "instrument_death": instrument_death,
        "ACCEPTED_CLASS_MATCH": "yes" if accepted else "no",
        "accepted_stream_sha": EXPECTED["pr"]["stream_8"],
    }
    (results / "gates.json").write_text(
        json.dumps(gates, indent=2, sort_keys=True) + "\n"
    )
    RAN.append(label)
    if instrument_death:
        FAILED += 1
        FAILED_CELLS.append(label)
    log(
        f"R166-ARM-RESULT label={label} rc={rc} ACCEPTED_CLASS_MATCH={'yes' if accepted else 'no'} "
        f"evictions_zero_every_rep={'yes' if all_evictions_zero else 'no'} steady_n={steady_n} median_ms={median_ms}"
    )
    return not (rc == 124 and CAP_STOPPED) and not instrument_death


def main():
    global LOCK_HANDLE
    if (OUT / "results/session.env").exists():
        raise RuntimeError("prior R166 session output present")
    for directory in (OUT, OUT / "logs", OUT / "results", OUT / "raw", OUT / "scripts"):
        directory.mkdir(parents=True, exist_ok=True)
    LOCK_HANDLE = (HOME / "gpu.lock.1").open("a")
    try:
        fcntl.flock(LOCK_HANDLE, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("GPU lock held") from exc
    LOCK_HANDLE.write("r166-host-allocation\n")
    LOCK_HANDLE.flush()
    log(
        f"R166-START iso={START_ISO} cap_s={CAP_S} arms=6 steady_reps=20 cold_excluded=1"
    )
    prepare_scripts()
    build_candidate()
    if subprocess.check_output(
        ["git", "-C", str(RESTORED_REPO), "status", "--porcelain"], text=True
    ).strip():
        raise RuntimeError("restored repo not clean after build")
    global WHEELS
    WHEELS = {
        "candidate": {
            "repo": RESTORED_REPO,
            "target": CANDIDATE_TARGET,
            "head": CANDIDATE_HEAD,
            "md5": CANDIDATE_MD5,
        },
        "pr": {"repo": PR_REPO, "target": PR_TARGET, "head": PR_HEAD, "md5": PR_MD5},
    }
    resolved_commands()
    for spec in ARMS:
        if not run_arm(spec):
            break
    return 1 if FAILED or CAP_STOPPED or len(RAN) != 6 else 0


ARMS = []
for round_number in (1, 2, 3):
    order = ("candidate", "pr") if round_number % 2 else ("pr", "candidate")
    for wheel in order:
        ARMS.append(
            {
                "wheel": wheel,
                "round": round_number,
                "label": f"{wheel}-A-phi4-mini-r{round_number}",
            }
        )
WHEELS = {}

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
        (OUT / "traceback.log").write_text(tb)
        try:
            log(f"R166-EXCEPTION {type(exc).__name__}: {exc}")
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
