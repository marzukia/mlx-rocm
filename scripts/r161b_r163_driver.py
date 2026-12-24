#!/usr/bin/env python3
"""R161b reference and R163 PR re-tile-off checks in one capped session."""

import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import time
import traceback
import urllib.request
from pathlib import Path

HOME = Path.home()
OUT = HOME / "r161b-r163-session-20261222"
GGUF = (
    HOME
    / ".cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf"
)
CLI = HOME / "llama.cpp/build-rocm/bin/llama-cli"
SERVER = HOME / "llama.cpp/build-rocm/bin/llama-server"
LLAMA_REPO = HOME / "llama.cpp"
PROMPT_TEXT = HOME / "r47-onewheel-worktree/harness/battery/identity_prompt.txt"
PROMPT_JSON = HOME / "r141-phi4-attempt3/phi4-prompt.json"
PR_REPO = HOME / "r72-pr-control-20261222"
PR_TARGET = HOME / "r72-pr-target-20261221"
PR_HEAD = "ff7bb2589018cc079e375d65d5d44e89dc19fffc"
PR_MD5 = "637ff91e27b1ed966bec41335bd6e674"
FIXED_HEAD = "61b9b3f1d62fa8ec3e213259f033ae1e0ae1f4db"
FIXED_MD5 = "55bcfe4403f4ec78ae1006ea76d79508"
FIXED_IDS = [58, 5632, 382, 860, 2823, 3422, 5181, 395]
FIXED_STREAM = "598bd8ec5ebcbb73"
ACCEPTED_STREAM = "adc48af7fc0a03dc"
ACCEPTED_LOGITS = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
SOURCE_SCRIPTS = HOME / "r40r-denominator-board-20261222-attempt3/scripts"
P13 = HOME / ".venvs/mlx-rocm-p13"
P13_PYROOT = P13 / "lib/python3.14/site-packages"
PY = P13 / "bin/python"
MODEL = HOME / "models/Phi-4-mini-instruct-q8full"
PROBE = OUT / "scripts/r162_probe.py"
WRAPPER = OUT / "scripts/prompt_override_runner.py"
EXPECTED_FILE = OUT / "scripts/expected_pins.json"
CAP_S = 420
START_EPOCH = int(time.time())
START_ISO = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(START_EPOCH))
DRIVER_LOG = OUT / "logs/driver.log"
LOCK_HANDLE = None
SERVER_HANDLE = None
SERVER_PROCESS = None
SERVER_PORT = None
SERVER_DONE = False
FAILED = 0
CAP_STOPPED = 0
COMPLETED = []
RC161B = 1
RC163 = 1
DONE_LOGS = set()
for directory in (OUT, OUT / "logs", OUT / "results", OUT / "raw", OUT / "scripts"):
    directory.mkdir(parents=True, exist_ok=True)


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
    print(message, flush=True)


def run_log(name, message):
    path = OUT / "logs" / f"{name}.log"
    with path.open("a") as handle:
        handle.write(message + "\n")
        handle.flush()


def mark_done(name, message):
    if name not in DONE_LOGS:
        run_log(name, message)
        DONE_LOGS.add(name)


def base_env():
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("MLX_ROCM_", "R40R_", "R70_", "R162_")):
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
        "# R161b/R163 machine terminal\n\n"
        f"R161B-R163-START iso={START_ISO} CAP_S={CAP_S}\n"
        f"R161B-R163-DONE iso={done_iso} ELAPSED_S={elapsed} RC={rc} EXCEPTION_COUNT={FAILED} CAP_STOPPED={CAP_STOPPED}\n"
        f"RAN_COUNT={len(COMPLETED)} NOT_RUN_COUNT={2-len(COMPLETED)} R161B_RC={RC161B} R163_RC={RC163}\n"
        "DECODE=FROZEN NO_PERCENTAGE_IN_TERMINAL=TRUE NO_VERDICT_WORD_IN_TERMINAL=TRUE PULL_REQUEST=NONE MERGE=NONE VLLM=UNTOUCHED\n"
    )


def finish(rc):
    done_epoch = int(time.time())
    done_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(done_epoch))
    elapsed = max(0, done_epoch - START_EPOCH)
    mark_done("r161b", f"R161B-DONE iso={done_iso} rc={RC161B}")
    mark_done("r163", f"R163-DONE iso={done_iso} rc={RC163}")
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
        "ran_count": str(len(COMPLETED)),
        "not_run_count": str(2 - len(COMPLETED)),
        "r161b_rc": str(RC161B),
        "r163_rc": str(RC163),
        "reference_cli_md5": md5(CLI),
        "reference_gguf_md5": md5(GGUF),
        "llama_repo_head": git_head(LLAMA_REPO),
        "pr_source_head": PR_HEAD,
        "pr_library_md5": PR_MD5,
        "fixed_candidate_source_head": FIXED_HEAD,
        "fixed_candidate_library_md5": FIXED_MD5,
        "no_percentage_in_terminal": "true",
        "no_verdict_word_in_terminal": "true",
    }
    (OUT / "results/session.env").write_text(
        "".join(f"{k}={v}\n" for k, v in values.items())
    )
    write_terminal(rc, done_iso, elapsed)
    log(
        f"R161B-R163-SESSION-DONE iso={done_iso} elapsed_s={elapsed} rc={rc} failed={FAILED} cap_stopped={CAP_STOPPED}"
    )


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
        '    print("R162-LOADED-HEAD-WIDTH " + json.dumps({\n'
        '        "head_width": head_width, "hidden_size": model_config["hidden_size"],\n'
        '        "num_attention_heads": model_config["num_attention_heads"],\n'
        '        "model_dir": str(model_dir),\n'
        '        "repo_head": subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip(),\n'
        '        "wheel_so_md5": wheel_md5,\n'
        "    }, sort_keys=True), flush=True)\n"
    )
    PROBE.write_text(text.replace(needle, instrument))
    prompt = json.loads(PROMPT_JSON.read_text())
    if len(prompt["ids"]) != 978:
        raise RuntimeError("frozen prompt length mismatch")
    if (
        hashlib.sha256(" ".join(map(str, prompt["ids"])).encode()).hexdigest()
        != "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
    ):
        raise RuntimeError("frozen prompt hash mismatch")


def write_plan():
    global SERVER_PORT
    SERVER_PORT = free_port()
    port = SERVER_PORT
    server_command = [
        str(SERVER),
        "-m",
        str(GGUF),
        "-ngl",
        "99",
        "-t",
        "8",
        "--port",
        str(port),
        "-v",
    ]
    client_command = [
        str(PY),
        str(OUT / "scripts/r161b_client.py"),
        str(port),
        str(PROMPT_JSON),
        str(OUT / "results/r161b.json"),
    ]
    pr_command = [
        str(PY),
        str(WRAPPER),
        "phi4-mini",
        str(MODEL),
        str(OUT / "raw/r163/phi4-mini-raw"),
        "unprofiled",
    ]
    payload = {
        "status": "STARTED",
        "cap_s": CAP_S,
        "decode": "FROZEN",
        "reference": {
            "server_command": server_command,
            "client_command": client_command,
            "cli_md5": md5(CLI),
            "gguf_md5": md5(GGUF),
            "llama_repo_head": git_head(LLAMA_REPO),
        },
        "pr": {
            "command": pr_command,
            "repo": str(PR_REPO),
            "target": str(PR_TARGET),
            "source_head": PR_HEAD,
            "library_md5": PR_MD5,
            "retile_env": "0",
            "r159_env": "unset",
        },
        "fixed_candidate_for_comparison": {
            "source_head": FIXED_HEAD,
            "library_md5": FIXED_MD5,
            "first8": FIXED_IDS,
            "stream_sha": FIXED_STREAM,
        },
    }
    (OUT / "results/run-plan.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    (OUT / "results/resolved-commands.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def write_client():
    (OUT / "scripts/r161b_client.py").write_text("""#!/usr/bin/env python3
import hashlib, json, sys, urllib.request
from pathlib import Path
port = int(sys.argv[1])
prompt = json.loads(Path(sys.argv[2]).read_text())
out = Path(sys.argv[3])
body = json.dumps({"prompt": prompt["ids"], "max_tokens": 8, "stream": False,
                   "ignore_eos": True, "temperature": 0, "cache_prompt": False,
                   "return_tokens": True}).encode()
with urllib.request.urlopen(f"http://127.0.0.1:{port}/completions", data=body, timeout=120) as response:
    payload = json.loads(response.read())
tokens = payload.get("tokens") or []
if len(tokens) != 8:
    raise RuntimeError(f"expected eight tokens, got {len(tokens)}")
if int(payload.get("timings", {}).get("prompt_n", -1)) != 978:
    raise RuntimeError("reference prompt_n mismatch")
stream = hashlib.sha256(" ".join(map(str, tokens)).encode()).hexdigest()[:16]
repeats = "yes" if len(set(tokens)) < len(tokens) else "no"
result = {"run": "R161b", "first8": tokens, "stream_sha": stream, "repeats": repeats,
          "distinct_count": len(set(tokens)), "prediction_honored": repeats == "no",
          "evictions_per_rep": "NA_REFERENCE_ENGINE", "http_payload": payload}
out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\\n")
print(json.dumps({"first8": tokens, "stream_sha": stream, "repeats": repeats,
                  "prediction_honored": repeats == "no", "prompt_n": 978}, sort_keys=True))
""")


def stop_server():
    global SERVER_HANDLE, SERVER_PROCESS, SERVER_DONE
    if SERVER_PROCESS is not None:
        try:
            SERVER_PROCESS.terminate()
            rc = SERVER_PROCESS.wait(timeout=10)
        except Exception:
            try:
                SERVER_PROCESS.kill()
                rc = SERVER_PROCESS.wait(timeout=10)
            except Exception:
                rc = 1
        run_log("r161b-server", f"R161B-SERVER-DONE rc={rc}")
        SERVER_DONE = True
        SERVER_PROCESS = None
    if SERVER_HANDLE is not None:
        if not SERVER_DONE:
            run_log("r161b-server", "R161B-SERVER-DONE rc=1")
            SERVER_DONE = True
        SERVER_HANDLE.close()
        SERVER_HANDLE = None


def start_server():
    global SERVER_HANDLE, SERVER_PROCESS, SERVER_PORT, CAP_STOPPED, SERVER_DONE
    SERVER_DONE = False
    port = SERVER_PORT or free_port()
    SERVER_PORT = port
    command = [
        str(SERVER),
        "-m",
        str(GGUF),
        "-ngl",
        "99",
        "-t",
        "8",
        "--port",
        str(port),
        "-v",
    ]
    path = OUT / "logs/r161b-server.log"
    with path.open("a") as handle:
        handle.write(
            f"R161B-SERVER-START iso={START_ISO} port={port} command={json.dumps(command)}\n"
        )
        handle.flush()
    SERVER_HANDLE = path.open("a")
    SERVER_PROCESS = subprocess.Popen(
        command, cwd=HOME, env=BASE_ENV, stdout=SERVER_HANDLE, stderr=subprocess.STDOUT
    )
    for _ in range(300):
        if "listening on" in path.read_text(errors="replace"):
            return port
        if SERVER_PROCESS.poll() is not None:
            raise RuntimeError(
                f"reference server exited rc={SERVER_PROCESS.returncode}"
            )
        if remaining() <= 0:
            CAP_STOPPED = 1
            raise TimeoutError("reference server startup cap")
        time.sleep(0.2)
    raise TimeoutError("reference server not ready")


def run_reference():
    global RC161B, CAP_STOPPED
    run_log("r161b", f"R161B-START iso={START_ISO}")
    port = start_server()
    try:
        command = [
            str(PY),
            str(OUT / "scripts/r161b_client.py"),
            str(port),
            str(PROMPT_JSON),
            str(OUT / "results/r161b.json"),
        ]
        run_log("r161b", "R161B-COMMAND=" + json.dumps(command))
        try:
            proc = subprocess.run(
                command,
                cwd=HOME,
                env=BASE_ENV,
                timeout=max(1, remaining()),
                check=False,
            )
            RC161B = proc.returncode
        except subprocess.TimeoutExpired:
            RC161B = 124
            CAP_STOPPED = 1
            raise
        if RC161B != 0:
            raise RuntimeError(f"reference client rc={RC161B}")
        result = json.loads((OUT / "results/r161b.json").read_text())
        version = subprocess.check_output([str(CLI), "--version"], text=True)
        commit = re.search(r"commit ([0-9a-f]+)", version)
        result.update(
            {
                "cli_md5": md5(CLI),
                "gguf_md5": md5(GGUF),
                "llama_repo_head": git_head(LLAMA_REPO),
                "cli_build": version.strip(),
                "cli_commit": commit.group(1) if commit else "UNKNOWN",
            }
        )
        (OUT / "results/r161b.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n"
        )
        COMPLETED.append("r161b")
        run_log(
            "r161b",
            f"R161B-OUTPUT first8={result['first8']} stream_sha={result['stream_sha']} repeats={result['repeats']} prediction_honored={str(result['prediction_honored']).lower()} evictions=NA_REFERENCE_ENGINE",
        )
        log(
            f"R161B-OUTPUT first8={result['first8']} stream_sha={result['stream_sha']} repeats={result['repeats']} prediction_honored={str(result['prediction_honored']).lower()}"
        )
    finally:
        stop_server()
        mark_done("r161b", f"R161B-DONE rc={RC161B}")


def run_pr():
    global RC163, FAILED, CAP_STOPPED
    run_log("r163", f"R163-START iso={START_ISO}")
    raw_out = OUT / "raw/r163/phi4-mini-raw"
    results = OUT / "raw/r163/results"
    raw_out.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    env = BASE_ENV.copy()
    env.update(
        {
            "PYTHONPATH": f"{PR_TARGET}:{P13_PYROOT}",
            "R89_PYROOT": str(P13_PYROOT),
            "R70_REPO": str(PR_REPO),
            "R70_EXPECTED_SO_MD5": PR_MD5,
            "R70_BINARY_SOURCE": "R163_pr_retile_off",
            "R70_REQUIRE_RESIDENCY": "1",
            "R70_REPS": "1",
            "R70_OUTPUT_GATE": "1",
            "R115_TIMER_ARM": "1",
            "R40R_PROBE_PATH": str(PROBE),
            "R140_PROMPT_JSON": str(PROMPT_JSON),
            "R141_PROMPT_JSON": str(PROMPT_JSON),
            "MLX_ROCM_RETILE_ATTENTION": "0",
        }
    )
    env.pop("MLX_ROCM_R159", None)
    command = [
        str(PY),
        str(WRAPPER),
        "phi4-mini",
        str(MODEL),
        str(raw_out),
        "unprofiled",
    ]
    logfile = OUT / "logs/r163.log"
    with logfile.open("a") as handle:
        handle.write(
            f"R163-PROVENANCE pr_head={PR_HEAD} pr_md5={PR_MD5} fixed_head={FIXED_HEAD} fixed_md5={FIXED_MD5} retile=0 r159=unset\n"
        )
        handle.write("R163-COMMAND=" + json.dumps(command) + "\n")
        handle.flush()
        try:
            proc = subprocess.run(
                command,
                cwd=PR_REPO,
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=max(1, remaining()),
                check=False,
            )
            RC163 = proc.returncode
        except subprocess.TimeoutExpired:
            RC163 = 124
            CAP_STOPPED = 1
            handle.write("R163-PROCESS-TIMEOUT\n")
    (results / "phi4-mini.rc").write_text(f"{RC163}\n")
    produced = raw_out / "phi4-mini-unprofiled.json"
    if produced.exists():
        payload = json.loads(produced.read_text())
        gate = payload.get("output_gate") or {}
        identity = gate.get("identity_8token") or {}
        ids = gate.get("generated_token_ids") or identity.get("generated_token_ids")
        stream = gate.get("stream_sha") or identity.get("stream_sha")
        logits = gate.get("logits_sha256")
        expected = json.loads(EXPECTED_FILE.read_text())["phi4-mini"]["pr"]
        matches_fixed = ids == FIXED_IDS and stream == FIXED_STREAM
        matches_accepted = (
            ids == expected["tokens_8"]
            and stream == ACCEPTED_STREAM
            and logits == ACCEPTED_LOGITS
        )
        output_class = (
            "FIXED_CANDIDATE_598BD8EC"
            if matches_fixed
            else ("ACCEPTED_PR_ADC48AF7" if matches_accepted else "THIRD_OUTPUT_CLASS")
        )
        assessment = dict(payload)
        assessment["r163_assessment"] = {
            "retile_off": True,
            "r159_unset": True,
            "first8": ids,
            "stream_sha": stream,
            "logits_sha256": logits,
            "evictions_per_rep": [
                rep.get("evictions") for rep in payload.get("reps") or []
            ],
            "matches_fixed_candidate_598bd8ec": matches_fixed,
            "matches_accepted_pr_adc48af7": matches_accepted,
            "output_class": output_class,
        }
        (results / "phi4-mini.json").write_text(
            json.dumps(assessment, indent=2, sort_keys=True) + "\n"
        )
        (OUT / "results/r163.json").write_text(
            json.dumps(assessment["r163_assessment"], indent=2, sort_keys=True) + "\n"
        )
        run_log(
            "r163",
            f"R163-OUTPUT first8={ids} stream_sha={stream} logits_sha256={logits} evictions_per_rep={assessment['r163_assessment']['evictions_per_rep']} matches_fixed_candidate={str(matches_fixed).lower()} matches_accepted_pr={str(matches_accepted).lower()} output_class={output_class}",
        )
        log(f"R163-OUTPUT first8={ids} stream_sha={stream} output_class={output_class}")
        if RC163 == 0:
            COMPLETED.append("r163")
    else:
        FAILED += 1
    mark_done("r163", f"R163-DONE rc={RC163}")


def main():
    global LOCK_HANDLE, FAILED
    if (OUT / "results/session.env").exists():
        raise RuntimeError("prior R161b/R163 session output present")
    for path in (
        GGUF,
        CLI,
        SERVER,
        PROMPT_TEXT,
        PROMPT_JSON,
        PR_TARGET / "mlx/lib/libmlx.so",
    ):
        if not Path(path).exists():
            raise RuntimeError(f"required input missing: {path}")
    LOCK_HANDLE = (HOME / "gpu.lock.1").open("a")
    try:
        fcntl.flock(LOCK_HANDLE, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("GPU lock held") from exc
    LOCK_HANDLE.write("r161b-r163-reference-session\n")
    LOCK_HANDLE.flush()
    run_log("r161b", f"R161B-START iso={START_ISO} status=QUEUED")
    run_log("r163", f"R163-START iso={START_ISO} status=QUEUED")
    log(f"R161B-R163-START iso={START_ISO} cap_s={CAP_S} runs=2")
    prepare_scripts()
    write_client()
    write_plan()
    try:
        run_reference()
    except Exception as exc:
        FAILED += 1
        log(f"R161B-EXCEPTION {type(exc).__name__}: {exc}")
        stop_server()
        mark_done("r161b", f"R161B-DONE rc={RC161B}")
    try:
        run_pr()
    except Exception as exc:
        FAILED += 1
        log(f"R163-EXCEPTION {type(exc).__name__}: {exc}")
        mark_done("r163", f"R163-DONE rc={RC163}")
    return 1 if FAILED or CAP_STOPPED or len(COMPLETED) != 2 else 0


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
        (OUT / "traceback.log").write_text(traceback.format_exc())
        try:
            log(f"R161B-R163-EXCEPTION {type(exc).__name__}: {exc}")
        except Exception:
            pass
        rc = 1
    finally:
        try:
            stop_server()
            if LOCK_HANDLE is not None:
                fcntl.flock(LOCK_HANDLE, fcntl.LOCK_UN)
            finish(rc)
        finally:
            if LOCK_HANDLE is not None:
                LOCK_HANDLE.close()
    raise SystemExit(rc)
