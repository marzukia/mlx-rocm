#!/usr/bin/env python3
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

AHOME = Path("<HOME>")
TMP = Path("/var/tmp")
ROOT = TMP / "r184a-run"
LANE = TMP / "r184a-lane"
SCRIPTS = TMP / "r184a-scripts"
PROFILER = Path("<MODELS>/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3")
SERVER = AHOME / "llama.cpp/build-rocm/bin/llama-server"
CLI = AHOME / "llama.cpp/build-rocm/bin/llama-cli"
GGUF = (
    AHOME
    / ".cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf"
)
MODEL = AHOME / "models/Phi-4-mini-instruct-q8full"
PY = AHOME / ".venvs/mlx-rocm-p13/bin/python"
PROBE = SCRIPTS / "r184a_probe.py"
PROMPT_JSON = SCRIPTS / "phi4-prompt.json"
PROMPT_TEXT = SCRIPTS / "identity_prompt.txt"
WHEEL = "a88cdbbfe172c16a45470531e94c22ef"
PROFILER_MD5_EXPECTED = "132cb6a860aa84f0457251da97f6aa73"
PROMPT_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
CAP_S = int(os.environ.get("R184A_CAP_S", "330"))
START = time.time()
START_ISO = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(START))
(ROOT / "results").mkdir(parents=True, exist_ok=True)
(ROOT / "logs").mkdir(parents=True, exist_ok=True)
(ROOT / "traces").mkdir(parents=True, exist_ok=True)
os.environ.update(
    HOME=str(TMP),
    TMPDIR=str(TMP),
    XDG_CACHE_HOME=str(TMP),
    PYTHONDONTWRITEBYTECODE="1",
    PYTHONUNBUFFERED="1",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    ROCR_VISIBLE_DEVICES="0",
)
lock = open(AHOME / "gpu.lock.1", "a")  # noqa: SIM115
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    print("R184A-ABORT gpu_lock_held", flush=True)
    sys.exit(4)
lock.write("r184a-20261222\n")
lock.flush()


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def remaining():
    return max(1, int(CAP_S - (time.time() - START)))


def stamps():
    prompt = json.loads(PROMPT_JSON.read_text())["ids"]
    prompt_sha = hashlib.sha256(" ".join(map(str, prompt)).encode()).hexdigest()
    assert len(prompt) == 978 and prompt_sha == PROMPT_SHA
    provenance = {}
    for line in (
        (LANE / "evidence/p13-1218/r146-reference/attempt2/provenance.env")
        .read_text()
        .splitlines()
    ):
        if "=" in line:
            key, value = line.split("=", 1)
            provenance[key] = value
    return {
        "wheel_md5": WHEEL,
        "gguf_sha256": sha256(GGUF),
        "gguf_md5": provenance["gguf_md5"],
        "gguf_md5_source": "evidence/p13-1218/r146-reference/attempt2/provenance.env",
        "gguf_sha256_source": "banked HF blob stamp 26188c6050d525376a88b04514c236c5e28a36730f1e936f2a00314212b7ba42",
        "prompt_sha256": prompt_sha,
        "prompt_tokens": len(prompt),
        "profiler_path": str(PROFILER),
        "profiler_md5": md5(PROFILER),
    }


STAMPS = stamps()
assert STAMPS["profiler_md5"] == PROFILER_MD5_EXPECTED
assert md5(TMP / "r181-target/mlx/lib/libmlx.so") == WHEEL
for path in (PROFILER, SERVER, CLI, GGUF, MODEL, PY, PROBE, PROMPT_JSON, PROMPT_TEXT):
    if not path.exists():
        raise SystemExit(f"R184A-ABORT missing={path}")


def augment(path, form, vehicle, wheel_md5, wheel_so_md5, extra=None):
    p = Path(path)
    data = json.loads(p.read_text()) if p.exists() else {"status": "ERROR"}
    data.update(STAMPS)
    data.update(
        {
            "run_form": form,
            "vehicle": vehicle,
            "wheel_md5": wheel_md5,
            "wheel_so_md5": wheel_so_md5,
            "source_head": subprocess.check_output(
                ["git", "-C", str(LANE), "rev-parse", "HEAD"], text=True
            ).strip(),
            "card_start_iso": START_ISO,
            "cap_s": CAP_S,
        }
    )
    if extra:
        data.update(extra)
    p.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    return data


def run_logged(label, cmd, form, vehicle, wheel_md5, wheel_so_md5, out, extra=None):
    log = ROOT / "logs" / f"{label}.log"
    env = os.environ.copy()
    start = time.time()
    with log.open("w") as f:
        try:
            rc = subprocess.run(
                cmd,
                stdout=f,
                stderr=subprocess.STDOUT,
                timeout=remaining(),
                env=env,
                check=False,
            ).returncode
        except subprocess.TimeoutExpired:
            rc = 124
    done = time.time()
    (ROOT / "results" / f"{label}.env").write_text(
        f"start_iso={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(start))}\n"
        f"done_iso={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(done))}\n"
        f"elapsed_s={done - start:.3f}\nrc={rc}\nrun_form={form}\n"
    )
    if out.exists():
        return augment(out, form, vehicle, wheel_md5, wheel_so_md5, extra), rc
    payload = {"status": "ERROR", "driver_rc": rc, "error": "missing result file"}
    payload.update(STAMPS)
    payload.update(
        run_form=form, vehicle=vehicle, wheel_md5=wheel_md5, wheel_so_md5=wheel_so_md5
    )
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload, rc


def stop_group(proc):
    if proc is not None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
    subprocess.run(
        ["pkill", "-TERM", "-x", "llama-server"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    time.sleep(0.5)
    subprocess.run(
        ["pkill", "-KILL", "-x", "llama-server"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def reference_profiled():
    label = "01-reference-profiled"
    out = ROOT / "results" / f"{label}.json"
    trace = ROOT / "traces" / label
    trace.mkdir(parents=True, exist_ok=True)
    log = ROOT / "logs" / f"{label}-server.log"
    cmd = [
        str(PROFILER),
        "--kernel-trace",
        "-d",
        str(trace),
        "-f",
        "csv",
        "--",
        str(SERVER),
        "-m",
        str(GGUF),
        "-ngl",
        "99",
        "-t",
        "8",
        "--parallel",
        "1",
        "--batch-size",
        "1024",
        "--ubatch-size",
        "1024",
        "--port",
        "59994",
        "-v",
    ]
    subprocess.run(
        ["pkill", "-TERM", "-x", "llama-server"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    time.sleep(0.5)
    start = time.time()
    with log.open("w") as f:
        proc = subprocess.Popen(
            cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True
        )
        ready = False
        deadline = time.time() + min(60, remaining())
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            text = log.read_text(errors="replace")
            if "listening on" in text:
                ready = True
                break
            time.sleep(0.2)
        rc = 1
        if ready:
            client_out = ROOT / "results" / f"{label}.json"
            client_log = ROOT / "logs" / f"{label}-client.log"
            with client_log.open("w") as cf:
                try:
                    rc = subprocess.run(
                        [
                            sys.executable,
                            str(SCRIPTS / "r184a_reference_client.py"),
                            "http://127.0.0.1:59994",
                            str(client_out),
                            "10",
                            str(PROMPT_JSON),
                        ],
                        stdout=cf,
                        stderr=subprocess.STDOUT,
                        timeout=remaining(),
                        check=False,
                    ).returncode
                except subprocess.TimeoutExpired:
                    rc = 124
        stop_group(proc)
    done = time.time()
    (ROOT / "results" / f"{label}.env").write_text(
        f"start_iso={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(start))}\n"
        f"done_iso={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(done))}\n"
        f"elapsed_s={done - start:.3f}\nrc={rc}\nrun_form=PROMPT_ONLY_MAX_TOKENS_0\n"
    )
    if out.exists():
        data = augment(
            out,
            "PROMPT_ONLY_MAX_TOKENS_0",
            "reference_llama_server",
            md5(CLI),
            "NOT_APPLICABLE_REFERENCE_VEHICLE",
            {
                "reference_server_md5": md5(SERVER),
                "reference_cli_md5": md5(CLI),
                "client_rc": rc,
                "status": (
                    "COMPLETE"
                    if len(json.loads(out.read_text()).get("records", [])) == 10
                    else "ERROR"
                ),
            },
        )
    else:
        data = {"status": "ERROR", "driver_rc": rc, "error": "missing reference result"}
        data.update(STAMPS)
        data.update(
            run_form="PROMPT_ONLY_MAX_TOKENS_0",
            vehicle="reference_llama_server",
            wheel_md5=md5(CLI),
            wheel_so_md5="NOT_APPLICABLE_REFERENCE_VEHICLE",
        )
        out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    return data, rc


def ours(label, profiled, reference_name):
    out = ROOT / "results" / f"{label}.json"
    env = os.environ.copy()
    env.update(
        R179_REPO=str(LANE),
        R179_EXPECTED_SO_MD5=WHEEL,
        R179_OUTPUT_REFERENCE=str(
            LANE / "evidence/p13-1218/r179-20261222/reference" / reference_name
        ),
        R179_LABEL=label,
        PYTHONPATH=f"/var/tmp/r181-target:{AHOME}/.venvs/mlx-rocm-p13/lib/python3.14/site-packages",
        MLX_ROCM_QMM_PATH_TRACE="1",
        MLX_ROCM_RETILE_ATTENTION="0",
    )
    for key in (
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
        env.pop(key, None)
    cmd = [str(PY), str(PROBE), str(MODEL), str(out)]
    if profiled:
        cmd = [
            str(PROFILER),
            "--kernel-trace",
            "-d",
            str(ROOT / "traces" / label),
            "-f",
            "csv",
            "--",
        ] + cmd
    form = "PROMPT_ONLY_DIRECT_978_CACHE_PLUS_UNTIMED_OUTPUT_GATE"
    log = ROOT / "logs" / f"{label}.log"
    start = time.time()
    with log.open("w") as f:
        try:
            rc = subprocess.run(
                cmd,
                stdout=f,
                stderr=subprocess.STDOUT,
                timeout=remaining(),
                env=env,
                check=False,
            ).returncode
        except subprocess.TimeoutExpired:
            rc = 124
    done = time.time()
    (ROOT / "results" / f"{label}.env").write_text(
        f"start_iso={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(start))}\n"
        f"done_iso={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(done))}\n"
        f"elapsed_s={done - start:.3f}\nrc={rc}\nrun_form={form}\nprofiered={str(profiled).lower()}\n"
    )
    if out.exists():
        return (
            augment(
                out,
                form,
                "our_mlx_wheel",
                WHEEL,
                WHEEL,
                {"profiled": profiled, "driver_rc": rc},
            ),
            rc,
        )
    data = {"status": "ERROR", "driver_rc": rc, "error": "missing our-wheel result"}
    data.update(STAMPS)
    data.update(
        run_form=form,
        vehicle="our_mlx_wheel",
        wheel_md5=WHEEL,
        wheel_so_md5=WHEEL,
        profiled=profiled,
    )
    out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    return data, rc


results = {}
completed = 0
# The reference vehicle gate is deliberately first and is not profiled.
gate_log = ROOT / "logs" / "00-vehicle-gate.log"
gate_out = ROOT / "results" / "00-vehicle-gate.json"
prompt_value = PROMPT_TEXT.read_text().rstrip("\n")
gate_cmd = [
    str(CLI),
    "-m",
    str(GGUF),
    "-p",
    prompt_value,
    "-n",
    "512",
    "--temp",
    "0",
    "-ngl",
    "99",
    "-t",
    "8",
    "-v",
]
gate_start = time.time()
with gate_log.open("w") as f:
    try:
        gate_rc = subprocess.run(
            gate_cmd,
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
            timeout=remaining(),
            check=False,
        ).returncode
    except subprocess.TimeoutExpired:
        gate_rc = 124
gate_text = gate_log.read_text(errors="replace")
matches = re.findall(r"prompt eval time =\s*([0-9.]+) ms /\s*(\d+) tokens", gate_text)
if matches:
    wall_ms, prompt_n = matches[-1]
    wall_ms = float(wall_ms)
    prompt_n = int(prompt_n)
    tok_s = prompt_n * 1000.0 / wall_ms
else:
    wall_ms, prompt_n, tok_s = None, 0, 0.0
banked = json.loads(
    (
        LANE / "evidence/p13-1218/r146-reference/attempt2/raw/anchor-form/result.json"
    ).read_text()
)
expected = float(banked["expected_tok_s"])
tolerance = float(banked["tolerance"])
gate_pass = (
    bool(matches)
    and prompt_n == 978
    and gate_rc == 0
    and abs(tok_s / expected - 1.0) <= tolerance
)
gate = {
    "status": "PASS" if gate_pass else "VOID",
    "vehicle": "reference_llama_cli",
    "run_form": "GENERATION_ATTACHED_CLI_N512_THREADS8",
    "prompt_n": prompt_n,
    "prompt_ms": wall_ms,
    "tok_s": tok_s,
    "expected_tok_s": expected,
    "tolerance": tolerance,
    "lower_tok_s": expected * (1 - tolerance),
    "upper_tok_s": expected * (1 + tolerance),
    "driver_rc": gate_rc,
    "anchor_source": "evidence/p13-1218/r146-reference/attempt2/raw/anchor-form/result.json",
    "wheel_md5": md5(CLI),
    "wheel_so_md5": "NOT_APPLICABLE_REFERENCE_VEHICLE",
}
gate.update(STAMPS)
gate["wheel_md5"] = md5(CLI)
gate_out.write_text(json.dumps(gate, indent=2, sort_keys=True) + "\n")
(ROOT / "results" / "00-vehicle-gate.env").write_text(
    f"start_iso={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(gate_start))}\n"
    f"done_iso={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(time.time()))}\n"
    f"elapsed_s={time.time() - gate_start:.3f}\nrc={gate_rc}\nrun_form=GENERATION_ATTACHED_CLI_N512_THREADS8\n"
)
print(
    f"R184A-GATE status={gate['status']} tok_s={tok_s} expected_tok_s={expected} tolerance={tolerance}",
    flush=True,
)
if os.environ.get("R184A_GATE_ONLY") == "1":
    done = time.time()
    (ROOT / "results" / "session.env").write_text(
        f"start_iso={START_ISO}\ndone_iso={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(done))}\n"
        f"elapsed_s={done - START:.3f}\nrc={0 if gate_pass else 2}\nruns_completed=0\nruns_requested=4\n"
        f"vehicle_gate={gate['status']}\n"
    )
    sys.exit(0 if gate_pass else 2)
if not gate_pass:
    done = time.time()
    (ROOT / "results" / "session.env").write_text(
        f"start_iso={START_ISO}\ndone_iso={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(done))}\n"
        f"elapsed_s={done - START:.3f}\nrc=2\nruns_completed=0\nruns_requested=4\nvehicle_gate=VOID\n"
    )
    sys.exit(2)
ref, ref_rc = reference_profiled()
results["reference_profiled"] = ref
if ref.get("status") == "COMPLETE" or len(ref.get("records", [])) == 10:
    completed += 1
ours_profiled, op_rc = ours("02-ours-profiled", True, "graded-phi4.json")
results["ours_profiled"] = ours_profiled
if ours_profiled.get("complete"):
    completed += 1
for label, ref_name in (
    ("03-ours-unprofiled-a", "graded-phi4-unprofiled.json"),
    ("04-ours-unprofiled-b", "graded-phi4-unprofiled.json"),
):
    payload, rc = ours(label, False, ref_name)
    results[label] = payload
    if payload.get("complete"):
        completed += 1
DONE = time.time()
rc = 0 if completed == 4 else 1
(ROOT / "results" / "session.env").write_text(
    f"start_iso={START_ISO}\ndone_iso={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(DONE))}\n"
    f"elapsed_s={DONE - START:.3f}\nrc={rc}\nruns_completed={completed}\nruns_requested=4\n"
    f"vehicle_gate=PASS\nwheel_md5={WHEEL}\ngguf_sha256={STAMPS['gguf_sha256']}\n"
    f"prompt_sha256={PROMPT_SHA}\nbuild=NOT_RUN\ndecode=FROZEN\ngpu_used=true\n"
)
print(
    f"R184A-SUMMARY status={'COMPLETE' if rc == 0 else 'INCOMPLETE'} runs_completed={completed}/4 "
    f"elapsed_s={DONE - START:.3f} gate=PASS results={ROOT / 'results'}",
    flush=True,
)
sys.exit(rc)
