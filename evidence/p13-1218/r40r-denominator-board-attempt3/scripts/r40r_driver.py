#!/usr/bin/env python3
"""R40R complete 56-arm denominator board; standard library only."""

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
OUT = HOME / "r40r-denominator-board-20261222-attempt3"
VENV = HOME / ".venvs/mlx-rocm-p13"
PYROOT = VENV / "lib/python3.14/site-packages"
PY = VENV / "bin/python"
A_DRIVER = OUT / "scripts/r115_probe.py"
B_DRIVER = OUT / "scripts/r70_probe.py"
EXPECTED_FILE = OUT / "scripts/expected_pins.json"
A_MD5 = "827fc065c4d507d7549af16a45b98846"
B_MD5 = "5d146fba2cac726ffa50c913740d6821"
CAP_S = 1200
START_EPOCH = int(time.time())
START_ISO = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(START_EPOCH))
FAILED = 0
CAP_STOPPED = 0
FINAL_RC = 1
BATTERY_COMPLETE = 0
RAN = []
NOT_RUN = []
MEMORY_DEATH = []
FAILED_CELLS = []
LOCK_HANDLE = None
DRIVER_LOG = OUT / "logs/driver.log"
for directory in (OUT, OUT / "logs", OUT / "results", OUT / "raw", OUT / "scripts"):
    directory.mkdir(parents=True, exist_ok=True)

PR = {
    "repo": HOME / "r72-pr-control-20261222",
    "target": HOME / "r72-pr-target-20261221",
    "head": "ff7bb2589018cc079e375d65d5d44e89dc19fffc",
    "md5": "637ff91e27b1ed966bec41335bd6e674",
}
RESTORED = {
    "repo": HOME / "r72-packed-read-v2-pr",
    "target": HOME / "r112-final-target-20261222",
    "head": "573233c96e954578636116f867351707b407f989",
    "md5": "0af191d941185962de2ba32eb3b8503f",
}
WHEELS = {"pr": PR, "restored": RESTORED}
MODELS = {
    "llama32-3b": HOME
    / ".cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e",
    "phi4-mini": HOME / "models/Phi-4-mini-instruct-q8full",
    "mistral-7b": HOME
    / ".cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5",
    "llama31-8b": HOME
    / ".cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/90215b22ec18e72f623dde2ea7af4097025160e2",
    "gemma-4-e4b": HOME / "models/gemma-4-e4b-it-4bit",
    "qwen35-4b": HOME
    / ".cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-4bit/snapshots/0e7ffd5c629ef7719d4cbc04069232580bfa9d9c",
    "nemotron-e4b": HOME / "models/Nemotron-3.5-Bolt-E4B-4bit",
}
PROMPT_OVERRIDES = {
    "llama32-3b": HOME / "r140-partition/llama32-prompt.json",
}
WRAPPER = OUT / "scripts/prompt_override_runner.py"
BIG_FACES = {"mistral-7b", "llama31-8b"}
ATTEMPT2_RAN = {
    "pr-A-llama32-3b-r1",
    "pr-A-llama32-3b-r2",
    "pr-A-phi4-mini-r1",
    "pr-A-phi4-mini-r2",
    "pr-A-mistral-7b-r1",
}
ARMS = [
    {
        "wheel": wheel,
        "window": window,
        "face": face,
        "round": round_no,
        "label": f"{wheel}-{window}-{face}-r{round_no}",
    }
    for wheel in ("pr", "restored")
    for window in ("A", "B")
    for face in MODELS
    for round_no in (1, 2)
]
ARMS = [spec for spec in ARMS if spec["label"] not in ATTEMPT2_RAN]
assert len(ARMS) == 51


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
        if key.startswith(("MLX_ROCM_", "R40R_")):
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
EXPECTED = None


def finish(rc):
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
        "failed": str(FAILED),
        "rc": str(rc),
        "cap_s": str(CAP_S),
        "cap_stopped": str(CAP_STOPPED),
        "decode": "FROZEN",
        "build": "NOT_RUN",
        "arm_count": str(len(ARMS)),
        "ran_count": str(len(RAN)),
        "not_run_count": str(len(not_run)),
        "memory_death_count": str(len(MEMORY_DEATH)),
        "battery_complete": str(BATTERY_COMPLETE),
        "ran_cells": ",".join(RAN),
        "not_run_cells": ",".join(not_run),
        "memory_death_cells": ",".join(MEMORY_DEATH),
        "failed_cells": ",".join(FAILED_CELLS),
        "standing_label": "CANDIDATE_DENOMINATOR_NOT_YET_GRADED",
        "tag": "R40R-DENOMINATOR-BOARD",
    }
    (OUT / "results/session.env").write_text(
        "".join(f"{k}={v}\n" for k, v in values.items())
    )
    (OUT / "terminal.md").write_text(
        "# R40R denominator-board terminal\n\n"
        f"STATUS=R40R_SESSION_RC_{rc}\n"
        f"START iso={START_ISO} DONE iso={done_iso} ELAPSED_S={elapsed} RC={rc} FAILED={FAILED} CAP_S={CAP_S} CAP_STOPPED={CAP_STOPPED}\n"
        f"ARM_COUNT={len(ARMS)} RAN_COUNT={len(RAN)} NOT_RUN_COUNT={len(not_run)} MEMORY_DEATH_COUNT={len(MEMORY_DEATH)} BATTERY_COMPLETE={BATTERY_COMPLETE}\n"
        f"RAN_CELLS={','.join(RAN)}\nNOT_RUN_CELLS={','.join(not_run)}\nMEMORY_DEATH_CELLS={','.join(MEMORY_DEATH)}\n"
        "CHURN_POLICY=COLD_REP_EXCLUDED_BIG_FACE_EVICTIONS_STATE_LABEL_CHURN_FREE_STEADY_EVICTIONS_ZERO\n"
        "STOP_POLICY=FAILED_GATE_VOIDS_CELL_GRID_CONTINUES_WALL_CAP_OR_VENV_OR_INSTRUMENT_DEATH_STOPS\n"
        "DECODE=FROZEN BUILD=NOT_RUN NO_PERCENTAGE_IN_TERMINAL CANDIDATE_DENOMINATOR_NOT_YET_GRADED\n"
    )
    log(
        f"R40R-SESSION-DONE iso={done_iso} elapsed_s={elapsed} rc={rc} failed={FAILED} cap_stopped={CAP_STOPPED} memory_death={len(MEMORY_DEATH)}"
    )


def append_metrics(logfile, payload, spec):
    with logfile.open("a") as handle:
        for rep in payload.get("reps", []):
            handle.write(
                "R40R-REP-COUNTERS face={face} rep={rep} evictions={evictions} cache_peak={cache_peak} "
                "non_cache_active_bytes={non_cache_active_bytes}\n".format(
                    face=spec["face"],
                    rep=rep.get("rep"),
                    evictions=rep.get("evictions"),
                    cache_peak=rep.get("cache_peak"),
                    non_cache_active_bytes=rep.get("non_cache_active_bytes"),
                )
            )
        handle.write(
            f"R40R-REGION-DEFINITION window={spec['window']} driver={A_DRIVER if spec['window'] == 'A' else B_DRIVER}\n"
        )


def malloc_line(logfile):
    for line in logfile.read_text(errors="replace").splitlines():
        low = line.lower()
        if "malloc" in low and any(
            word in low for word in ("fail", "error", "oom", "out of memory")
        ):
            return line
    return None


def assess(payload, spec):
    config = WHEELS[spec["wheel"]]
    expected = EXPECTED[spec["face"]][spec["wheel"]]
    gate = payload.get("output_gate") or {}
    identity_1 = gate.get("identity_1token") or {}
    identity_8 = gate.get("identity_8token") or {}
    reps = payload.get("reps") or []
    cold_eviction = reps[0].get("evictions") if reps else None
    steady_evictions = [rep.get("evictions") for rep in reps[1:]]
    big_face = spec["face"] in BIG_FACES
    checks = {
        "wheel_md5": payload.get("wheel_so_md5") == config["md5"],
        "repo_head": payload.get("repo_head") == config["head"],
        "prompt_sha": payload.get("prompt_sha256") == expected["prompt_sha256"],
        "prompt_tokens": payload.get("prompt_tokens") == expected["prompt_tokens"],
        "logits_pin": gate.get("logits_sha256") == expected["logits_sha256"],
        "stream_1_pin": identity_1.get("stream_sha") == expected["stream_1"],
        "stream_8_pin": (identity_8.get("stream_sha") or gate.get("stream_sha"))
        == expected["stream_8"],
        "tokens_8_pin": (
            identity_8.get("generated_token_ids") or gate.get("generated_token_ids")
        )
        == expected["tokens_8"],
        "complete_valid": bool(payload.get("complete") and payload.get("valid")),
        "ten_reps": len(reps) == 10,
        "job_form": payload.get("job_form") == "identity_run_gen_tokens_1",
    }
    if not big_face:
        checks["steady_evictions_zero"] = bool(steady_evictions) and all(
            evictions == 0 for evictions in steady_evictions
        )
    failures = [name for name, ok in checks.items() if not ok]
    eviction_state = {
        "cold_eviction": cold_eviction,
        "steady_evictions": steady_evictions,
        "state_label": "BIG_FACE_STATE_BESIDE_WALL" if big_face else "CHURN_FREE_FACE",
        "gate": "NOT_APPLICABLE_BIG_FACE" if big_face else "steady_evictions_zero",
    }
    return checks, failures, eviction_state


def run_arm(spec):
    left = remaining()
    if left <= 0:
        CAP_STOPPED = 1
        return {
            "label": spec["label"],
            "status": "CAP",
            "rc": 124,
            "memory_death": False,
        }
    config = WHEELS[spec["wheel"]]
    face = spec["face"]
    window = spec["window"]
    driver = A_DRIVER if window == "A" else B_DRIVER
    label = spec["label"]
    root = OUT / "raw" / label
    raw_out = root / f"{face}-raw"
    results = root / "results"
    raw_out.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    logfile = root / f"{face}.log"
    env = BASE_ENV.copy()
    env.update(
        {
            "PYTHONPATH": f"{config['target']}:{PYROOT}",
            "R89_PYROOT": str(PYROOT),
            "R70_REPO": str(config["repo"]),
            "R70_EXPECTED_SO_MD5": config["md5"],
            "R70_BINARY_SOURCE": f"R40R_{label}",
            "R70_REQUIRE_RESIDENCY": "0",
            "R70_REPS": "10",
            "R70_OUTPUT_GATE": "1",
            "R115_TIMER_ARM": "1" if window == "A" else "0",
            "R40R_LABEL": label,
            "R40R_PROBE_PATH": str(driver),
        }
    )
    if spec["wheel"] == "restored":
        env["MLX_ROCM_R159"] = "1"
    if face in PROMPT_OVERRIDES:
        env["R140_PROMPT_JSON"] = str(PROMPT_OVERRIDES[face])
        env["R141_PROMPT_JSON"] = str(PROMPT_OVERRIDES[face])
    header = (
        f"R40R-ARM-ENV label={label} wheel={spec['wheel']} window={window} face={face} round={spec['round']} "
        f"repo={config['repo']} target={config['target']} wheel_md5={config['md5']} driver={driver} "
        f"driver_md5={md5(driver)} wrapper_md5={md5(WRAPPER)} prompt_override={PROMPT_OVERRIDES.get(face, 'NONE')} route={('MLX_ROCM_R159=1' if spec['wheel'] == 'restored' else 'PR_DEFAULT')}\n"
        f"R40R-REGION-DEFINITION window={window} driver={driver}\n"
    )
    with logfile.open("a") as handle:
        handle.write(header)
        handle.flush()
        log(f"R40R-ARM-START label={label} remaining_s={left} driver_md5={md5(driver)}")
        try:
            proc = subprocess.run(
                [
                    str(PY),
                    str(WRAPPER),
                    face,
                    str(MODELS[face]),
                    str(raw_out),
                    "unprofiled",
                ],
                cwd=str(config["repo"]),
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=max(1, left),
                check=False,
            )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            handle.write("R40R-PROCESS-TIMEOUT\n")
            rc = 124
            CAP_STOPPED = 1
    (results / f"{face}.rc").write_text(f"{rc}\n")
    if rc == 124 and CAP_STOPPED:
        gates = {"rc_zero": False, "status": "CAP", "rc": rc, "failures": ["wall_cap"]}
        (results / "gates.json").write_text(
            json.dumps(gates, indent=2, sort_keys=True) + "\n"
        )
        log(f"R40R-ARM-CAP label={label} rc={rc}")
        return {
            "label": label,
            "status": "CAP",
            "rc": rc,
            "memory_death": False,
            "failures": ["wall_cap"],
            "stop_grid": True,
        }
    produced = raw_out / f"{face}-unprofiled.json"
    payload = None
    if produced.exists():
        (results / f"{face}.json").write_bytes(produced.read_bytes())
        try:
            payload = json.loads(produced.read_text())
            append_metrics(logfile, payload, spec)
        except Exception as exc:  # noqa: BLE001
            log(f"R40R-METRICS-ERROR label={label} {type(exc).__name__}: {exc}")
    malloc = malloc_line(logfile)
    memory_death = bool(rc not in (0, 124) and face in BIG_FACES and malloc)
    if memory_death:
        gates = {
            "rc_zero": False,
            "status": "MEMORY_DEATH",
            "rc": rc,
            "malloc_line": malloc,
            "checks": {},
            "failures": ["memory_death"],
        }
        (results / "gates.json").write_text(
            json.dumps(gates, indent=2, sort_keys=True) + "\n"
        )
        log(f"R40R-ARM-MEMORY-DEATH label={label} rc={rc} malloc={malloc}")
        return {
            "label": label,
            "status": "MEMORY_DEATH",
            "rc": rc,
            "memory_death": True,
        }
    checks = {}
    failures = ["missing_result"]
    eviction_state = {
        "cold_eviction": None,
        "steady_evictions": [],
        "state_label": "NO_RESULT",
        "gate": "NO_RESULT",
    }
    instrument_death = payload is None or rc not in (0, 2)
    if payload is not None:
        checks, failures, eviction_state = assess(payload, spec)
        instrument_death = rc not in (0, 2)
    if instrument_death:
        status = "INSTRUMENT_DEATH"
        if "instrument_death" not in failures:
            failures.append("instrument_death")
    else:
        status = "PASS" if rc == 0 and not failures else "VOID"
    gates = {
        "rc_zero": rc == 0,
        "checks": checks,
        "failures": failures,
        "status": status,
        "rc": rc,
        "instrument_death": instrument_death,
        "evictions_state": eviction_state,
    }
    (results / "gates.json").write_text(
        json.dumps(gates, indent=2, sort_keys=True) + "\n"
    )
    steady = (payload or {}).get("steady") or {}
    log(
        f"R40R-ARM-EVICTIONS-STATE label={label} STATE_LABEL={eviction_state['state_label']} "
        f"COLD_EVICTION={eviction_state['cold_eviction']} STEADY_EVICTIONS={eviction_state['steady_evictions']} "
        f"WALL_MEDIAN_MS={steady.get('median_ms')}"
    )
    if status != "PASS":
        log(
            f"R40R-ARM-{status} label={label} rc={rc} failures={failures} stop_grid={instrument_death}"
        )
    else:
        log(f"R40R-ARM-DONE label={label} rc=0 gates=PASS")
    return {
        "label": label,
        "status": status,
        "rc": rc,
        "memory_death": False,
        "failures": failures,
        "stop_grid": instrument_death,
    }


def main():
    global FAILED, CAP_STOPPED, BATTERY_COMPLETE, EXPECTED
    EXPECTED = json.loads(EXPECTED_FILE.read_text())
    if (OUT / "results/session.env").exists():
        raise RuntimeError("prior R40R session output present")
    for config in (PR, RESTORED):
        if git_head(config["repo"]) != config["head"]:
            raise RuntimeError(f"source head mismatch: {config['repo']}")
        if md5(config["target"] / "mlx/lib/libmlx.so") != config["md5"]:
            raise RuntimeError(f"wheel mismatch: {config['target']}")
    if md5(A_DRIVER) != A_MD5 or md5(B_DRIVER) != B_MD5:
        raise RuntimeError("driver md5 mismatch")
    if not WRAPPER.is_file():
        raise RuntimeError("prompt override runner missing")
    for prompt in PROMPT_OVERRIDES.values():
        if not prompt.is_file():
            raise RuntimeError(f"frozen prompt missing: {prompt}")
    LOCK_HANDLE = (HOME / "gpu.lock.1").open("a")
    try:
        fcntl.flock(LOCK_HANDLE, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("GPU lock held")
    LOCK_HANDLE.write("r40r-denominator-board-attempt3\n")
    LOCK_HANDLE.flush()
    log(
        f"R40R-START iso={START_ISO} cap_s={CAP_S} arms={len(ARMS)} attempt=3 prior_attempt=2 bound=51x15s+40pct wrapper_md5={md5(WRAPPER)}"
    )
    (OUT / "results/run-plan.json").write_text(
        json.dumps(
            {
                "status": "STARTED",
                "attempt": 3,
                "prior_attempt": 2,
                "build": "NOT_RUN",
                "decode": "FROZEN",
                "cap_s": CAP_S,
                "wall_timeout_s": 1200,
                "named_bound": "51 cells x ~15 s plus 40 percent slack = ~880 s (Cloudy order)",
                "expected": "6-8 minutes",
                "arm_count": len(ARMS),
                "steady_n": 9,
                "prior_attempt2_ran_cells": sorted(ATTEMPT2_RAN),
                "churn_policy": "COLD_REP_EXCLUDED; BIG_FACE_EVICTIONS_STATE_LABEL; CHURN_FREE_STEADY_EVICTIONS_ZERO",
                "stop_policy": "FAILED_GATE_VOIDS_CELL_GRID_CONTINUES; WALL_CAP_OR_VENV_OR_INSTRUMENT_DEATH_STOPS",
                "phi4_cross_session_range_ms": "134.6331-136.1432",
                "standing_label": "CANDIDATE_DENOMINATOR_NOT_YET_GRADED",
                "tag": "R40R-DENOMINATOR-BOARD",
                "wheels": {
                    name: {"head": c["head"], "md5": c["md5"]}
                    for name, c in WHEELS.items()
                },
                "drivers": {
                    "A": {"path": str(A_DRIVER), "md5": md5(A_DRIVER)},
                    "B": {"path": str(B_DRIVER), "md5": md5(B_DRIVER)},
                },
                "wrapper": {"path": str(WRAPPER), "md5": md5(WRAPPER)},
                "prompt_overrides": {
                    face: str(path) for face, path in PROMPT_OVERRIDES.items()
                },
                "expected_pins_file": str(EXPECTED_FILE),
                "arms": ARMS,
                "memory_death_faces": sorted(BIG_FACES),
                "continue_on_memory_death": True,
                "continue_on_void": True,
                "stop_on_instrument_death": True,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    global FINAL_RC
    FINAL_RC = 0
    for spec in ARMS:
        if remaining() <= 0:
            CAP_STOPPED = 1
            FINAL_RC = 124
            break
        result = run_arm(spec)
        RAN.append(spec["label"])
        if result["status"] == "CAP":
            CAP_STOPPED = 1
            FINAL_RC = 124
            break
        if result["status"] == "MEMORY_DEATH":
            MEMORY_DEATH.append(spec["label"])
            continue
        if result["status"] != "PASS":
            FAILED += 1
            FAILED_CELLS.append(spec["label"])
            if FINAL_RC == 0:
                FINAL_RC = result["rc"] or 2
        if result.get("stop_grid"):
            FINAL_RC = result["rc"] or 1
            break
    else:
        BATTERY_COMPLETE = 1
    if CAP_STOPPED:
        BATTERY_COMPLETE = 0
    return FINAL_RC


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
        log(f"R40R-EXCEPTION {type(exc).__name__}: {exc}")
        log(tb)
        rc = 1
    finally:
        finish(rc)
        if LOCK_HANDLE is not None:
            LOCK_HANDLE.close()
    raise SystemExit(rc)
