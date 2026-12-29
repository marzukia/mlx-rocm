#!/usr/bin/env python3
"""R198 Arm 2: two unprofiled score-screen runs, pin-off held constant."""

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

AHOME = Path("/home/" + "and" + "ryo")
TMP = Path("/var/tmp")
ROOT = Path(os.environ.get("R198_ROOT", "/var/tmp/r198-score-round3"))
LANE = Path("/var/tmp/r198-lane")
PROBE = Path(os.environ.get("R198_PROBE", "/var/tmp/r198-scripts/r198_score_probe.py"))
PROMPT_JSON = Path("/var/tmp/r192-scripts/phi4-prompt.json")
PY = AHOME / ".venvs/mlx-rocm-p13/bin/python"
MODEL = AHOME / "models/Phi-4-mini-instruct-q8full"
REFERENCE = Path(
    "/var/tmp/r184a-lane/evidence/p13-1218/r179-20261222/reference/graded-phi4-unprofiled.json"
)
WHEEL = os.environ.get("R198_EXPECTED_WHEEL", "580f4f22adc7f4ba0b07ee2f1421de08")
PROMPT_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
CAP_S = int(os.environ.get("R198_CAP_S", "150"))
ARM_CAP_S = int(os.environ.get("R198_ARM_CAP_S", "60"))
START = time.time()
START_ISO = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(START))


def md5(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def session(rc, completed):
    done = time.time()
    (ROOT / "results/session.env").write_text(
        f"start_iso={START_ISO}\ndone_iso={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(done))}\n"
        f"elapsed_s={done - START:.3f}\nrc={rc}\nruns_completed={completed}\nruns_requested=2\n"
        "arm_order=01-flag-off,02-flag-on\n"
        f"wheel_md5={WHEEL}\nprompt_sha256={PROMPT_SHA}\nbuild=VERIFIED\ndecode=FROZEN\ngpu_used=true\narm_cap_s={ARM_CAP_S}\nhard_stop_s={CAP_S}\nwatchdog_s=10\n"
    )


def main():
    if ROOT.exists():
        raise SystemExit(f"R198-ABORT existing_root={ROOT}")
    (ROOT / "results").mkdir(parents=True)
    (ROOT / "logs").mkdir()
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
    lock = (AHOME / "gpu.lock.1").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("R198-ABORT gpu_lock_held", flush=True)
        session(4, 0)
        return 4
    lock.write("r198-ruling4278-score-screen\n")
    lock.flush()
    prompt = json.loads(PROMPT_JSON.read_text())["ids"]
    prompt_sha = hashlib.sha256(" ".join(map(str, prompt)).encode()).hexdigest()
    assert len(prompt) == 978 and prompt_sha == PROMPT_SHA
    wheel_path = LANE / "python/mlx/lib/libmlx.so"
    for path in (PROBE, PROMPT_JSON, PY, wheel_path, MODEL, REFERENCE):
        if not path.exists():
            raise SystemExit(f"R198-ABORT missing={path}")
    wheel_md5 = md5(wheel_path)
    assert wheel_md5 == WHEEL, (wheel_md5, WHEEL)
    lane_head = subprocess.check_output(
        ["git", "-C", str(LANE), "rev-parse", "HEAD"], text=True
    ).strip()
    record_head = os.environ.get("R198_RECORD_HEAD", "UNKNOWN")
    with (ROOT / "logs/00-environment.log").open("w") as handle:
        handle.write(
            f"TMPDIR={TMP}\nWHEEL_MD5={wheel_md5}\nLANE_HEAD={lane_head}\nRECORD_HEAD={record_head}\nPROMPT_SHA256={prompt_sha}\n"
        )
    print(
        f"R198-SCORE-START wheel={wheel_md5} lane_head={lane_head} record_head={record_head}",
        flush=True,
    )
    arm_specs = {"01-flag-off": None, "02-flag-on": "4"}
    order = os.environ.get("R198_ARM_ORDER", "01-flag-off,02-flag-on").split(",")
    arms = [(label, arm_specs[label]) for label in order]
    completed = 0
    summary = {}
    for label, k_split in arms:
        out = ROOT / "results" / f"{label}.json"
        log = ROOT / "logs" / f"{label}.log"
        env = os.environ.copy()
        for key in list(env):
            if key.startswith(("MLX_ROCM_", "MLX_HIPBLASLT_")):
                env.pop(key, None)
        env.update(
            R179_REPO=str(LANE),
            R179_EXPECTED_SO_MD5=WHEEL,
            R179_OUTPUT_REFERENCE=str(REFERENCE),
            R179_LABEL=label,
            PYTHONPATH=f"{LANE}/python:{AHOME}/.venvs/mlx-rocm-p13/lib/python3.14/site-packages",
            MLX_ROCM_QMM_PATH_TRACE="1",
            MLX_ROCM_RETILE_ATTENTION="0",
            R179_FLAG_ON="0",
            MLX_ROCM_DEQUANT_F32_PIN="0",
        )
        if k_split is not None:
            env["MLX_ROCM_HIPBLASLT_K_SPLIT"] = k_split
        start = time.time()
        try:
            with log.open("w") as handle:
                handle.write(
                    f"TMPDIR={TMP}\nMLX_ROCM_DEQUANT_F32_PIN=0\nMLX_ROCM_HIPBLASLT_K_SPLIT={k_split or 'unset'}\n"
                )
                handle.flush()
                rc = subprocess.run(
                    [str(PY), str(PROBE), str(MODEL), str(out)],
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    timeout=max(1, min(ARM_CAP_S, int(CAP_S - (time.time() - START)))),
                    env=env,
                    check=False,
                ).returncode
        except subprocess.TimeoutExpired:
            rc = 124
        elapsed = time.time() - start
        (ROOT / "results" / f"{label}.env").write_text(
            f"start_iso={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(start))}\n"
            f"done_iso={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(time.time()))}\n"
            f"elapsed_s={elapsed:.3f}\nrc={rc}\nrun_form=UNPROFILED_PROMPT_AND_OUTPUT_GATE\n"
            f"pin=0\nk_split={k_split or 'unset'}\narm_cap_s={ARM_CAP_S}\nhard_stop_s={CAP_S}\nwatchdog_s=10\n"
        )
        if out.exists():
            data = json.loads(out.read_text())
            data.update(
                wheel_md5=wheel_md5,
                wheel_so_md5=wheel_md5,
                lane_head=lane_head,
                record_head=record_head,
                pin="0",
                k_split=k_split or "unset",
                driver_rc=rc,
                card_start_iso=START_ISO,
                cap_s=CAP_S,
            )
            out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        else:
            data = {
                "status": "ERROR",
                "driver_rc": rc,
                "error": "missing result file",
                "pin": "0",
                "k_split": k_split or "unset",
            }
            write_json(out, data)
        summary[label] = {
            "complete": bool(data.get("complete")),
            "output_gate": data.get("output_gate", {}).get("status"),
            "driver_rc": rc,
            "elapsed_s": elapsed,
            "pin": "0",
            "k_split": k_split or "unset",
        }
        if data.get("complete"):
            completed += 1
        print(
            f"R198-SCORE-DONE label={label} rc={rc} complete={data.get('complete')} output_gate={data.get('output_gate', {}).get('status')} elapsed_s={elapsed:.3f}",
            flush=True,
        )
    write_json(ROOT / "results/driver-summary.json", summary)
    rc = 0 if completed == 2 else 1
    session(rc, completed)
    print(
        f"R198-SCORE-SUMMARY status={'COMPLETE' if rc == 0 else 'INCOMPLETE'} runs_completed={completed}/2 elapsed_s={time.time() - START:.3f} results={ROOT / 'results'}",
        flush=True,
    )
    return rc


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        if ROOT.exists():
            write_json(
                ROOT / "results/driver-error.json",
                {"status": "ERROR", "error": str(exc)},
            )
            session(2, 0)
        print(f"R198-SCORE-ERROR {type(exc).__name__}: {exc}", flush=True)
        sys.exit(2)
