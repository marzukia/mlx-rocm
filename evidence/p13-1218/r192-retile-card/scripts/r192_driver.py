#!/usr/bin/env python3
"""Run the R192 no-rebuild retile card on the existing wheel."""

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

AHOME = Path(os.environ["R192_AHOME"])
TMP = Path("/var/tmp")
ROOT = Path(os.environ.get("R192_ROOT", "/var/tmp/r192-run-attempt1"))
LANE = Path("/var/tmp/r184a-lane")
TARGET = Path("/var/tmp/r181-target")
SCRIPTS = Path("/var/tmp/r192-scripts")
PROFILER = Path(os.environ["R192_PROFILER"])
MODEL = AHOME / "models/Phi-4-mini-instruct-q8full"
PY = AHOME / ".venvs/mlx-rocm-p13/bin/python"
PROBE = SCRIPTS / "r192_probe.py"
PROMPT_JSON = SCRIPTS / "phi4-prompt.json"
PROMPT_TEXT = SCRIPTS / "identity_prompt.txt"
REFERENCE_DIR = LANE / "evidence/p13-1218/r179-20261222/reference"
WHEEL = "a88cdbbfe172c16a45470531e94c22ef"
PROFILER_MD5_EXPECTED = "132cb6a860aa84f0457251da97f6aa73"
PROMPT_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
RECORD_HEAD = os.environ.get("R192_RECORD_HEAD", "UNKNOWN")
CAP_S = int(os.environ.get("R192_CAP_S", "360"))
START = time.time()
START_ISO = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(START))


def md5(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def remaining():
    return max(1, int(CAP_S - (time.time() - START)))


def write_session(rc, completed):
    done = time.time()
    (ROOT / "results/session.env").write_text(
        f"start_iso={START_ISO}\ndone_iso={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(done))}\n"
        f"elapsed_s={done - START:.3f}\nrc={rc}\nruns_completed={completed}\nruns_requested=4\n"
        "timed_arm_groups=control_profiled,retile_profiled,unprofiled_wall_pair\n"
        "arm_order=01-control-profiled,02-retile-profiled,03-retile-unprofiled,04-control-unprofiled\n"
        f"wheel_md5={WHEEL}\nprompt_sha256={PROMPT_SHA}\nbuild=NOT_RUN\ndecode=FROZEN\ngpu_used=true\n"
    )


def main():
    if ROOT.exists():
        raise SystemExit(f"R192-ABORT existing_attempt={ROOT}")
    (ROOT / "results").mkdir(parents=True)
    (ROOT / "logs").mkdir()
    (ROOT / "traces").mkdir()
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
        print("R192-ABORT gpu_lock_held", flush=True)
        write_session(4, 0)
        return 4
    lock.write("r192-20261222-attempt1\n")
    lock.flush()
    prompt = json.loads(PROMPT_JSON.read_text())["ids"]
    prompt_sha = hashlib.sha256(" ".join(map(str, prompt)).encode()).hexdigest()
    assert len(prompt) == 978 and prompt_sha == PROMPT_SHA
    wheel_path = TARGET / "mlx/lib/libmlx.so"
    for path in (
        PROFILER,
        PY,
        PROBE,
        PROMPT_JSON,
        PROMPT_TEXT,
        wheel_path,
        MODEL,
        REFERENCE_DIR / "graded-phi4.json",
        REFERENCE_DIR / "graded-phi4-unprofiled.json",
    ):
        if not path.exists():
            raise SystemExit(f"R192-ABORT missing={path}")
    profiler_md5 = md5(PROFILER)
    wheel_md5 = md5(wheel_path)
    assert profiler_md5 == PROFILER_MD5_EXPECTED and wheel_md5 == WHEEL
    lane_head = subprocess.check_output(
        ["git", "-C", str(LANE), "rev-parse", "HEAD"], text=True
    ).strip()
    stamps = {
        "wheel_md5": wheel_md5,
        "wheel_so_md5": wheel_md5,
        "profiler_path": str(PROFILER),
        "profiler_md5": profiler_md5,
        "prompt_sha256": prompt_sha,
        "prompt_tokens": len(prompt),
        "lane_head": lane_head,
        "record_head": RECORD_HEAD,
    }
    environment = ROOT / "logs/00-environment.log"
    with environment.open("w") as handle:
        handle.write(
            f"TMPDIR={TMP}\nWHEEL_MD5={wheel_md5}\nPROFILER_PATH={PROFILER}\nPROFILER_MD5={profiler_md5}\nLANE_HEAD={lane_head}\nRECORD_HEAD={RECORD_HEAD}\n"
        )
        version = subprocess.run(
            [str(PROFILER), "--version"],
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
        )
        handle.write(
            f"PROFILER_VERSION_RC={version.returncode}\n{version.stdout}{version.stderr}"
        )
        df = subprocess.run(
            ["df", "-h", str(TMP)], text=True, capture_output=True, check=False
        )
        handle.write(f"DF_RC={df.returncode}\n{df.stdout}{df.stderr}")
    print(
        f"R192-START wheel={wheel_md5} profiler_md5={profiler_md5} lane_head={lane_head} record_head={RECORD_HEAD}",
        flush=True,
    )

    def run_arm(label, profiled, retile, reference_name):
        out = ROOT / "results" / f"{label}.json"
        env = os.environ.copy()
        env.update(
            R179_REPO=str(LANE),
            R179_EXPECTED_SO_MD5=WHEEL,
            R179_OUTPUT_REFERENCE=str(REFERENCE_DIR / reference_name),
            R179_LABEL=label,
            PYTHONPATH=f"/var/tmp/r181-target:{AHOME}/.venvs/mlx-rocm-p13/lib/python3.14/site-packages",
            MLX_ROCM_QMM_PATH_TRACE="1",
            MLX_ROCM_RETILE_ATTENTION="1" if retile else "0",
            R179_FLAG_ON="1" if retile else "0",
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
            trace = ROOT / "traces" / label
            trace.mkdir()
            cmd = [
                str(PROFILER),
                "--kernel-trace",
                "-d",
                str(trace),
                "-f",
                "csv",
                "--",
            ] + cmd
        log = ROOT / "logs" / f"{label}.log"
        start = time.time()
        with log.open("w") as handle:
            handle.write(f"TMPDIR={TMP}\n")
            df = subprocess.run(
                ["df", "-h", str(TMP)], text=True, capture_output=True, check=False
            )
            handle.write(df.stdout + df.stderr)
            handle.flush()
            try:
                rc = subprocess.run(
                    cmd,
                    stdout=handle,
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
            f"elapsed_s={done - start:.3f}\nrc={rc}\nrun_form=PROMPT_ONLY_DIRECT_978_CACHE_PLUS_UNTIMED_OUTPUT_GATE\n"
            f"profiled={str(profiled).lower()}\nretile={str(retile).lower()}\n"
        )
        if out.exists():
            data = json.loads(out.read_text())
            data.update(stamps)
            data.update(
                run_form="PROMPT_ONLY_DIRECT_978_CACHE_PLUS_UNTIMED_OUTPUT_GATE",
                vehicle="our_mlx_wheel",
                profiled=profiled,
                retile=retile,
                driver_rc=rc,
                card_start_iso=START_ISO,
                cap_s=CAP_S,
            )
            out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        else:
            data = {"status": "ERROR", "driver_rc": rc, "error": "missing result file"}
            data.update(stamps)
            data.update(
                run_form="PROMPT_ONLY_DIRECT_978_CACHE_PLUS_UNTIMED_OUTPUT_GATE",
                vehicle="our_mlx_wheel",
                profiled=profiled,
                retile=retile,
            )
            out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        print(
            f"R192-ARM-DONE label={label} rc={rc} complete={data.get('complete')} output_gate={data.get('output_gate', {}).get('status')}",
            flush=True,
        )
        return data, rc

    arms = [
        ("01-control-profiled", True, False, "graded-phi4.json"),
        ("02-retile-profiled", True, True, "graded-phi4.json"),
        ("03-retile-unprofiled", False, True, "graded-phi4-unprofiled.json"),
        ("04-control-unprofiled", False, False, "graded-phi4-unprofiled.json"),
    ]
    completed = 0
    summary = {}
    for label, profiled, retile, reference_name in arms:
        payload, _ = run_arm(label, profiled, retile, reference_name)
        summary[label] = {
            "complete": bool(payload.get("complete")),
            "output_gate": payload.get("output_gate", {}).get("status"),
            "driver_rc": payload.get("driver_rc"),
        }
        if payload.get("complete"):
            completed += 1
    (ROOT / "results/driver-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    rc = 0 if completed == 4 else 1
    write_session(rc, completed)
    print(
        f"R192-SUMMARY status={'COMPLETE' if rc == 0 else 'INCOMPLETE'} runs_completed={completed}/4 elapsed_s={time.time() - START:.3f} results={ROOT / 'results'}",
        flush=True,
    )
    return rc


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        if ROOT.exists():
            (ROOT / "results/driver-error.json").write_text(
                json.dumps(
                    {"status": "ERROR", "error": str(exc)}, indent=2, sort_keys=True
                )
                + "\n"
            )
            write_session(2, 0)
        print(f"R192-ERROR {type(exc).__name__}: {exc}", flush=True)
        sys.exit(2)
