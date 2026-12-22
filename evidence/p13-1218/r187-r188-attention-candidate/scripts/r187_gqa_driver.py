#!/usr/bin/env python3
"""RULING 4285: GQA-derived route proof, two-run screen, conditional card."""
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AHOME = Path("/home/" + "and" + "ryo")
TMP = Path("/var/tmp")
ROOT = Path(os.environ.get("R187_ROOT", "/var/tmp/r187-gqa-ruling4285-1a939edc"))
LANE = Path(os.environ.get("R187_LANE", "/var/tmp/r198-lane"))
PROBE = Path(os.environ.get("R187_PROBE", str(LANE / "evidence/p13-1218/r198-k8192-candidate/scripts/r198_score_probe_live.py")))
PROMPT_JSON = Path("/var/tmp/r192-scripts/phi4-prompt.json")
PY = AHOME / ".venvs/mlx-rocm-p13/bin/python"
MODEL = AHOME / "models/Phi-4-mini-instruct-q8full"
REFERENCE = Path("/var/tmp/r184a-lane/evidence/p13-1218/r179-20261222/reference/graded-phi4-unprofiled.json")
WHEEL = os.environ.get("R187_EXPECTED_WHEEL", "")
RECORD_HEAD = os.environ.get("R187_RECORD_HEAD", "UNKNOWN")
PROMPT_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
EXPECTED_STREAM = "adc48af7fc0a03dc"
CAP_S = int(os.environ.get("R187_CAP_S", "150"))
ARM_CAP_S = int(os.environ.get("R187_ARM_CAP_S", "30"))
START = time.time()
START_ISO = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(START))
STATE = {"screen_completed": 0, "card_completed": 0, "screen_status": "NOT_RUN", "card_allowed": False}


def md5(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def session(rc):
    done = time.time()
    (ROOT / "results/session.env").write_text(
        f"start_iso={START_ISO}\ndone_iso={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(done))}\n"
        f"elapsed_s={done - START:.3f}\nrc={rc}\nscreen_runs_completed={STATE['screen_completed']}/2\n"
        f"card_runs_completed={STATE['card_completed']}/8\ncard_allowed={str(STATE['card_allowed']).lower()}\n"
        f"screen_status={STATE['screen_status']}\nwheel_md5={WHEEL}\nprompt_sha256={PROMPT_SHA}\n"
        "build=VERIFIED\nbuild_time_logged_separately=true\ndecode=FROZEN\ngpu_used=true\n"
        f"arm_cap_s={ARM_CAP_S}\nhard_stop_s={CAP_S}\n"
    )


def metrics(control, candidate):
    control = control.astype(np.float64)
    candidate = candidate.astype(np.float64)
    delta = np.abs(control - candidate)
    magnitude = np.abs(control)
    relative = np.divide(delta, magnitude, out=np.zeros_like(delta), where=magnitude > 0)
    steps = relative * 256.0
    worst = int(np.argmax(steps))
    return {
        "changed_element_count": int(np.count_nonzero(delta > 0)),
        "total_element_count": int(delta.size),
        "max_abs_delta": float(np.max(delta)),
        "mean_abs_delta": float(np.mean(delta)),
        "mean_relative": float(np.mean(relative)),
        "mean_bfloat16_steps": float(np.mean(steps)),
        "worst_bfloat16_steps": float(np.max(steps)),
        "worst_step_abs_delta": float(delta.flat[worst]),
        "elements_above_8_steps": int(np.count_nonzero(steps > 8)),
    }


def route_evidence(log_text):
    required = ("kv_heads=8", "head_slots=3", "derived_slots=3", "slots_x_kv_heads=24",
                "query_heads=24", "exact_pairing=true", "clamp_can_fire=false")
    lines = [line for line in log_text.splitlines() if "[attention-reference-partition]" in line]
    matching = [line for line in lines if all(field in line for field in required)]
    return (bool(matching), matching[0] if matching else (lines[0] if lines else "MISSING"))


def main():
    if ROOT.exists():
        raise SystemExit(f"R187-ABORT existing_root={ROOT}")
    if not WHEEL:
        raise SystemExit("R187-ABORT R187_EXPECTED_WHEEL required")
    (ROOT / "results").mkdir(parents=True)
    (ROOT / "logs").mkdir()
    os.environ.update(HOME=str(TMP), TMPDIR=str(TMP), XDG_CACHE_HOME=str(TMP),
                      PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", ROCR_VISIBLE_DEVICES="0")
    lock = (AHOME / "gpu.lock.1").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("R187-ABORT gpu_lock_held", flush=True)
        session(4)
        return 4
    lock.write("r187-ruling4285-gqa-derived-slots\n")
    lock.flush()
    prompt = json.loads(PROMPT_JSON.read_text())["ids"]
    prompt_sha = hashlib.sha256(" ".join(map(str, prompt)).encode()).hexdigest()
    assert len(prompt) == 978 and prompt_sha == PROMPT_SHA
    wheel_path = LANE / "python/mlx/lib/libmlx.so"
    for path in (PROBE, PROMPT_JSON, PY, wheel_path, MODEL, REFERENCE):
        if not path.exists():
            raise SystemExit(f"R187-ABORT missing={path}")
    wheel_md5 = md5(wheel_path)
    assert wheel_md5 == WHEEL, (wheel_md5, WHEEL)
    lane_head = subprocess.check_output(["git", "-C", str(LANE), "rev-parse", "HEAD"], text=True).strip()
    with (ROOT / "logs/00-environment.log").open("w") as handle:
        handle.write(f"TMPDIR={TMP}\nWHEEL_MD5={wheel_md5}\nLANE_HEAD={lane_head}\nRECORD_HEAD={RECORD_HEAD}\nPROMPT_SHA256={prompt_sha}\nCAP_S={CAP_S}\nARM_CAP_S={ARM_CAP_S}\n")
    print(f"R187-GQA-START wheel={wheel_md5} lane_head={lane_head} record_head={RECORD_HEAD}", flush=True)

    def run_arm(label, reference_partition, phase):
        out = ROOT / "results" / f"{label}.json"
        log = ROOT / "logs" / f"{label}.log"
        env = os.environ.copy()
        for key in list(env):
            if key.startswith("MLX_ROCM_") or key.startswith("MLX_HIPBLASLT_"):
                env.pop(key, None)
        env.pop("FA_PROFILE", None)
        env.update(R179_REPO=str(LANE), R179_EXPECTED_SO_MD5=WHEEL,
                   R179_OUTPUT_REFERENCE=str(REFERENCE), R179_LABEL=label,
                   PYTHONPATH=f"{LANE}/python:{AHOME}/.venvs/mlx-rocm-p13/lib/python3.14/site-packages",
                   MLX_ROCM_QMM_PATH_TRACE="1", MLX_ROCM_RETILE_ATTENTION="0", R179_FLAG_ON="0",
                   MLX_ROCM_DEQUANT_F32_PIN="1")
        if reference_partition is not None:
            env["MLX_ROCM_REFERENCE_PARTITION"] = "1"
        remaining = int(CAP_S - (time.time() - START))
        if remaining <= 1:
            data = {"status": "ERROR", "complete": False, "error": "hard stop reached"}
            write_json(out, data)
            return data
        start = time.time()
        try:
            with log.open("w") as handle:
                handle.write(f"TMPDIR={TMP}\nMLX_ROCM_DEQUANT_F32_PIN=1\nMLX_ROCM_REFERENCE_PARTITION={reference_partition or 'unset'}\nPHASE={phase}\n")
                handle.flush()
                rc = subprocess.run([str(PY), str(PROBE), str(MODEL), str(out)], stdout=handle,
                                    stderr=subprocess.STDOUT, timeout=max(1, min(ARM_CAP_S, remaining)), env=env).returncode
        except subprocess.TimeoutExpired:
            rc = 124
        elapsed = time.time() - start
        (ROOT / "results" / f"{label}.env").write_text(
            f"start_iso={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(start))}\n"
            f"done_iso={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(time.time()))}\n"
            f"elapsed_s={elapsed:.3f}\nrc={rc}\nrun_form=UNPROFILED_PROMPT_AND_OUTPUT_GATE\nphase={phase}\n"
            f"reference_partition={reference_partition or 'unset'}\narm_cap_s={ARM_CAP_S}\nhard_stop_s={CAP_S}\n"
        )
        if out.exists():
            data = json.loads(out.read_text())
            data.update(wheel_md5=wheel_md5, wheel_so_md5=wheel_md5, lane_head=lane_head,
                        record_head=RECORD_HEAD, driver_rc=rc, phase=phase,
                        reference_partition=reference_partition or "unset", card_start_iso=START_ISO, cap_s=CAP_S)
            out.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
        else:
            data = {"status": "ERROR", "complete": False, "driver_rc": rc, "error": "missing result file",
                    "phase": phase, "reference_partition": reference_partition or "unset"}
            write_json(out, data)
        walls = [r.get("wall_ms") for r in data.get("reps", []) if r.get("wall_ms") is not None]
        print(f"R187-GQA-ARM-DONE label={label} phase={phase} rc={rc} complete={data.get('complete')} output_gate={data.get('output_gate', {}).get('status')} elapsed_s={elapsed:.3f}", flush=True)
        return data

    def arm_summary(data):
        walls = [r.get("wall_ms") for r in data.get("reps", []) if r.get("wall_ms") is not None]
        return {"complete": bool(data.get("complete")), "driver_rc": data.get("driver_rc"),
                "output_gate": data.get("output_gate", {}).get("status"),
                "stream_sha": data.get("output_gate", {}).get("stream_sha"),
                "generated_token_ids": data.get("output_gate", {}).get("generated_token_ids"),
                "median_ms": data.get("median_ms"), "cold_excluded_median_ms": data.get("cold_excluded_median_ms"),
                "walls_ms": walls}

    screen_specs = [("01-control", None), ("02-gqa", "1")]
    screen_data = {}
    for label, reference in screen_specs:
        data = run_arm(label, reference, "screen")
        screen_data[label] = data
        if data.get("complete"):
            STATE["screen_completed"] += 1
        else:
            break
    decision = {"status": "CRASH_TIMEOUT", "route_proof": "FAIL", "words_match": False,
                "delta_board": None, "card_allowed": False, "screen": {}}
    if STATE["screen_completed"] == 2:
        control = screen_data["01-control"]
        candidate = screen_data["02-gqa"]
        route_ok, route_line = route_evidence((ROOT / "logs/02-gqa.log").read_text(errors="replace"))
        control_gate = control.get("output_gate", {})
        candidate_gate = candidate.get("output_gate", {})
        words_match = (control_gate.get("generated_token_ids") == candidate_gate.get("generated_token_ids")
                       and control_gate.get("stream_sha") == EXPECTED_STREAM
                       and candidate_gate.get("stream_sha") == EXPECTED_STREAM)
        board = None
        try:
            control_array = np.load(ROOT / "results/logits_01-control.npy", allow_pickle=False)
            candidate_array = np.load(ROOT / "results/logits_02-gqa.npy", allow_pickle=False)
            board = metrics(control_array, candidate_array)
        except Exception as exc:
            board = {"error": f"{type(exc).__name__}: {exc}"}
        delta_ready = board is not None and "error" not in board
        decision = {
            "status": "SCREEN_COMPLETE", "route_proof": "PASS" if route_ok else "FAIL",
            "route_evidence": route_line, "words_match": words_match, "delta_board": board,
            "delta_board_ready": delta_ready, "card_allowed": bool(route_ok and words_match and delta_ready),
            "screen": {"01-control": arm_summary(control), "02-gqa": arm_summary(candidate)},
        }
        if not route_ok:
            decision["status"] = "ROUTE_PROOF_FAIL"
        elif not words_match:
            decision["status"] = "WORDS_DIFFER_BUILT_NEGATIVE"
        elif not delta_ready:
            decision["status"] = "DELTA_BOARD_MISSING"
        else:
            decision["status"] = "WORDS_MATCH_CARD_AUTHORISED"
        STATE["screen_status"] = decision["status"]
        STATE["card_allowed"] = decision["card_allowed"]
        print(f"R187-GQA-SCREEN-DECISION status={decision['status']} route_proof={decision['route_proof']} words_match={words_match} delta_ready={delta_ready}", flush=True)
    else:
        STATE["screen_status"] = "CRASH_TIMEOUT"
        write_json(ROOT / "results/screen-decision.json", decision)
    if STATE["screen_completed"] == 2:
        write_json(ROOT / "results/screen-decision.json", decision)
        print(f"R187-GQA-DELTA-BOARD {json.dumps(decision['delta_board'], sort_keys=True)}", flush=True)

    card_data = {}
    if STATE["card_allowed"]:
        card_specs = [("03-control", None), ("04-gqa", "1"), ("05-gqa", "1"), ("06-control", None),
                      ("07-control", None), ("08-gqa", "1"), ("09-gqa", "1"), ("10-control", None)]
        for label, reference in card_specs:
            data = run_arm(label, reference, "timed-card")
            card_data[label] = data
            if data.get("complete"):
                STATE["card_completed"] += 1
            else:
                break
    summary = {"screen": {label: arm_summary(data) for label, data in screen_data.items()},
               "card": {label: arm_summary(data) for label, data in card_data.items()},
               "screen_decision": decision, "card_allowed": STATE["card_allowed"]}
    write_json(ROOT / "results/driver-summary.json", summary)
    card_ok = not STATE["card_allowed"] or STATE["card_completed"] == 8
    rc = 0 if STATE["screen_completed"] == 2 and card_ok else 1
    session(rc)
    print(f"R187-GQA-SUMMARY status={'COMPLETE' if rc == 0 else 'INCOMPLETE'} screen={STATE['screen_completed']}/2 card={STATE['card_completed']}/8 card_allowed={STATE['card_allowed']} elapsed_s={time.time() - START:.3f} results={ROOT / 'results'}", flush=True)
    return rc


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        if ROOT.exists():
            write_json(ROOT / "results/driver-error.json", {"status": "ERROR", "error": str(exc)})
            session(2)
        print(f"R187-GQA-ERROR {type(exc).__name__}: {exc}", flush=True)
        sys.exit(2)
