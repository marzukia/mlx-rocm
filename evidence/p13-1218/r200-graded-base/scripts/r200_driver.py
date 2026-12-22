#!/usr/bin/env python3
"""RULING 4291: same-wheel chunked-reduction screen and conditional card."""
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

AHOME = Path("/home/" + "and" + "ryo")
TMP = Path("/var/tmp")
ROOT = Path(os.environ.get("R198_CHUNKED_ROOT", "/var/tmp/r198-chunked-ruling4291-9c35fcf8"))
LANE = Path(os.environ.get("R198_CHUNKED_LANE", "/var/tmp/r198-lane"))
PROBE = Path(os.environ.get("R198_CHUNKED_PROBE", str(LANE / "evidence/p13-1218/r198-k8192-candidate/scripts/r198_score_probe_live.py")))
BOARD = Path(os.environ.get("R198_CHUNKED_BOARD", str(LANE / "evidence/p13-1218/r198-k8192-candidate/scripts/r198_chunked_board.py")))
PROMPT_JSON = Path("/var/tmp/r192-scripts/phi4-prompt.json")
PY = AHOME / ".venvs/mlx-rocm-p13/bin/python"
MODEL = AHOME / "models/Phi-4-mini-instruct-q8full"
REFERENCE = Path("/var/tmp/r184a-lane/evidence/p13-1218/r179-20261222/reference/graded-phi4-unprofiled.json")
WHEEL = os.environ.get("R198_CHUNKED_WHEEL", "")
RECORD_HEAD = os.environ.get("R198_CHUNKED_RECORD_HEAD", "UNKNOWN")
PROMPT_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
EXPECTED_STREAM = "adc48af7fc0a03dc"
EXPECTED_TOKENS = [976, 88835, 540, 52186, 382, 261, 9800, 3675]
CAP_S = int(os.environ.get("R198_CHUNKED_CAP_S", "150"))
ARM_CAP_S = int(os.environ.get("R198_CHUNKED_ARM_CAP_S", "30"))
START = time.time()
START_ISO = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(START))
STATE = {"screen_completed": 0, "card_completed": 0, "screen_status": "NOT_RUN", "card_status": "NOT_RUN", "card_allowed": False, "card_failed": False}
CARD_AUTO = os.environ.get("R200_CARD_AUTO", "1") == "1"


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
        f"screen_status={STATE['screen_status']}\ncard_status={STATE['card_status']}\n"
        f"wheel_md5={WHEEL}\nprompt_sha256={PROMPT_SHA}\nbuild=VERIFIED\nbuild_time_logged_separately=true\n"
        f"decode=FROZEN\ngpu_used=true\narm_cap_s={ARM_CAP_S}\nhard_stop_s={CAP_S}\n"
    )


def route_evidence(log_text):
    calls = {}
    for line in log_text.splitlines():
        if "[chunked-reduction" not in line:
            continue
        call_match = re.search(r"call=(\d+)", line)
        if not call_match:
            continue
        call = call_match.group(1)
        entry = calls.setdefault(call, {"chunks": set(), "merge": False, "line": line, "aligned": True})
        if "[chunked-reduction-chunk]" in line:
            chunk_match = re.search(r"chunk=(\d+)", line)
            if chunk_match:
                entry["chunks"].add(int(chunk_match.group(1)))
                entry["aligned"] = entry["aligned"] and all(
                    field in line for field in
                    ("packed_begin=", "scale_group_begin=", "scale_groups=32", "group_size=64", "aligned=true"))
        else:
            entry["merge"] = all(field in line for field in
                                 ("observed_chunks=4", "kernel=naive_gemm_tiled+chunked_merge",
                                  "scale_groups=32", "group_size=64", "aligned=true"))
            entry["line"] = line
    complete = [entry for entry in calls.values() if len(entry["chunks"]) == 4 and entry["merge"] and entry["aligned"]]
    evidence = complete[0]["line"] if complete else (next(iter(calls.values()))["line"] if calls else "MISSING")
    return bool(complete), evidence


def trace_counts(log_text):
    return {
        "probe": log_text.count("[chunked-probe]"),
        "chunk": log_text.count("[chunked-reduction-chunk]"),
        "fire": log_text.count("[chunked-reduction] call="),
        "reject": log_text.count("[chunked-reduction-reject]"),
    }


def probe_readout(log_text):
    lines = [line for line in log_text.splitlines() if "[chunked-probe]" in line]
    mismatches = sorted({line.split("mismatch=", 1)[1] for line in lines if "mismatch=" in line})
    target = [line for line in lines if "M=978 N=3072 K=8192" in line]
    return {"count": len(lines), "mismatch_strings": mismatches,
            "target_count": len(target), "target_examples": target[:2]}


def main():
    if ROOT.exists():
        raise SystemExit(f"R198-ABORT existing_root={ROOT}")
    if not WHEEL:
        raise SystemExit("R198-ABORT R198_CHUNKED_WHEEL required")
    (ROOT / "results").mkdir(parents=True)
    (ROOT / "logs").mkdir()
    os.environ.update(HOME=str(TMP), TMPDIR=str(TMP), XDG_CACHE_HOME=str(TMP),
                      PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", ROCR_VISIBLE_DEVICES="0")
    lock = (AHOME / "gpu.lock.1").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("R198-ABORT gpu_lock_held", flush=True)
        session(4)
        return 4
    lock.write("r200-graded-base-chunked-reduction\n")
    lock.flush()
    prompt = json.loads(PROMPT_JSON.read_text())["ids"]
    prompt_sha = hashlib.sha256(" ".join(map(str, prompt)).encode()).hexdigest()
    assert len(prompt) == 978 and prompt_sha == PROMPT_SHA
    wheel_path = LANE / "python/mlx/lib/libmlx.so"
    for path in (PROBE, BOARD, PROMPT_JSON, PY, wheel_path, MODEL, REFERENCE):
        if not path.exists():
            raise SystemExit(f"R198-ABORT missing={path}")
    wheel_md5 = md5(wheel_path)
    assert wheel_md5 == WHEEL, (wheel_md5, WHEEL)
    lane_head = subprocess.check_output(["git", "-C", str(LANE), "rev-parse", "HEAD"], text=True).strip()
    with (ROOT / "logs/00-environment.log").open("w") as handle:
        handle.write(f"TMPDIR={TMP}\nWHEEL_MD5={wheel_md5}\nLANE_HEAD={lane_head}\nRECORD_HEAD={RECORD_HEAD}\nPROMPT_SHA256={prompt_sha}\nCAP_S={CAP_S}\nARM_CAP_S={ARM_CAP_S}\n")
    print(f"R198-CHUNKED-START wheel={wheel_md5} lane_head={lane_head} record_head={RECORD_HEAD}", flush=True)
    logs = {}

    def run_arm(label, chunked, phase):
        out = ROOT / "results" / f"{label}.json"
        log = ROOT / "logs" / f"{label}.log"
        logs[label] = log
        env = os.environ.copy()
        for key in list(env):
            if key.startswith("MLX_ROCM_") or key.startswith("MLX_HIPBLASLT_"):
                env.pop(key, None)
        env.pop("FA_PROFILE", None)
        env.update(R179_REPO=str(LANE), R179_EXPECTED_SO_MD5=WHEEL,
                   R179_OUTPUT_REFERENCE=str(REFERENCE), R179_LABEL=label,
                   PYTHONPATH=f"{LANE}/python:{AHOME}/.venvs/mlx-rocm-p13/lib/python3.14/site-packages",
                   MLX_ROCM_QMM_PATH_TRACE="1", MLX_ROCM_RETILE_ATTENTION="0", R179_FLAG_ON="0",
                   MLX_ROCM_DEQUANT_F32_PIN="0")
        if chunked:
            env["MLX_ROCM_CHUNKED_REDUCTION"] = "1"
        remaining = int(CAP_S - (time.time() - START))
        if remaining <= 1:
            data = {"status": "ERROR", "complete": False, "error": "hard stop reached"}
            write_json(out, data)
            return data
        start = time.time()
        try:
            with log.open("w") as handle:
                handle.write(f"TMPDIR={TMP}\nMLX_ROCM_DEQUANT_F32_PIN=0\nMLX_ROCM_CHUNKED_REDUCTION={1 if chunked else 'unset'}\nPHASE={phase}\n")
                handle.flush()
                rc = subprocess.run([str(PY), str(PROBE), str(MODEL), str(out)], stdout=handle,
                                    stderr=subprocess.STDOUT, timeout=max(1, min(ARM_CAP_S, remaining)), env=env).returncode
        except subprocess.TimeoutExpired:
            rc = 124
        elapsed = time.time() - start
        (ROOT / "results" / f"{label}.env").write_text(
            f"start_iso={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(start))}\n"
            f"done_iso={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(time.time()))}\n"
            f"elapsed_s={elapsed:.3f}\nrc={rc}\nrun_form=UNPROFILED_IDENTITY_RUN_GEN_TOKENS_1\nphase={phase}\n"
            f"chunked_reduction={1 if chunked else 'unset'}\npin=0\narm_cap_s={ARM_CAP_S}\nhard_stop_s={CAP_S}\n"
        )
        if out.exists():
            data = json.loads(out.read_text())
            data.update(wheel_md5=wheel_md5, wheel_so_md5=wheel_md5, lane_head=lane_head,
                        record_head=RECORD_HEAD, driver_rc=rc, phase=phase,
                        chunked_reduction=1 if chunked else 0, card_start_iso=START_ISO, cap_s=CAP_S)
            out.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
        else:
            data = {"status": "ERROR", "complete": False, "driver_rc": rc, "error": "missing result file",
                    "phase": phase, "chunked_reduction": 1 if chunked else 0}
            write_json(out, data)
        print(f"R198-CHUNKED-ARM-DONE label={label} phase={phase} rc={rc} complete={data.get('complete')} output_gate={data.get('output_gate', {}).get('status')}", flush=True)
        return data

    def arm_summary(data):
        walls = [r.get("wall_ms") for r in data.get("reps", []) if r.get("wall_ms") is not None]
        return {"complete": bool(data.get("complete")), "driver_rc": data.get("driver_rc"),
                "job_form": data.get("job_form"),
                "output_gate": data.get("output_gate", {}).get("status"),
                "stream_sha": data.get("output_gate", {}).get("stream_sha"),
                "generated_token_ids": data.get("output_gate", {}).get("generated_token_ids"),
                "logits_checksum_match": data.get("output_gate", {}).get("logits_checksum_match"),
                "token_stream_match": data.get("output_gate", {}).get("token_stream_match"),
                "median_ms": data.get("median_ms"), "cold_excluded_median_ms": data.get("cold_excluded_median_ms"),
                "walls_ms": walls}

    def board_for(label):
        candidate = ROOT / "results" / f"logits_{label}.npy"
        control = ROOT / "results/logits_01-control.npy"
        if not candidate.exists() or not control.exists():
            return None
        out = ROOT / "results" / f"{label}-board.json"
        try:
            proc = subprocess.run([str(PY), str(BOARD), str(control), str(candidate), str(out)],
                                  capture_output=True, text=True, timeout=30, env=os.environ.copy())
            if proc.stdout:
                print(proc.stdout, end="", flush=True)
            if proc.returncode != 0 or not out.exists():
                return {"gate_pass": False, "error": f"board rc={proc.returncode}"}
            return json.loads(out.read_text())
        except Exception as exc:
            return {"gate_pass": False, "error": f"{type(exc).__name__}: {exc}"}

    screen_specs = [("01-control", False), ("02-chunked", True)]
    screen_data = {}
    for label, chunked in screen_specs:
        data = run_arm(label, chunked, "screen")
        screen_data[label] = data
        if data.get("complete"):
            STATE["screen_completed"] += 1
        else:
            break
        if label == "01-control":
            control_probe_count = trace_counts(logs[label].read_text(errors="replace"))["probe"]
            if control_probe_count == 0:
                decision = {"status": "CONTROL_PROBE_NULL", "control_probe_count": 0, "card_allowed": False}
                write_json(ROOT / "results/screen-decision.json", decision)
                STATE["screen_status"] = "CONTROL_PROBE_NULL"
                STATE["card_status"] = "NOT_RUN_CONTROL_PROBE_NULL"
                write_json(ROOT / "results/driver-summary.json", {"screen_decision": decision})
                session(1)
                print(f"R200-CONTROL-PROBE-NULL count=0 results={ROOT / 'results'}", flush=True)
                return 1
    decision = {"status": "CRASH_TIMEOUT", "route_proof": "FAIL", "words_match": False,
                "accuracy_pass": False, "card_allowed": False, "screen": {}}
    if STATE["screen_completed"] == 2:
        control = screen_data["01-control"]
        candidate = screen_data["02-chunked"]
        route_ok, route_line = route_evidence(logs["02-chunked"].read_text(errors="replace"))
        control_gate = control.get("output_gate", {})
        candidate_gate = candidate.get("output_gate", {})
        words_match = (control_gate.get("generated_token_ids") == candidate_gate.get("generated_token_ids")
                       and control_gate.get("stream_sha") == EXPECTED_STREAM
                       and candidate_gate.get("stream_sha") == EXPECTED_STREAM)
        reconciliation = (
            control_gate.get("logits_checksum_match") is True
            and control_gate.get("token_stream_match") is True
            and control_gate.get("stream_sha") == EXPECTED_STREAM
            and control_gate.get("generated_token_ids") == EXPECTED_TOKENS
            and control.get("job_form") == "identity_run_gen_tokens_1"
        )
        board = board_for("02-chunked")
        accuracy_pass = bool(board and board.get("gate_pass"))
        counts = trace_counts(logs["02-chunked"].read_text(errors="replace"))
        control_readout = probe_readout(logs["01-control"].read_text(errors="replace"))
        candidate_readout = probe_readout(logs["02-chunked"].read_text(errors="replace"))
        decision = {
            "status": "SCREEN_COMPLETE", "route_proof": "PASS" if route_ok else "FAIL",
            "route_evidence": route_line, "words_match": words_match,
            "reconciliation": reconciliation,
            "reconciliation_detail": {
                "baseline_logits_sha256": control_gate.get("reference_logits_sha256"),
                "control_logits_sha256": control_gate.get("logits_sha256"),
                "baseline_stream_sha": control_gate.get("reference_stream_sha"),
                "control_stream_sha": control_gate.get("stream_sha"),
                "expected_tokens": EXPECTED_TOKENS,
                "job_form": control.get("job_form"), "match": reconciliation,
            },
            "trace_counts": counts,
            "probe_readout": {"01-control": control_readout, "02-chunked": candidate_readout},
            "accuracy_pass": accuracy_pass, "delta_board": board,
            "card_allowed": bool(route_ok and words_match and accuracy_pass and reconciliation),
            "screen": {"01-control": arm_summary(control), "02-chunked": arm_summary(candidate)},
        }
        if not route_ok:
            decision["status"] = "ROUTE_PROOF_FAIL"
        elif not words_match:
            decision["status"] = "WORDS_DIFFER_BUILT_NEGATIVE"
        elif not accuracy_pass:
            decision["status"] = "ACCURACY_GATE_FAIL"
        elif not reconciliation:
            decision["status"] = "RECONCILIATION_FAIL"
        else:
            decision["status"] = "WORDS_MATCH_CARD_AUTHORISED"
        STATE["screen_status"] = decision["status"]
        STATE["card_allowed"] = decision["card_allowed"]
        write_json(ROOT / "results/screen-decision.json", decision)
        print(f"R200-RECONCILIATION status={'RECONCILED' if reconciliation else 'NOT_RECONCILED'} stream={control_gate.get('stream_sha')} tokens={control_gate.get('generated_token_ids')} logits={control_gate.get('logits_sha256')}", flush=True)
        for arm, readout in (("01-control", control_readout), ("02-chunked", candidate_readout)):
            print(f"R200-PROBE-READOUT arm={arm} count={readout['count']} mismatches={readout['mismatch_strings']} target_count={readout['target_count']}", flush=True)
        print(f"R198-CHUNKED-SCREEN-DECISION status={decision['status']} route_proof={decision['route_proof']} words_match={words_match} accuracy_pass={accuracy_pass} reconciliation={reconciliation} probe={counts['probe']} fire={counts['fire']}", flush=True)
    else:
        STATE["screen_status"] = "CRASH_TIMEOUT"
        write_json(ROOT / "results/screen-decision.json", decision)

    card_data = {}
    if STATE["card_allowed"] and CARD_AUTO:
        STATE["card_status"] = "RUNNING"
        card_specs = [("03-control", False), ("04-chunked", True), ("05-chunked", True), ("06-control", False),
                      ("07-control", False), ("08-chunked", True), ("09-chunked", True), ("10-control", False)]
        control_ids = screen_data["01-control"].get("output_gate", {}).get("generated_token_ids")
        for label, chunked in card_specs:
            data = run_arm(label, chunked, "timed-card")
            card_data[label] = data
            if not data.get("complete"):
                STATE["card_failed"] = True
                break
            STATE["card_completed"] += 1
            if chunked:
                route_ok, _ = route_evidence(logs[label].read_text(errors="replace"))
                gate = data.get("output_gate", {})
                words_ok = (gate.get("generated_token_ids") == control_ids
                            and gate.get("stream_sha") == EXPECTED_STREAM
                            and gate.get("token_stream_match") is True
                            and gate.get("logits_checksum_match") is True)
                if not route_ok or not words_ok:
                    STATE["card_failed"] = True
                    break
            board = board_for(label)
            if not board or not board.get("gate_pass"):
                STATE["card_failed"] = True
                break
        STATE["card_status"] = "GATE_FAIL" if STATE["card_failed"] else ("COMPLETE" if STATE["card_completed"] == 8 else "CRASH_TIMEOUT")
    elif STATE["card_allowed"]:
        STATE["card_status"] = "NOT_RUN_AWAITING_CLOUDY"
    else:
        STATE["card_status"] = "NOT_RUN_SCREEN_GATE"
    summary = {"screen": {label: arm_summary(data) for label, data in screen_data.items()},
               "card": {label: arm_summary(data) for label, data in card_data.items()},
               "screen_decision": decision, "card_allowed": STATE["card_allowed"], "card_failed": STATE["card_failed"]}
    write_json(ROOT / "results/driver-summary.json", summary)
    card_ok = not STATE["card_allowed"] or (not CARD_AUTO) or (STATE["card_completed"] == 8 and not STATE["card_failed"])
    rc = 0 if STATE["screen_completed"] == 2 and card_ok else 1
    session(rc)
    print(f"R198-CHUNKED-SUMMARY status={'COMPLETE' if rc == 0 else 'INCOMPLETE'} screen={STATE['screen_completed']}/2 card={STATE['card_completed']}/8 card_allowed={STATE['card_allowed']} card_failed={STATE['card_failed']} elapsed_s={time.time() - START:.3f} results={ROOT / 'results'}", flush=True)
    return rc


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        if ROOT.exists():
            write_json(ROOT / "results/driver-error.json", {"status": "ERROR", "error": str(exc)})
            session(2)
        print(f"R198-CHUNKED-ERROR {type(exc).__name__}: {exc}", flush=True)
        sys.exit(2)
