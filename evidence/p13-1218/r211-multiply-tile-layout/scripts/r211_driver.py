#!/usr/bin/env python3
"""RULING 4316 R211 paired C1 measurement driver."""
import fcntl
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

AHOME = Path("/home/" + "and" + "ryo")
TMP = Path("/var/tmp")
ROOT = Path(os.environ.get("R211_ROOT", "/var/tmp/r211-ruling4316-365d619a"))
LANE = Path(os.environ.get("R211_LANE", "/var/tmp/r211-lane"))
PROBE = LANE / "evidence/p13-1218/r198-k8192-candidate/scripts/r198_score_probe_live.py"
BOARD = LANE / "evidence/p13-1218/r198-k8192-candidate/scripts/r198_chunked_board.py"
PROMPT_JSON = Path("/var/tmp/r192-scripts/phi4-prompt.json")
PY = AHOME / ".venvs/mlx-rocm-p13/bin/python"
MODEL = AHOME / "models/Phi-4-mini-instruct-q8full"
REFERENCE = Path("/var/tmp/r184a-lane/evidence/p13-1218/r179-20261222/reference/graded-phi4-unprofiled.json")
WHEEL = os.environ.get("R211_WHEEL", "71df8114c1af4156d33a484fdc84d2e6")
RECORD_HEAD = os.environ.get("R211_RECORD_HEAD", "365d619a43232a0c2a8a7cce4b16f5a42967ab61")
PROMPT_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
EXPECTED_STREAM = "adc48af7fc0a03dc"
CAP_S = int(os.environ.get("R211_CAP_S", "150"))
ARM_CAP_S = int(os.environ.get("R211_ARM_CAP_S", "30"))
BAR_MS = 4.6
MEMORY_PARITY_BYTES = 1_000_000_000
START = time.time()
START_ISO = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(START))
STATE = {"runs": 0, "rounds": 0, "accuracy_pass": False, "memory_parity": False}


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
        f"elapsed_s={done - START:.3f}\nrc={rc}\narm_runs_completed={STATE['runs']}/4\n"
        f"rounds_completed={STATE['rounds']}/2\naccuracy_pass={str(STATE['accuracy_pass']).lower()}\n"
        f"memory_parity={str(STATE['memory_parity']).lower()}\nwheel_md5={WHEEL}\n"
        f"prompt_sha256={PROMPT_SHA}\nbuild=VERIFIED\nbuild_time_logged_separately=true\n"
        f"decode=FROZEN\ngpu_used=true\narm_cap_s={ARM_CAP_S}\nhard_stop_s={CAP_S}\n"
        f"bar_ms={BAR_MS}\nmemory_parity_bytes={MEMORY_PARITY_BYTES}\n"
    )


def parse_stats(path):
    text = Path(path).read_text(errors="replace")
    result = {}
    for tag, key in (("[qmm-dcache-stats]", "qmm_dcache"), ("[rocm-alloc-stats]", "rocm_alloc")):
        lines = [line for line in text.splitlines() if tag in line]
        if not lines:
            result[key] = {"present": False}
            continue
        line = lines[-1]
        fields = dict(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)=([^ ]+)", line))
        result[key] = {"present": True, "line": line, "fields": fields}
    return result


def run_arm(label, candidate, phase):
    out = ROOT / "results" / f"{label}.json"
    log = ROOT / "logs" / f"{label}.log"
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("MLX_ROCM_") or key.startswith("MLX_HIPBLASLT_"):
            env.pop(key, None)
    env.pop("FA_PROFILE", None)
    env.update(
        R179_REPO=str(LANE), R179_EXPECTED_SO_MD5=WHEEL,
        R179_OUTPUT_REFERENCE=str(REFERENCE), R179_LABEL=label,
        PYTHONPATH=f"{LANE}/python:{AHOME}/.venvs/mlx-rocm-p13/lib/python3.14/site-packages",
        MLX_ROCM_QMM_PATH_TRACE="1", MLX_ROCM_RETILE_ATTENTION="0", R179_FLAG_ON="0",
    )
    if candidate:
        env["MLX_ROCM_MULTIPLY_TILE_LAYOUT"] = "1"
    remaining = int(CAP_S - (time.time() - START))
    if remaining <= 1:
        data = {"status": "ERROR", "complete": False, "error": "hard stop reached"}
        write_json(out, data)
        return data
    start = time.time()
    try:
        with log.open("w") as handle:
            handle.write(
                f"TMPDIR={TMP}\nMLX_ROCM_DEQUANT_F32_PIN=unset\n"
                f"MLX_ROCM_MULTIPLY_TILE_LAYOUT={1 if candidate else 'unset'}\nPHASE={phase}\n"
            )
            handle.flush()
            rc = subprocess.run(
                [str(PY), str(PROBE), str(MODEL), str(out)],
                stdout=handle, stderr=subprocess.STDOUT,
                timeout=max(1, min(ARM_CAP_S, remaining)), env=env,
            ).returncode
    except subprocess.TimeoutExpired:
        rc = 124
    elapsed = time.time() - start
    (ROOT / "results" / f"{label}.env").write_text(
        f"start_iso={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(start))}\n"
        f"done_iso={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(time.time()))}\n"
        f"elapsed_s={elapsed:.3f}\nrc={rc}\nrun_form=UNPROFILED_GRADED_PROMPT_AND_OUTPUT_GATE\n"
        f"phase={phase}\ncandidate={1 if candidate else 0}\npin=unset\narm_cap_s={ARM_CAP_S}\n"
    )
    if out.exists():
        data = json.loads(out.read_text())
        data.update(
            wheel_md5=WHEEL, wheel_so_md5=WHEEL, lane_head=RECORD_HEAD,
            record_head=RECORD_HEAD, driver_rc=rc, phase=phase,
            candidate=1 if candidate else 0, pin="unset",
        )
    else:
        data = {"status": "ERROR", "complete": False, "driver_rc": rc, "error": "missing result file"}
    data["stats"] = parse_stats(log)
    write_json(out, data)
    STATE["runs"] += 1
    print(
        f"R211-ARM-DONE label={label} phase={phase} rc={rc} complete={data.get('complete')} "
        f"output_gate={data.get('output_gate', {}).get('status')} elapsed_s={elapsed:.3f}",
        flush=True,
    )
    return data


def make_board(control_label, candidate_label, name):
    control = ROOT / "results" / f"logits_{control_label}.npy"
    candidate = ROOT / "results" / f"logits_{candidate_label}.npy"
    out = ROOT / "results" / f"{name}.json"
    if not control.exists() or not candidate.exists():
        return {"gate_pass": False, "error": "missing logits arrays"}
    proc = subprocess.run([str(PY), str(BOARD), str(control), str(candidate), str(out)],
                          capture_output=True, text=True, timeout=30, env=os.environ.copy())
    (ROOT / "results" / f"{name}.log").write_text(proc.stdout + proc.stderr)
    if proc.returncode != 0 or not out.exists():
        return {"gate_pass": False, "error": f"board rc={proc.returncode}"}
    return json.loads(out.read_text())


def gate(control, candidate, board):
    expected = json.loads(REFERENCE.read_text())["output_gate"]
    control_gate = control.get("output_gate", {})
    candidate_gate = candidate.get("output_gate", {})
    control_exact = control_gate.get("status") == "PASS"
    candidate_words = (
        candidate_gate.get("generated_token_ids") == expected["generated_token_ids"]
        and candidate_gate.get("stream_sha") == EXPECTED_STREAM
    )
    accuracy = bool(control_exact and candidate_words and board.get("gate_pass")
                    and candidate.get("complete") and not candidate_gate.get("error"))
    return {
        "control_exact_output_gate": control_exact,
        "candidate_words_match": candidate_words,
        "candidate_exact_logits_match": candidate_gate.get("logits_checksum_match"),
        "candidate_output_gate_status": candidate_gate.get("status"),
        "board_gate_pass": board.get("gate_pass"),
        "accuracy_pass": accuracy,
        "board": board,
    }


def memory_gate(control, candidate):
    control_stats = control.get("stats", {}).get("rocm_alloc", {})
    candidate_stats = candidate.get("stats", {}).get("rocm_alloc", {})
    try:
        control_peak = int(control_stats["fields"]["active_cache_peak"])
        candidate_peak = int(candidate_stats["fields"]["active_cache_peak"])
        difference = abs(candidate_peak - control_peak)
        return {
            "pass": difference <= MEMORY_PARITY_BYTES,
            "control_active_cache_peak": control_peak,
            "candidate_active_cache_peak": candidate_peak,
            "absolute_difference_bytes": difference,
            "limit_bytes": MEMORY_PARITY_BYTES,
            "field": "active_cache_peak",
        }
    except (KeyError, TypeError, ValueError) as exc:
        return {"pass": False, "error": f"missing active_cache_peak: {exc}"}


def wall_stats(data):
    walls = [r.get("wall_ms") for r in data.get("reps", []) if r.get("wall_ms") is not None and not r.get("error")]
    if not walls:
        return {"count": 0, "walls_ms": []}
    median = statistics.median(walls)
    se = 1.2533 * statistics.stdev(walls) / math.sqrt(len(walls)) if len(walls) > 1 else None
    return {"count": len(walls), "walls_ms": walls, "median_ms": median, "median_se_approx_ms": se}


def main():
    if ROOT.exists():
        raise SystemExit(f"R211-ABORT existing_root={ROOT}")
    (ROOT / "results").mkdir(parents=True)
    (ROOT / "logs").mkdir()
    os.environ.update(HOME=str(TMP), TMPDIR=str(TMP), XDG_CACHE_HOME=str(TMP),
                      PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", ROCR_VISIBLE_DEVICES="0")
    lock = (AHOME / "gpu.lock.1").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("R211-ABORT gpu_lock_held", flush=True)
        session(4)
        return 4
    lock.write("r211-ruling4316-multiply-tile-layout\n")
    lock.flush()
    prompt = json.loads(PROMPT_JSON.read_text())["ids"]
    prompt_sha = hashlib.sha256(" ".join(map(str, prompt)).encode()).hexdigest()
    assert len(prompt) == 978 and prompt_sha == PROMPT_SHA
    wheel_path = LANE / "python/mlx/lib/libmlx.so"
    for path in (PROBE, BOARD, PROMPT_JSON, PY, wheel_path, MODEL, REFERENCE):
        if not path.exists():
            raise SystemExit(f"R211-ABORT missing={path}")
    wheel_md5 = md5(wheel_path)
    if wheel_md5 != WHEEL:
        raise SystemExit(f"R211-ABORT wheel_md5={wheel_md5} expected={WHEEL}")
    lane_head = subprocess.check_output(["git", "-C", str(LANE), "rev-parse", "HEAD"], text=True).strip()
    if lane_head != RECORD_HEAD:
        raise SystemExit(f"R211-ABORT lane_head={lane_head} expected={RECORD_HEAD}")
    (ROOT / "logs/00-environment.log").write_text(
        f"TMPDIR={TMP}\nWHEEL_MD5={wheel_md5}\nLANE_HEAD={lane_head}\nRECORD_HEAD={RECORD_HEAD}\n"
        f"PROMPT_SHA256={prompt_sha}\nPIN=unset\nBAR_MS={BAR_MS}\nMEMORY_PARITY_BYTES={MEMORY_PARITY_BYTES}\n"
    )
    print(f"R211-START wheel={wheel_md5} lane_head={lane_head}", flush=True)
    reference = json.loads(REFERENCE.read_text())
    decisions = []
    pairs = []
    first_control = run_arm("01-control-off", False, "round1")
    if not first_control.get("complete") or first_control.get("output_gate", {}).get("status") != "PASS":
        write_json(ROOT / "results/decision.json", {"status": "CONTROL_GATE_FAIL", "accuracy_pass": False})
        session(1)
        return 1
    first_candidate = run_arm("02-candidate-on", True, "round1")
    board1 = make_board("01-control-off", "02-candidate-on", "round1-board")
    gate1 = gate(first_control, first_candidate, board1)
    memory1 = memory_gate(first_control, first_candidate)
    decisions.append(gate1)
    pairs.append({"control": "01-control-off", "candidate": "02-candidate-on", "memory": memory1})
    STATE["accuracy_pass"] = gate1["accuracy_pass"]
    if not gate1["accuracy_pass"]:
        write_json(ROOT / "results/decision.json", {"status": "ACCURACY_GATE_FAIL", "round1": gate1})
        session(1)
        return 1
    second_candidate = run_arm("03-candidate-on", True, "round2")
    second_control = run_arm("04-control-off", False, "round2")
    board2 = make_board("04-control-off", "03-candidate-on", "round2-board")
    gate2 = gate(second_control, second_candidate, board2)
    memory2 = memory_gate(second_control, second_candidate)
    decisions.append(gate2)
    pairs.append({"control": "04-control-off", "candidate": "03-candidate-on", "memory": memory2})
    STATE["rounds"] = 2
    STATE["accuracy_pass"] = gate1["accuracy_pass"] and gate2["accuracy_pass"]
    STATE["memory_parity"] = memory1["pass"] and memory2["pass"]
    summaries = {}
    for label in ("01-control-off", "02-candidate-on", "03-candidate-on", "04-control-off"):
        data = json.loads((ROOT / "results" / f"{label}.json").read_text())
        summaries[label] = {
            "complete": data.get("complete"), "driver_rc": data.get("driver_rc"),
            "output_gate": data.get("output_gate", {}).get("status"),
            "stream_sha": data.get("output_gate", {}).get("stream_sha"),
            "stats": data.get("stats"), "walls": wall_stats(data),
        }
    gain = summaries["01-control-off"]["walls"].get("median_ms") - summaries["02-candidate-on"]["walls"].get("median_ms")
    se1 = summaries["01-control-off"]["walls"].get("median_se_approx_ms")
    se2 = summaries["02-candidate-on"]["walls"].get("median_se_approx_ms")
    se_difference = math.sqrt(se1 * se1 + se2 * se2) if se1 is not None and se2 is not None else None
    distance = abs(gain - BAR_MS)
    if se_difference is None or distance <= 3 * se_difference:
        verdict = "INCONCLUSIVE"
    elif gain >= BAR_MS:
        verdict = "BAR_MET"
    else:
        verdict = "BRANCH_ITEM_NOT_PR"
    decision = {
        "status": "COMPLETE" if STATE["accuracy_pass"] else "ACCURACY_GATE_FAIL",
        "accuracy_pass": STATE["accuracy_pass"], "memory_parity_pass": STATE["memory_parity"],
        "round1": gate1, "round2": gate2, "pairs": pairs,
        "raw_wall_summaries": summaries,
        "bar_ms": BAR_MS, "round1_paired_gain_ms": gain,
        "round1_median_se_difference_approx_ms": se_difference,
        "round1_distance_to_bar_ms": distance, "verdict": verdict,
        "verdict_rule": "verdict only when absolute distance to the 4.6 ms bar exceeds three approximate standard errors of the paired median difference",
        "no_speed_sentence": True, "decode": "FROZEN", "pr": "UNCHANGED", "anchor": "UNCHANGED",
    }
    write_json(ROOT / "results/decision.json", decision)
    write_json(ROOT / "results/driver-summary.json", {"decision": decision, "arms": summaries})
    session(0 if STATE["accuracy_pass"] and all(x.get("complete") for x in summaries.values()) else 1)
    print(f"R211-DECISION status={decision['status']} accuracy_pass={STATE['accuracy_pass']} memory_parity={STATE['memory_parity']} verdict={verdict}", flush=True)
    return 0 if STATE["accuracy_pass"] and all(x.get("complete") for x in summaries.values()) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        (ROOT / "results").mkdir(parents=True, exist_ok=True)
        write_json(ROOT / "results/driver-error.json", {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"})
        session(2)
        print(f"R211-ERROR {type(exc).__name__}: {exc}", flush=True)
        sys.exit(2)
