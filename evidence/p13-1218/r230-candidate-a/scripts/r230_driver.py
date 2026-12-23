#!/usr/bin/env python3
"""R230 paired unprofiled wall ruler with strict completeness and memory prints."""

import hashlib
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

AHOME = Path(os.environ.get("AHOME", "/home/" + "and" + "ryo"))
REPO = Path(os.environ.get("R230_REPO", "/var/tmp/r230-lane"))
ROOT = Path(os.environ.get("R230_RUN_ROOT", "/var/tmp/r230-runs"))
CONTROL_REPO = Path(os.environ.get("R230_CONTROL_REPO", str(AHOME / "r72-pr-control-20261222")))
CONTROL_PYROOT = Path(os.environ.get("R230_CONTROL_PYROOT", str(AHOME / "r72-pr-target-20261221")))
PY = AHOME / ".venvs/mlx-rocm-p13/bin/python"
PROBE = REPO / "evidence/p13-1218/r87-attempt1/r70_probe.py"
MODEL = AHOME / "models/Phi-4-mini-instruct-q8full"
REF = Path("/var/tmp/r184a-lane/evidence/p13-1218/r179-20261222/reference/graded-phi4-unprofiled.json")
CONTROL_LIB = CONTROL_PYROOT / "mlx/lib/libmlx.so"
CANDIDATE_LIB = REPO / "python/mlx/lib/libmlx.so"
CONTROL_WHEEL = "637ff91e27b1ed966bec41335bd6e674"
CONTROL_HEAD = "ff7bb2589018cc079e375d65d5d44e89dc19fffc"
WHEEL = os.environ.get("R230_WHEEL_MD5", "")
HEAD = os.environ.get("R230_SOURCE_HEAD", "")
BUILD_HEAD = os.environ.get("R230_BUILD_HEAD", HEAD)
EXPECTED_TOKENS = [976, 88835, 540, 52186, 382, 261, 9800, 3675]
EXPECTED_STREAM = "adc48af7fc0a03dc"
EXPECTED_LOGITS = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
CARD_LIMIT_S = 120.0
START = time.monotonic()


def log(message):
    print(message, flush=True)


def remaining():
    return max(0.0, CARD_LIMIT_S - (time.monotonic() - START))


def md5_file(path):
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def result_digest(data):
    canonical = {key: value for key, value in data.items() if key != "result_sha256"}
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def flag_value(lines, data):
    if data.get("flag_value_actual") is not None:
        return data["flag_value_actual"]
    for line in lines:
        if "R70-FLAG " in line:
            try:
                return json.loads(line.split("R70-FLAG ", 1)[1]).get("value", "ABSENT")
            except json.JSONDecodeError:
                pass
    return "ABSENT"


def printed_reps(text):
    result = []
    for line in text.splitlines():
        if not line.startswith("R70-REP "):
            continue
        try:
            result.append(json.loads(line.split("R70-REP ", 1)[1]))
        except json.JSONDecodeError:
            continue
    return result


def memory_summary(records, expected_reps):
    fields = (
        "rep", "cache_peak", "evictions", "non_cache_active_bytes", "effective_cap",
        "active_after_bytes", "allocator_cache_after_bytes", "resident_bytes",
        "card_total_bytes", "wall_ms", "error",
    )
    per_rep = [{key: record.get(key) for key in fields} for record in records]
    caps = [record.get("effective_cap") for record in records if isinstance(record.get("effective_cap"), int)]
    card = [record.get("card_total_bytes") for record in records if isinstance(record.get("card_total_bytes"), int)]
    required = ("rep", "cache_peak", "evictions", "non_cache_active_bytes", "effective_cap", "card_total_bytes")
    return {
        "cap_stated": bool(caps),
        "effective_cap_bytes": caps[0] if caps else None,
        "card_total_bytes": card[0] if card else None,
        "expected_reps": expected_reps,
        "reps_printed": len(records),
        "all_reps_present": len(records) == expected_reps,
        "memory_fields_present": len(records) == expected_reps and all(all(key in record for key in required) for record in records),
        "per_rep": per_rep,
    }


def invoke(label, arm, round_number, reps=5):
    if remaining() <= 0:
        raise RuntimeError("CARD_HARD_STOP")
    candidate = arm == "candidate"
    repo = REPO if candidate else CONTROL_REPO
    pyroot = REPO / "python" if candidate else CONTROL_PYROOT
    wheel = WHEEL if candidate else CONTROL_WHEEL
    build_head = BUILD_HEAD if candidate else CONTROL_HEAD
    repo_head = HEAD if candidate else CONTROL_HEAD
    lib = CANDIDATE_LIB if candidate else CONTROL_LIB
    out = ROOT / label
    log_path = ROOT / f"{label}.log"
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("MLX_ROCM_") or key.startswith("MLX_HIPBLASLT_"):
            env.pop(key, None)
    for key in ("FA_PROFILE", "R216_INSTRUMENT", "MLX_COUNT_COPIES"):
        env.pop(key, None)
    env.update({
        "HOME": str(AHOME), "TMPDIR": "/var/tmp", "XDG_CACHE_HOME": "/var/tmp/cache",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "ROCR_VISIBLE_DEVICES": "0",
        "PYTHONPATH": f"{pyroot}:{AHOME}/.venvs/mlx-rocm-p13/lib/python3.14/site-packages",
        "R70_REPO": str(repo), "R70_EXPECTED_SO_MD5": wheel,
        "R70_BINARY_SOURCE": f"R230_{label}", "R70_REPS": str(reps), "R70_OUTPUT_GATE": "1",
        "R70_REQUIRE_RESIDENCY": "0", "MLX_ROCM_QMM_PATH_TRACE": "1",
        "MLX_ROCM_LAYOUT_FUSED_STAGING": "1",
    })
    command = [str(PY), str(PROBE), "phi4-mini", str(MODEL), str(out), "unprofiled"]
    log(f"[r230-start] label={label} arm={arm} round={round_number} reps={reps} profile=0 timeout_s={remaining():.3f} wheel_md5={wheel}")
    started = time.monotonic()
    with log_path.open("w") as handle:
        try:
            result = subprocess.run(command, cwd=repo, env=env, stdout=handle, stderr=subprocess.STDOUT, timeout=remaining())
            rc = result.returncode
        except subprocess.TimeoutExpired:
            rc = 124
    elapsed = time.monotonic() - started
    result_path = out / "phi4-mini-unprofiled.json"
    try:
        data = json.loads(result_path.read_text()) if result_path.exists() else {"complete": False, "reps": []}
    except (OSError, json.JSONDecodeError):
        data = {"complete": False, "reps": [], "parse_error": "RESULT_JSON_UNREADABLE"}
    gate = data.get("output_gate", {})
    text = log_path.read_text(errors="replace")
    layout_lines = [line for line in text.splitlines() if "[wmma-layout]" in line]
    flag_lines = [line for line in text.splitlines() if "R70-FLAG" in line]
    printed = printed_reps(text)
    memory = memory_summary(printed, reps)
    reps_data = data.get("reps", [])
    complete_arm = bool(
        rc == 0 and data.get("complete") is True and data.get("valid") is True
        and len(reps_data) == reps and not any("error" in record for record in reps_data)
        and memory["all_reps_present"] and memory["memory_fields_present"]
    )
    median_ms = data.get("steady", {}).get("median_ms") if complete_arm else "NOT_RUN"
    if median_ms is None:
        median_ms = "NOT_RUN"
    data.update({
        "label": label, "arm": arm, "candidate": int(candidate), "round": round_number,
        "wheel_md5": wheel, "source_head": build_head, "repo_head": repo_head, "library_md5": md5_file(lib),
        "driver_rc": rc, "rc": rc, "elapsed_s": elapsed, "run_form": data.get("job_form"),
        "generated_token_ids": gate.get("generated_token_ids"), "stream_sha": gate.get("stream_sha"),
        "logits_sha256": gate.get("logits_sha256"), "median_ms": median_ms,
        "complete_arm": complete_arm, "memory": memory,
        "flag_value_actual": flag_value(flag_lines, data), "layout_lines": layout_lines,
        "flag_lines": flag_lines, "trace_files": [],
        "attention_class": {"status": "NOT_RUN", "reason": "unprofiled"},
        "dequant_route": "[qmm-path] PREFILL-SELECT" in text and "-> DEQUANT" in text,
    })
    data["result_sha256"] = result_digest(data)
    result_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    record = {key: data.get(key) for key in (
        "label", "arm", "candidate", "round", "rc", "elapsed_s", "complete", "complete_arm", "valid",
        "run_form", "generated_token_ids", "stream_sha", "logits_sha256", "median_ms", "wheel_md5", "source_head", "repo_head",
        "library_md5", "result_sha256", "flag_value_actual", "layout_lines", "flag_lines", "trace_files",
        "attention_class", "dequant_route", "memory")}
    log(f"[r230-memory] {json.dumps({'label': label, 'memory': memory}, sort_keys=True)}")
    log(f"[r230-run] {json.dumps(record, sort_keys=True)}")
    return record


def clean(record):
    return (record["run_form"] == "identity_run_gen_tokens_1" and
            record["generated_token_ids"] == EXPECTED_TOKENS and
            record["stream_sha"] == EXPECTED_STREAM and
            record["logits_sha256"] == EXPECTED_LOGITS)


def layout_int(lines, key):
    for line in lines:
        for token in line.split():
            if token.startswith(key + "="):
                try:
                    return int(token.split("=", 1)[1])
                except ValueError:
                    return None
    return None


def presence(record):
    share = layout_int(record["layout_lines"], "local_shared_bytes")
    checks = {
        "local_share_19712": share == 19712,
        "share_at_or_below_32768": share is not None and share <= 32768,
        "q_in_reg_1": any("q_in_reg=1" in line for line in record["layout_lines"]),
        "block_size_128": any("block_size=128" in line for line in record["layout_lines"]),
        "declared_bound_256": any("declared_bound=256" in line for line in record["layout_lines"]),
        "occupancy_gain_0": any("occupancy_gain=0" in line for line in record["layout_lines"]),
        "flag_actual_1": record["flag_value_actual"] == "1" and any('"value": "1"' in line for line in record["flag_lines"]),
    }
    if not all(checks.values()):
        raise RuntimeError("PRESENCE " + json.dumps(checks, sort_keys=True))
    return checks


def reconcile(record):
    reference = json.loads(REF.read_text())["output_gate"]
    checks = {
        "run_form": record["run_form"] == "identity_run_gen_tokens_1",
        "wheel": record["wheel_md5"] == WHEEL and record["library_md5"] == WHEEL,
        "source": record["source_head"] == BUILD_HEAD and record["repo_head"] == HEAD,
        "token_stream": record["generated_token_ids"] == reference.get("generated_token_ids") and record["stream_sha"] == reference.get("stream_sha"),
        "logits": record["logits_sha256"] == reference.get("logits_sha256"),
    }
    if not all(checks.values()):
        raise RuntimeError("RECONCILIATION " + json.dumps(checks, sort_keys=True))


def board_action(saving):
    if saving >= 6.6:
        return "GRADED_SEVEN_FACE_RERUN"
    if saving >= 4.6:
        return "REAL_BUT_SHORT_STACKED_WITH_ACCURACY_TRADE"
    return "NO_MEASURABLE_CHANGE_STRUCTURAL_SEARCH_END"


def main():
    if ROOT.exists():
        raise RuntimeError(f"prior output present: {ROOT}")
    if not WHEEL or not HEAD:
        raise RuntimeError("R230_WHEEL_MD5 and R230_SOURCE_HEAD are required")
    for path in (PY, PROBE, MODEL, REF, CONTROL_LIB, CANDIDATE_LIB):
        if not path.exists():
            raise RuntimeError(f"missing={path}")
    if md5_file(CONTROL_LIB) != CONTROL_WHEEL or md5_file(CANDIDATE_LIB) != WHEEL:
        raise RuntimeError("WHEEL_MISMATCH")
    for repo, expected in ((REPO, HEAD), (CONTROL_REPO, CONTROL_HEAD)):
        actual = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        if actual != expected or subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip():
            raise RuntimeError(f"SOURCE_STATE_MISMATCH repo={repo} actual={actual}")
    ROOT.mkdir(parents=True)
    lock = (AHOME / "gpu.lock.1").open("a")
    try:
        import fcntl
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("GPU_LOCK")
        lock.write("r230-candidate-a-gates\n")
        lock.flush()
        runs, rounds = [], []
        try:
            screen = invoke("presence-reconcile", "candidate", None, reps=1)
            runs.append(screen)
            if not screen["complete_arm"]:
                raise RuntimeError(f"RUN_INCOMPLETE label=presence-reconcile rc={screen['rc']} median=NOT_RUN")
            if not clean(screen):
                raise RuntimeError("OUTPUT_MOVE label=presence-reconcile")
            presence(screen)
            reconcile(screen)
            for round_number, specs in ((1, (("r1-control", "control"), ("r1-candidate", "candidate"))),
                                        (2, (("r2-candidate", "candidate"), ("r2-control", "control"))),
                                        (3, (("r3-control", "control"), ("r3-candidate", "candidate"))),
                                        (4, (("r4-candidate", "candidate"), ("r4-control", "control")))):
                pair = []
                for label, arm in specs:
                    record = invoke(label, arm, round_number, reps=5)
                    runs.append(record)
                    if not record["complete_arm"]:
                        raise RuntimeError(f"RUN_INCOMPLETE label={label} rc={record['rc']} median=NOT_RUN memory={json.dumps(record['memory'], sort_keys=True)}")
                    if not clean(record):
                        raise RuntimeError(f"OUTPUT_MOVE label={label}")
                    if arm == "candidate":
                        presence(record)
                        reconcile(record)
                    pair.append(record)
                control = next(item for item in pair if item["arm"] == "control")
                candidate = next(item for item in pair if item["arm"] == "candidate")
                saving = control["median_ms"] - candidate["median_ms"]
                rounds.append({"round": round_number, "control": control, "candidate": candidate, "paired_wall_saving_ms": saving})
                log(f"[r230-round] {json.dumps(rounds[-1], sort_keys=True)}")
            savings = [item["paired_wall_saving_ms"] for item in rounds]
            saving = statistics.median(savings)
            spread = max(savings) - min(savings)
            action = board_action(saving)
            result = {
                "status": "COMPLETE", "error": None,
                "instrument": "OFF", "runs": runs, "rounds": rounds,
                "paired_wall_saving_ms_per_pass": saving,
                "median_paired_saving_ms_per_pass": saving,
                "round_spread_ms": spread, "round_savings_ms": savings,
                "wall_saving_method": "median of four rotated per-round control-median minus candidate-median differences; round spread=max-min; instrument OFF; five reps required per arm",
                "control_median_ms_per_pass": statistics.median(item["control"]["median_ms"] for item in rounds),
                "candidate_median_ms_per_pass": statistics.median(item["candidate"]["median_ms"] for item in rounds),
                "board_action": action, "next": action,
                "attention_class": {"status": "NOT_RUN", "reason": "unprofiled; class attribution suspended per RULING 4341"},
                "class_attribution": "SUSPENDED", "denominator_label": "HARNESS_POPULATION_NOT_GRADED_BOARD",
                "graded_percentage": "NOT_RUN", "speed_claim": "PAIRED_HARNESS_WALL",
                "wall_status": "COMPLETE", "elapsed_s": time.monotonic() - START, "card_limit_s": CARD_LIMIT_S,
                "decode": "FROZEN", "pr": "UNCHANGED", "anchor": "UNCHANGED", "vllm": "UNTOUCHED",
            }
            (ROOT / "analysis.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
            log(f"[r230-result] {json.dumps({key: result[key] for key in ('status', 'median_paired_saving_ms_per_pass', 'round_spread_ms', 'board_action', 'elapsed_s')}, sort_keys=True)}")
            return 0
        except Exception as exc:
            wall_status = "COMPLETE" if len(rounds) == 4 else "PARTIAL" if rounds else "NOT_RUN"
            result = {
                "status": "GATE_FAIL", "error": str(exc), "runs": runs, "rounds": rounds,
                "wall_status": wall_status, "paired_wall_saving_ms_per_pass": "NOT_RUN",
                "median_paired_saving_ms_per_pass": "NOT_RUN", "round_spread_ms": "NOT_RUN",
                "round_savings_ms": "NOT_RUN", "board_action": "NOT_RUN", "next": "RULING_REQUIRED",
                "attention_class": {"status": "NOT_RUN", "reason": "unprofiled; class attribution suspended per RULING 4341"},
                "class_attribution": "SUSPENDED", "denominator_label": "HARNESS_POPULATION_NOT_GRADED_BOARD",
                "graded_percentage": "NOT_RUN", "speed_claim": "NONE", "elapsed_s": time.monotonic() - START,
                "card_limit_s": CARD_LIMIT_S, "decode": "FROZEN", "pr": "UNCHANGED", "anchor": "UNCHANGED", "vllm": "UNTOUCHED",
            }
            (ROOT / "analysis.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
            log(f"[r230-gate-fail] {json.dumps(result, sort_keys=True)}")
            return 1
    finally:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
