#!/usr/bin/env python3
"""R226 rebuild gates: reconciliation, identity, shape rows, then timed walls."""

import hashlib
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

AHOME = Path(os.environ.get("AHOME", "/home/" + "and" + "ryo"))
REPO = Path(os.environ.get("R226_REPO", "/var/tmp/r226-lane"))
ROOT = Path(os.environ.get("R226_RUN_ROOT", "/var/tmp/r226-runs"))
PY = AHOME / ".venvs/mlx-rocm-p13/bin/python"
PROBE = REPO / "evidence/p13-1218/r87-attempt1/r70_probe.py"
MODEL = AHOME / "models/Phi-4-mini-instruct-q8full"
REF = Path("/var/tmp/r184a-lane/evidence/p13-1218/r179-20261222/reference/graded-phi4-unprofiled.json")
LIB = Path(os.environ.get("R226_LIBRARY", str(REPO / "python/mlx/lib/libmlx.so")))
WHEEL = os.environ.get("R226_WHEEL_MD5", "")
HEAD = os.environ.get("R226_SOURCE_HEAD", "")
EXPECTED_TOKENS = [976, 88835, 540, 52186, 382, 261, 9800, 3675]
EXPECTED_STREAM = "adc48af7fc0a03dc"
EXPECTED_LOGITS = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
ROW_SHAPES = ["[1,8,977,128]", "[1,24,977,128]", "[1,977,24,128]", "[1,8,978,128]", "[1,24,978,128]", "[1,978,24,128]"]
TARGET_ROW = "[1,8,977,128]"
MIN_TARGET_FALL = 32
CARD_LIMIT_S = 150.0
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


def histogram_general(log_path):
    import re
    match = re.search(r"=== MLX_COUNT_COPIES: (\d+) general copies", log_path.read_text(errors="replace"))
    return int(match.group(1)) if match else None


def shape_counts(log_path):
    import re
    counts = {shape: {"G": 0, "GG": 0, "total": 0} for shape in ROW_SHAPES}
    pattern = re.compile(r"^\s*(\d+)\s+(GG|G)\s+(\[[0-9,]+\])\s*$")
    for line in log_path.read_text(errors="replace").splitlines():
        match = pattern.match(line)
        if not match or match.group(3) not in counts:
            continue
        count, kind, shape = int(match.group(1)), match.group(2), match.group(3)
        counts[shape][kind] += count
        counts[shape]["total"] += count
    return counts


def result_digest(data):
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def invoke(label, candidate, instrument, reps, round_number=None):
    if remaining() <= 0:
        raise RuntimeError("CARD_HARD_STOP")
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
        "PYTHONPATH": f"{REPO}/python:{AHOME}/.venvs/mlx-rocm-p13/lib/python3.14/site-packages",
        "R70_REPO": str(REPO), "R70_EXPECTED_SO_MD5": WHEEL,
        "R70_BINARY_SOURCE": f"R226_{label}", "R70_REPS": str(reps), "R70_OUTPUT_GATE": "1",
        "MLX_ROCM_QMM_PATH_TRACE": "1",
    })
    if candidate:
        env["MLX_ROCM_LAYOUT_FUSED_STAGING"] = "1"
    if instrument:
        env["MLX_COUNT_COPIES"] = "1"
    command = [str(PY), str(PROBE), "phi4-mini", str(MODEL), str(out), "unprofiled"]
    log(f"[r226-start] label={label} candidate={int(candidate)} instrument={int(instrument)} reps={reps} timeout_s={remaining():.3f}")
    started = time.monotonic()
    with log_path.open("w") as handle:
        try:
            result = subprocess.run(command, cwd=REPO, env=env, stdout=handle, stderr=subprocess.STDOUT, timeout=remaining())
            rc = result.returncode
        except subprocess.TimeoutExpired:
            rc = 124
    elapsed = time.monotonic() - started
    result_path = out / "phi4-mini-unprofiled.json"
    data = json.loads(result_path.read_text()) if result_path.exists() else {"complete": False}
    gate = data.get("output_gate", {})
    text = log_path.read_text(errors="replace")
    median_ms = data.get("steady", {}).get("median_ms")
    if median_ms is None:
        median_ms = "NOT_RUN"
    data.update({
        "label": label, "candidate": int(candidate), "instrument": int(instrument),
        "round": round_number, "wheel_md5": WHEEL, "source_head": HEAD,
        "library_md5": md5_file(LIB), "driver_rc": rc, "rc": rc, "elapsed_s": elapsed,
        "run_form": data.get("job_form"), "histogram_general_copies": histogram_general(log_path),
        "shape_rows": shape_counts(log_path),
        "generated_token_ids": gate.get("generated_token_ids"), "stream_sha": gate.get("stream_sha"),
        "logits_sha256": gate.get("logits_sha256"),
        "median_ms": median_ms,
        "dequant_route": "[qmm-path] PREFILL-SELECT" in text and "-> DEQUANT" in text,
    })
    data["result_sha256"] = result_digest(data)
    result_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    record = {key: data.get(key) for key in (
        "label", "candidate", "instrument", "round", "rc", "elapsed_s", "complete", "run_form",
        "generated_token_ids", "stream_sha", "logits_sha256", "median_ms", "wheel_md5", "source_head",
        "library_md5", "result_sha256", "histogram_general_copies", "shape_rows", "dequant_route")}
    log(f"[r226-run] {json.dumps(record, sort_keys=True)}")
    if rc != 0 or not data.get("complete"):
        raise RuntimeError(f"RUN_INCOMPLETE label={label} rc={rc}")
    return record


def clean(record):
    return (record["run_form"] == "identity_run_gen_tokens_1" and
            record["generated_token_ids"] == EXPECTED_TOKENS and
            record["stream_sha"] == EXPECTED_STREAM and
            record["logits_sha256"] == EXPECTED_LOGITS)


def reconcile(record):
    reference = json.loads(REF.read_text())["output_gate"]
    checks = {
        "run_form": record["run_form"] == "identity_run_gen_tokens_1",
        "wheel": record["wheel_md5"] == WHEEL and record["library_md5"] == WHEEL,
        "source": record["source_head"] == HEAD,
        "token_stream": record["generated_token_ids"] == reference.get("generated_token_ids") and record["stream_sha"] == reference.get("stream_sha"),
        "logits": record["logits_sha256"] == reference.get("logits_sha256"),
    }
    if not all(checks.values()):
        raise RuntimeError("RECONCILIATION " + json.dumps(checks, sort_keys=True))


def shape_gate(before, after):
    rows = {}
    for shape in ROW_SHAPES:
        b = before["shape_rows"][shape]["total"]
        a = after["shape_rows"][shape]["total"]
        rows[shape] = {"before": b, "after": a, "fall": b - a}
    target_fall = rows[TARGET_ROW]["fall"]
    report = {"rows": rows, "target_row": TARGET_ROW, "min_target_fall": MIN_TARGET_FALL,
              "target_fall": target_fall, "no_row_falls": not any(item["fall"] > 0 for item in rows.values())}
    if report["no_row_falls"]:
        raise RuntimeError("BUILT_NEGATIVE " + json.dumps(report, sort_keys=True))
    if target_fall < MIN_TARGET_FALL:
        raise RuntimeError("SHAPE_ROW_FALL " + json.dumps(report, sort_keys=True))
    return report


def main():
    if ROOT.exists():
        raise RuntimeError(f"prior output present: {ROOT}")
    if not WHEEL or not HEAD:
        raise RuntimeError("R226_WHEEL_MD5 and R226_SOURCE_HEAD are required")
    for path in (PY, PROBE, MODEL, LIB, REF):
        if not path.exists():
            raise RuntimeError(f"missing={path}")
    ROOT.mkdir(parents=True)
    lock = (AHOME / "gpu.lock.1").open("a")
    try:
        import fcntl
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("GPU_LOCK")
        lock.write("r226-rebuild-gates\n")
        lock.flush()
        runs, rounds = [], []
        try:
            screen = invoke("screen-candidate", True, True, 1)
            runs.append(screen)
            reconcile(screen)
            if not clean(screen):
                raise RuntimeError("IDENTITY screen-candidate")
            before = invoke("shape-control", False, True, 1)
            runs.append(before)
            if not clean(before):
                raise RuntimeError("CONTROL_IDENTITY shape-control")
            shape_report = shape_gate(before, screen)
            log(f"[r226-shape] {json.dumps(shape_report, sort_keys=True)}")
            for round_number, specs in ((1, (("r1-control", False), ("r1-candidate", True))),
                                        (2, (("r2-candidate", True), ("r2-control", False)))):
                pair = [invoke(label, candidate, False, 5, round_number) for label, candidate in specs]
                for record in pair:
                    runs.append(record)
                    if not clean(record):
                        raise RuntimeError(f"OUTPUT_MOVE label={record['label']}")
                control = next(item for item in pair if not item["candidate"])
                candidate = next(item for item in pair if item["candidate"])
                saving = control["median_ms"] - candidate["median_ms"]
                rounds.append({"round": round_number, "control": control, "candidate": candidate,
                               "paired_saving_ms": saving})
                log(f"[r226-round] {json.dumps(rounds[-1], sort_keys=True)}")
            savings = [item["paired_saving_ms"] for item in rounds]
            median_saving = statistics.median(savings)
            if median_saving >= 4.6:
                board = "GRADED_SEVEN_FACE_RERUN"
            elif median_saving >= 2.5:
                board = "REAL_BUT_SHORT_STACKED_WITH_ACCURACY_TRADE"
            else:
                board = "BRANCH_ITEM"
            result = {"status": "COMPLETE", "instrument": "OFF", "runs": runs, "rounds": rounds,
                      "wall_status": "COMPLETE", "shape_rows": shape_report, "paired_saving_median_ms": median_saving,
                      "paired_saving_spread_ms": max(savings) - min(savings), "board_action": board,
                      "elapsed_s": time.monotonic() - START, "card_limit_s": CARD_LIMIT_S,
                      "decode": "FROZEN", "pr": "UNCHANGED", "anchor": "UNCHANGED", "vllm": "UNTOUCHED"}
            (ROOT / "analysis.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
            log(f"[r226-result] {json.dumps({k: result[k] for k in ('status', 'paired_saving_median_ms', 'board_action', 'elapsed_s')}, sort_keys=True)}")
            return 0
        except Exception as exc:
            result = {"status": "GATE_FAIL", "error": str(exc), "runs": runs,
                      "rounds": rounds if rounds else "NOT_RUN",
                      "wall_status": "COMPLETE" if rounds else "NOT_RUN",
                      "elapsed_s": time.monotonic() - START, "card_limit_s": CARD_LIMIT_S}
            (ROOT / "analysis.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
            log(f"[r226-gate-fail] {json.dumps(result, sort_keys=True)}")
            return 1
    finally:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
