#!/usr/bin/env python3
"""R258 rotated environment, state-uniform, and fixed-cap driver."""

import fcntl
import hashlib
import importlib.util
import json
import os
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "r255_r242_base", SCRIPT_DIR / "r242_driver.py"
)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
answer_spec = importlib.util.spec_from_file_location(
    "r255_answer_check", SCRIPT_DIR / "answer_check.py"
)
answer = importlib.util.module_from_spec(answer_spec)
answer_spec.loader.exec_module(answer)


def s3_counter_gate(label, repetitions, steady_required):
    if label != "R257-MAX":
        return None
    steady = [
        item
        for item in repetitions
        if not item.get("cold") and isinstance(item.get("hits"), (int, float))
    ]
    return len(steady) == steady_required and all(
        item.get("hits") == 0
        and item.get("cap") == 1
        and item.get("resident_entries") == 0
        for item in steady
    )


def _guarded_log(message):
    if r.SESSION_LOG is not None:
        with r.SESSION_LOG.open("a") as handle:
            handle.write(message + "\n")
            handle.flush()
    try:
        print(message, flush=True)
    except BrokenPipeError:
        pass


r.log = _guarded_log

WINDOW_A_DRIVER_MD5 = "dd9dcfb33da2542c94ed3aa0ff0ef565"
RECORD_PROBE_REL = "scripts/r263v3_probe.py"
CANDIDATE_WHEEL = "2c9dfd4e5611b5defd39e3d745d4c95d"
CANDIDATE_REPO = Path("/var/tmp/r230-lane")
CANDIDATE_PYROOT = CANDIDATE_REPO / "python"
CANDIDATE_HEAD = "17b7e4953e37187595d783d51704f4fb879998e1"
SCRATCH_REPO = Path("/var/tmp/r255-scratch-lane")
SCRATCH_PYROOT = SCRATCH_REPO / "python"
SCRATCH_HEAD = "8bac277c222991fa1e2e129857ba4425910c5013"
SCRATCH_SESSION = Path("/var/tmp/r255-scratch-session.env")
LOCK_PATH = Path("/var/tmp/gpu.lock.1")
CACHE_ROOT = Path("/var/tmp/r255-cache")
REFERENCE_CWD = Path("/var/tmp/r255-reference-cwd")
XDG_CACHE = Path("/var/tmp/r255-xdg-cache")
HF_HOME = Path("/var/tmp/r255-hf-home")
HF_HUB_CACHE = Path("/var/tmp/r255-hf-cache")
BRACKET_MISSING = False
for path in (CACHE_ROOT, REFERENCE_CWD, XDG_CACHE, HF_HOME, HF_HUB_CACHE):
    path.mkdir(parents=True, exist_ok=True)

r.ROOT = Path(os.environ.get("R255_RUN_ROOT", "/var/tmp/r258-runs"))
r.PROBE = Path(os.environ.get("R255_PROBE", str(SCRIPT_DIR / "r115_probe.py")))
r.REFERENCE_CWD = str(REFERENCE_CWD)
r.BANKED_FILE = Path(
    os.environ.get("R255_BANKED_FILE", str(SCRIPT_DIR.parent / "banked-board.json"))
)
r.CAP_S = float(os.environ.get("R255_CAP_S", "300"))
r.PHASE_CAP_S = float(os.environ.get("R255_PHASE_CAP_S", "90"))
PHASE_CAP_CONFIG = r.PHASE_CAP_S
REFERENCE_FACE_MS = 101.778522
FIRST_REP_LEVEL_MS = 121.8757
BANKED_GRADED_MEDIAN_MS = 127.716699
BANKED_GRADED_SEM_MS = 0.067829
PLATEAU_BAND_MS = (127.5, 130.2)
r.REFERENCE_FACE_MS = REFERENCE_FACE_MS
r.PORT = int(os.environ.get("R255_PORT", "59999"))

base_control_env = r.control_env
INHERITED_ENV = base_control_env()
ENV_DIFF_BY_LABEL = {}
CARD_SLEEP_S = 0.0
RESUME_FROM = (
    Path(os.environ["R263V3_RESUME_FROM"]).resolve()
    if os.environ.get("R263V3_RESUME_FROM")
    else None
)


def _is_fixed_cap(label):
    return label.startswith(("R258B-FIXED", "R259B-FIXED"))


def _is_r258b_baseline(label):
    return label.startswith(("R258B-BASELINE", "R259B-BASELINE"))


def _is_r259_max(label):
    return label.startswith("R259-MAX")


def our_env(label, arm, reps):
    env = base_control_env()
    env.update(
        {
            "R70_REPO": str(r.CONTROL_REPO),
            "R70_EXPECTED_SO_MD5": r.CONTROL_WHEEL,
            "R70_BINARY_SOURCE": "R258_" + label,
            "R70_REPS": str(reps),
            "R70_OUTPUT_GATE": "1",
            "R70_REQUIRE_RESIDENCY": "0",
            "MLX_ROCM_QMM_PATH_TRACE": "1",
            "MLX_ROCM_LAYOUT_FUSED_STAGING": "1",
            "R40R_PROBE_PATH": str(r.PROBE),
            "R115_TIMER_ARM": "1",
            "R89_PYROOT": str(
                r.AHOME / ".venvs/mlx-rocm-p13/lib/python3.14/site-packages"
            ),
            "R255_LABEL": label,
            "R255_ARM": arm,
            "R255_REGION": "A",
            "R263V3_RECORD_REPO": os.environ.get("R263V3_RECORD_REPO", ""),
            "R263V3_RECORD_HEAD": os.environ.get("R263V3_RECORD_HEAD", ""),
            "R263V3_RECORD_PROBE_REL": RECORD_PROBE_REL,
        }
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPYCACHEPREFIX"] = str(r.ROOT / "pycache-disabled")
    if os.environ.get("R263V3_MODE") == "1":
        if "-OFF-" in label:
            env["MLX_ROCM_PREFILL_CACHE_RELEASE"] = "0"
        else:
            env.pop("MLX_ROCM_PREFILL_CACHE_RELEASE", None)
    cap = 6272581632 if _is_fixed_cap(label) else (1 if _is_r259_max(label) else None)
    if cap is not None:
        env["R257_RESIDENCY_KNOB"] = f"MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES={cap}"
        env["MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES"] = str(cap)
    else:
        env.pop("R257_RESIDENCY_KNOB", None)
        env.pop("MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES", None)
    if label.startswith("D") and label.endswith("-OFF"):
        for key in ("LLAMA_CACHE", "HF_HOME", "HF_HUB_CACHE"):
            env.pop(key, None)
        env["XDG_CACHE_HOME"] = "/var/tmp/cache"
    else:
        env.update(
            {
                "LLAMA_CACHE": str(CACHE_ROOT),
                "XDG_CACHE_HOME": str(XDG_CACHE),
                "HF_HOME": str(HF_HOME),
                "HF_HUB_CACHE": str(HF_HUB_CACHE),
            }
        )
    keys = (
        "TMPDIR",
        "XDG_CACHE_HOME",
        "HF_HOME",
        "LLAMA_CACHE",
        "PYTHONPATH",
        "R257_RESIDENCY_KNOB",
        "MLX_ROCM_QMM_DEQUANT_CACHE_SIZE",
        "MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES",
        "MLX_ROCM_QMM_SCRATCH_MODE",
        "MLX_ROCM_PREFILL_CACHE_RELEASE",
    )
    diff = {
        key: {"inherited": INHERITED_ENV.get(key), "resolved": env.get(key)}
        for key in keys
    }
    ENV_DIFF_BY_LABEL[label] = diff
    redirect = "OFF" if label.startswith("D") and label.endswith("-OFF") else "ON"
    mechanism = {
        "redirect": redirect,
        "R257_RESIDENCY_KNOB": env.get("R257_RESIDENCY_KNOB", "NONE"),
    }
    mechanism.update(
        {
            key: env.get(key)
            for key in (
                "MLX_ROCM_QMM_DEQUANT_CACHE_SIZE",
                "MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES",
                "MLX_ROCM_QMM_SCRATCH_MODE",
            )
            if key in env
        }
    )
    r.log(
        f"R255-ENV-DIFF phase={label} redirect={redirect} wheel_md5={r.CONTROL_WHEEL} repo_head={r.CONTROL_HEAD} mechanism={json.dumps(mechanism, sort_keys=True)} diff={json.dumps(diff, sort_keys=True)}"
    )
    return env


r.our_env = our_env


def poll_settled(phase, pre_stop_free):
    previous = None
    equal_samples = 0
    snapshot = None
    for sample in range(1, 51):
        snapshot = r.device_snapshot()
        free = snapshot.get("free_bytes")
        r.log(
            f"R255-VRAM-SAMPLE phase={phase} sample={sample} pre_stop_free={pre_stop_free} free_bytes={free} target_occupants={json.dumps(snapshot.get('target_occupants', []), sort_keys=True)}"
        )
        equal_samples = equal_samples + 1 if previous == free else 0
        previous = free
        if sample >= 10 and equal_samples >= 5:
            break
        if sample < 50:
            time.sleep(0.2)
    settled = sample >= 10 and equal_samples >= 5
    r.log(
        f"R255-VRAM-SETTLED phase={phase} samples={sample} pre_stop_free={pre_stop_free} free_bytes={snapshot.get('free_bytes') if snapshot else None} settled={int(settled)}"
    )
    if not settled:
        raise RuntimeError(f"VRAM_NOT_SETTLED:{phase}")
    return snapshot


r.poll_settled = poll_settled
base_our_phase = r.our_phase


def our_phase_with_witness(label, arm, reps, steady_required):
    with LOCK_PATH.open("a") as handle:
        handle.write(f"r255-phase-{label}\n")
        handle.flush()
    r.log(f"R255-LOCK-APPEND status=SUCCEEDED phase={label} lock={LOCK_PATH}")
    pre = r.guard(label + "-pre-arm")
    r.log(f"R255-PRE-ARM-OCCUPANTS phase={label} {json.dumps(pre, sort_keys=True)}")
    r.poll_settled(label + "-pre-arm", pre.get("free_bytes"))
    return base_our_phase(label, arm, reps, steady_required)


r.our_phase = our_phase_with_witness
base_r255_phase = r.our_phase


def r258_counter_gate(label, repetitions, steady_required):
    if label in {"A1", "A2"}:
        steady = [
            item
            for item in repetitions
            if item.get("rep", 0) >= 3 and isinstance(item.get("hits"), (int, float))
        ]
    elif label in {"B1", "B2"}:
        steady = [
            item
            for item in repetitions
            if not item.get("cold") and isinstance(item.get("hits"), (int, float))
        ]
    else:
        steady = [
            item
            for item in repetitions
            if not item.get("cold") and isinstance(item.get("hits"), (int, float))
        ]
    counter_required = steady_required - 1 if label in {"B1", "B2"} else steady_required
    if label.startswith(("R260-", "R261-", "R262-")):
        return len(steady) == steady_required and all(
            item.get("hits") == 125
            and item.get("evictions") == 0
            and isinstance(item.get("resident_entries"), int)
            and item.get("resident_entries") > 0
            and isinstance(item.get("resident_bytes"), int)
            and item.get("resident_bytes") > 0
            for item in steady
        )
    if _is_fixed_cap(label):
        capped = [
            item for item in repetitions if isinstance(item.get("effective_cap"), int)
        ]
        return (
            len(steady) == steady_required
            and len(capped) == len(repetitions)
            and all(item.get("hits") == 125 for item in steady)
            and all(item.get("effective_cap") == 6272581632 for item in capped)
        )
    if label in {"A1", "A2", "B1", "B2"} or _is_r258b_baseline(label):
        return len(steady) == counter_required and all(
            item.get("hits") == 125 and item.get("evictions") == 0 for item in steady
        )
    if _is_r259_max(label):
        return len(steady) == steady_required and all(
            item.get("hits") == 0
            and item.get("cap") == 1
            and item.get("resident_entries") == 0
            for item in steady
        )
    return None


def our_phase_r255(label, arm, reps, steady_required):
    try:
        result = base_r255_phase(label, arm, reps, steady_required)
    except Exception as exc:
        r.log(
            f"R255-PHASE-DONE phase={label} status=ERROR error={type(exc).__name__}: {exc}"
        )
        raise
    log_path = r.ROOT / f"{label}.log"
    text = log_path.read_text(errors="replace") if log_path.exists() else ""
    for key, pattern in (
        ("r263v3_executed_witness", r"^R263V3-EXECUTED (\{.*\})$"),
        ("r263v3_tracked_witness", r"^R263V3-TRACKED (\{.*\})$"),
        ("r263v3_exit_witness", r"^R263V3-EXIT-WITNESS (\{.*\})$"),
    ):
        match = re.search(pattern, text, re.MULTILINE)
        if match:
            try:
                result[key] = json.loads(match.group(1))
            except json.JSONDecodeError:
                result[key] = {"parse_error": "WITNESS_JSON_UNREADABLE"}
    whole_process = re.search(r"\[qmm-dcache-stats\][^\n]*", text)
    produced = r.ROOT / label / "phi4-mini-unprofiled.json"
    try:
        payload = json.loads(produced.read_text()) if produced.exists() else {}
    except (OSError, json.JSONDecodeError):
        payload = {}
    counter_keys = (
        "cache_peak",
        "effective_cap",
        "hits",
        "inserts",
        "evictions",
        "resident_entries",
        "resident_bytes",
        "non_cache_active_bytes",
        "active_after_bytes",
        "active_before_bytes",
        "allocator_cache_after_bytes",
        "allocator_cache_snapshot_ms",
        "peak_after_bytes",
        "scratch_pool_bytes",
        "scratch_uses",
        "scratch_bytes_peak",
        "cap",
        "card_total_bytes",
        "packed_model_file_bytes",
        "residency_headroom_bytes",
        "residency_headroom_target",
    )
    if os.environ.get("R263V3_MODE") == "1":
        counter_keys += (
            "release_call_count",
            "cache_memory_before_region_bytes",
            "cache_memory_after_region_bytes",
            "cache_release_evidence",
            "stream_sha",
            "generated_token_ids",
        )
    repetitions = []
    for item in payload.get("reps", []) or []:
        phase = item.get("phase_ms") or {}
        wall = item.get("wall_ms")
        fields = ("prompt_build_ms", "first_decode_enqueue_ms", "first_token_sync_ms")
        closure = (
            wall - sum(phase.get(key) for key in fields)
            if isinstance(wall, (int, float))
            and all(isinstance(phase.get(key), (int, float)) for key in fields)
            else None
        )
        record = {
            "rep": item.get("rep"),
            "cold": bool(item.get("cold")),
            "region": "A",
            "wall_ms": wall,
            "closure_residual_ms": closure,
        }
        record.update({key: phase.get(key) for key in fields})
        record.update({key: item.get(key) for key in counter_keys})
        repetitions.append(record)
    if label in {"A1", "A2", "B1", "B2"}:
        if label.startswith("A"):
            steady = [
                item
                for item in repetitions
                if item.get("rep", 0) >= 3
                and isinstance(item.get("closure_residual_ms"), (int, float))
            ]
            result["r258_analysis_window"] = "DISCARD_3_PLUS_12"
        else:
            steady = [
                item
                for item in repetitions
                if not item.get("cold")
                and isinstance(item.get("closure_residual_ms"), (int, float))
            ]
            all_walls = [
                item["wall_ms"]
                for item in repetitions
                if isinstance(item.get("wall_ms"), (int, float))
            ]
            result["r258_all12_walls_ms"] = all_walls
            result["r258_all12_median_ms"] = (
                statistics.median(all_walls) if all_walls else None
            )
            result["r258_analysis_window"] = "NON_COLD_11_WITH_ALL_12_CONTEXT"
        walls = [
            item["wall_ms"]
            for item in steady
            if isinstance(item.get("wall_ms"), (int, float))
        ]
        result["walls_ms"] = walls
        result.update(r.summarize(walls))
    else:
        steady = [
            item
            for item in repetitions
            if not item.get("cold")
            and isinstance(item.get("closure_residual_ms"), (int, float))
        ]
    for item in repetitions:
        if item.get("cold"):
            r.log(
                f"R259-COLD-CLOSURE phase={label} rep={item.get('rep')} closure_residual_ms={item.get('closure_residual_ms')}"
            )
    closure_records = [
        item
        for item in repetitions
        if not item.get("cold")
        and isinstance(item.get("closure_residual_ms"), (int, float))
    ]
    if label in {"A1", "A2"}:
        closure_records = [
            item
            for item in steady
            if isinstance(item.get("closure_residual_ms"), (int, float))
        ]
    closure_required = steady_required - 1 if label in {"B1", "B2"} else steady_required
    closure_max = max(
        (abs(item["closure_residual_ms"]) for item in closure_records), default=None
    )
    closure_pass = (
        len(closure_records) == closure_required
        and closure_max is not None
        and closure_max <= 0.14
    )
    identity = result.get("identity") or {}
    algorithms = sorted(
        set(re.findall(r"\[gemm-decide\].*?\balgo=([0-9a-fA-F]+)", text))
    )
    result["r255_repetitions"] = repetitions
    result["whole_process_dcache_stats"] = (
        whole_process.group(0) if whole_process else None
    )
    result["closure_max_steady_ms"] = closure_max
    result["closure_gate_pass"] = closure_pass
    result["algorithm_ids"] = algorithms
    result["library_exit_code"] = result.get("rc")
    result["exit_code_captured"] = True
    result["arm_kind"] = "candidate"
    if identity.get("status") != "MATCH" or not closure_pass:
        result["status"] = "GATE_FAIL"
        result["error"] = "R255_IDENTITY_OR_CLOSURE_GATE"
    if (
        label in {"A1", "A2", "B1", "B2"}
        and identity.get("status") == "MATCH"
        and closure_pass
        and result.get("rc") == 0
    ):
        result["status"] = "COMPLETE"
        result["error"] = None
    expected_knobs = {name: ("NONE", "ABSENT") for name in ARM_SPECS}
    for name in ARM_SPECS:
        if _is_fixed_cap(name):
            expected_knobs[name] = (
                "MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES",
                "6272581632",
            )
        elif _is_r259_max(name):
            expected_knobs[name] = ("MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES", "1")
    expected_name, expected_value = expected_knobs[label]
    expected_witness = f"R115-KNOB-AT-LOAD name={expected_name} value={expected_value} so_md5={r.CONTROL_WHEEL}"
    load_witness_pass = expected_witness in text
    result["r257_load_witness_pass"] = load_witness_pass
    result["r257_load_witness_expected"] = expected_witness
    if not load_witness_pass and result.get("status") == "COMPLETE":
        result["status"] = "NULL"
        result["error"] = "R257_LOAD_WITNESS_MISSING"
    counter_pass = r258_counter_gate(label, repetitions, steady_required)
    if counter_pass is not None:
        result["s3_counter_gate_pass"] = counter_pass
        result["s3_steady_hits"] = [
            item.get("hits")
            for item in repetitions
            if not item.get("cold") and isinstance(item.get("hits"), (int, float))
        ]
        result["r258_all_effective_caps"] = [
            item.get("effective_cap") for item in repetitions
        ]
        result["r258_steady_effective_caps"] = [
            item.get("effective_cap") for item in repetitions if not item.get("cold")
        ]
        if result.get("status") == "COMPLETE" and not counter_pass:
            result["status"] = "NULL"
            result["error"] = "R258_SIZING_COUNTER_GATE"
    diff = ENV_DIFF_BY_LABEL.get(label, {})
    mechanism = {
        "R257_RESIDENCY_KNOB": diff.get("R257_RESIDENCY_KNOB", {}).get(
            "resolved", "NONE"
        )
    }
    if "MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES" in diff:
        mechanism["MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES"] = diff[
            "MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES"
        ].get("resolved")
    result["r255_mechanism"] = mechanism
    result["result_sha256"] = r.result_digest(result)
    (r.ROOT / f"{label}.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    r.log(
        f"R255-PHASE-DONE phase={label} status={result.get('status')} rc={result.get('rc')} identity={identity.get('status')} closure_max_steady_ms={closure_max} closure_gate_pass={closure_pass} algorithm_ids={json.dumps(algorithms)}"
    )
    return result


r.our_phase = our_phase_r255


ARM_SPECS = {
    "D1-ON": {
        "kind": "candidate",
        "vehicle": "candidate",
        "arm": "candidate",
        "reps": 10,
        "steady": 9,
        "round": 1,
        "pair": "D1",
    },
    "D1-OFF": {
        "kind": "candidate",
        "vehicle": "candidate",
        "arm": "candidate",
        "reps": 10,
        "steady": 9,
        "round": 1,
        "pair": "D1",
    },
    "D2-OFF": {
        "kind": "candidate",
        "vehicle": "candidate",
        "arm": "candidate",
        "reps": 10,
        "steady": 9,
        "round": 1,
        "pair": "D2",
    },
    "D2-ON": {
        "kind": "candidate",
        "vehicle": "candidate",
        "arm": "candidate",
        "reps": 10,
        "steady": 9,
        "round": 1,
        "pair": "D2",
    },
    "D3-ON": {
        "kind": "candidate",
        "vehicle": "candidate",
        "arm": "candidate",
        "reps": 10,
        "steady": 9,
        "round": 1,
        "pair": "D3",
    },
    "D3-OFF": {
        "kind": "candidate",
        "vehicle": "candidate",
        "arm": "candidate",
        "reps": 10,
        "steady": 9,
        "round": 1,
        "pair": "D3",
    },
    "D4-OFF": {
        "kind": "candidate",
        "vehicle": "candidate",
        "arm": "candidate",
        "reps": 10,
        "steady": 9,
        "round": 2,
        "pair": "D4",
    },
    "D4-ON": {
        "kind": "candidate",
        "vehicle": "candidate",
        "arm": "candidate",
        "reps": 10,
        "steady": 9,
        "round": 2,
        "pair": "D4",
    },
    "D5-ON": {
        "kind": "candidate",
        "vehicle": "candidate",
        "arm": "candidate",
        "reps": 10,
        "steady": 9,
        "round": 2,
        "pair": "D5",
    },
    "D5-OFF": {
        "kind": "candidate",
        "vehicle": "candidate",
        "arm": "candidate",
        "reps": 10,
        "steady": 9,
        "round": 2,
        "pair": "D5",
    },
    "A1": {
        "kind": "candidate",
        "vehicle": "candidate",
        "arm": "candidate",
        "reps": 15,
        "steady": 12,
        "round": 1,
        "protocol_arm": "A",
    },
    "B1": {
        "kind": "candidate",
        "vehicle": "candidate",
        "arm": "candidate",
        "reps": 12,
        "steady": 12,
        "round": 1,
        "protocol_arm": "B",
    },
    "B2": {
        "kind": "candidate",
        "vehicle": "candidate",
        "arm": "candidate",
        "reps": 12,
        "steady": 12,
        "round": 2,
        "protocol_arm": "B",
    },
    "A2": {
        "kind": "candidate",
        "vehicle": "candidate",
        "arm": "candidate",
        "reps": 15,
        "steady": 12,
        "round": 2,
        "protocol_arm": "A",
    },
    "R258B-FIXED-1": {
        "kind": "candidate",
        "vehicle": "candidate",
        "arm": "candidate",
        "reps": 10,
        "steady": 9,
        "round": 1,
        "pair": "R258b",
    },
    "R258B-BASELINE-1": {
        "kind": "candidate",
        "vehicle": "candidate",
        "arm": "candidate",
        "reps": 10,
        "steady": 9,
        "round": 1,
        "pair": "R258b",
    },
    "R258B-BASELINE-2": {
        "kind": "candidate",
        "vehicle": "candidate",
        "arm": "candidate",
        "reps": 10,
        "steady": 9,
        "round": 2,
        "pair": "R258b",
    },
    "R258B-FIXED-2": {
        "kind": "candidate",
        "vehicle": "candidate",
        "arm": "candidate",
        "reps": 10,
        "steady": 9,
        "round": 2,
        "pair": "R258b",
    },
}
if os.environ.get("R259_MODE") == "1":
    ARM_SPECS = {
        "R259-MAX-1": {
            "kind": "candidate",
            "vehicle": "candidate",
            "arm": "candidate",
            "reps": 10,
            "steady": 9,
            "round": 1,
            "pair": "R259-1",
        },
        "R259-BASE-1": {
            "kind": "candidate",
            "vehicle": "candidate",
            "arm": "candidate",
            "reps": 10,
            "steady": 9,
            "round": 1,
            "pair": "R259-1",
        },
        "R259-BASE-2": {
            "kind": "candidate",
            "vehicle": "candidate",
            "arm": "candidate",
            "reps": 10,
            "steady": 9,
            "round": 2,
            "pair": "R259-2",
        },
        "R259-MAX-2": {
            "kind": "candidate",
            "vehicle": "candidate",
            "arm": "candidate",
            "reps": 10,
            "steady": 9,
            "round": 2,
            "pair": "R259-2",
        },
        "R259-MAX-3": {
            "kind": "candidate",
            "vehicle": "candidate",
            "arm": "candidate",
            "reps": 10,
            "steady": 9,
            "round": 3,
            "pair": "R259-3",
        },
        "R259-BASE-3": {
            "kind": "candidate",
            "vehicle": "candidate",
            "arm": "candidate",
            "reps": 10,
            "steady": 9,
            "round": 3,
            "pair": "R259-3",
        },
        "R259-BASE-4": {
            "kind": "candidate",
            "vehicle": "candidate",
            "arm": "candidate",
            "reps": 10,
            "steady": 9,
            "round": 4,
            "pair": "R259-4",
        },
        "R259-MAX-4": {
            "kind": "candidate",
            "vehicle": "candidate",
            "arm": "candidate",
            "reps": 10,
            "steady": 9,
            "round": 4,
            "pair": "R259-4",
        },
        "R259-MAX-5": {
            "kind": "candidate",
            "vehicle": "candidate",
            "arm": "candidate",
            "reps": 10,
            "steady": 9,
            "round": 5,
            "pair": "R259-5",
        },
        "R259-BASE-5": {
            "kind": "candidate",
            "vehicle": "candidate",
            "arm": "candidate",
            "reps": 10,
            "steady": 9,
            "round": 5,
            "pair": "R259-5",
        },
        "R259B-BASELINE": {
            "kind": "candidate",
            "vehicle": "candidate",
            "arm": "candidate",
            "reps": 10,
            "steady": 9,
            "round": 1,
            "pair": "R259B",
        },
        "R259B-FIXED": {
            "kind": "candidate",
            "vehicle": "candidate",
            "arm": "candidate",
            "reps": 10,
            "steady": 9,
            "round": 2,
            "pair": "R259B",
        },
    }
if os.environ.get("R260_MODE") == "1":
    ARM_SPECS = {
        "R260-B": {
            "kind": "candidate",
            "vehicle": "candidate",
            "arm": "candidate",
            "reps": 41,
            "steady": 40,
            "round": 2,
            "pair": "R260",
            "start_order": 2,
        },
        "R260-A": {
            "kind": "candidate",
            "vehicle": "candidate",
            "arm": "candidate",
            "reps": 41,
            "steady": 40,
            "round": 1,
            "pair": "R260",
            "start_order": 1,
        },
    }
if os.environ.get("R261_MODE") == "1":
    ARM_SPECS = {
        f"R261-{index}": {
            "kind": "candidate",
            "vehicle": "candidate",
            "arm": "candidate",
            "reps": 10,
            "steady": 9,
            "round": index,
            "pair": "R261",
        }
        for index in range(1, 6)
    }
if os.environ.get("R262_MODE") == "1":
    session = os.environ.get("R262_SESSION", "1")
    prefix = "R262-S1" if session == "1" else "R262-S2"
    count = 8 if session == "1" else 7
    ARM_SPECS = {
        f"{prefix}-{index}": {
            "kind": "candidate",
            "vehicle": "candidate",
            "arm": "candidate",
            "reps": 10,
            "steady": 9,
            "round": index,
            "pair": "R262",
        }
        for index in range(1, count + 1)
    }
if os.environ.get("R263V3_MODE") == "1":
    session = os.environ.get("R263V3_SESSION", "1")
    if session == "1":
        ARM_SPECS = {
            "R263V3-ON-1": {
                "kind": "candidate",
                "vehicle": "candidate",
                "arm": "candidate",
                "reps": 61,
                "steady": 60,
                "round": 1,
                "pair": "R263v3",
                "start_order": 1,
            },
            "R263V3-OFF-1": {
                "kind": "candidate",
                "vehicle": "candidate",
                "arm": "candidate",
                "reps": 61,
                "steady": 60,
                "round": 1,
                "pair": "R263v3",
                "start_order": 2,
            },
        }
    elif session == "2":
        ARM_SPECS = {
            "R263V3-OFF-2": {
                "kind": "candidate",
                "vehicle": "candidate",
                "arm": "candidate",
                "reps": 61,
                "steady": 60,
                "round": 2,
                "pair": "R263v3",
                "start_order": 1,
            },
            "R263V3-ON-2": {
                "kind": "candidate",
                "vehicle": "candidate",
                "arm": "candidate",
                "reps": 61,
                "steady": 60,
                "round": 2,
                "pair": "R263v3",
                "start_order": 2,
            },
        }
    else:
        raise RuntimeError(f"R263V3_SESSION must be 1 or 2, got {session}")
ALL_LABELS = tuple(ARM_SPECS)
PROCESS_COUNT = len(ALL_LABELS)
ORIGINAL_CONTROL = (r.CONTROL_REPO, r.CONTROL_PYROOT, r.CONTROL_WHEEL, r.CONTROL_HEAD)


def scratch_wheel_md5():
    if not SCRATCH_SESSION.exists():
        return None
    values = {}
    for line in SCRATCH_SESSION.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    if (
        values.get("build_rc") != "0"
        or values.get("config_gate") != "PASS"
        or values.get("import_gate") != "PASS"
    ):
        return None
    return values.get("wheel_md5")


def set_vehicle(label):
    spec = ARM_SPECS[label]
    if spec["vehicle"] == "scratch":
        wheel = scratch_wheel_md5()
        if wheel is None:
            raise RuntimeError("SCRATCH_BUILD_NOT_READY")
        r.CONTROL_REPO, r.CONTROL_PYROOT, r.CONTROL_WHEEL, r.CONTROL_HEAD = (
            SCRATCH_REPO,
            SCRATCH_PYROOT,
            wheel,
            SCRATCH_HEAD,
        )
    elif spec["vehicle"] == "candidate":
        r.CONTROL_REPO, r.CONTROL_PYROOT, r.CONTROL_WHEEL, r.CONTROL_HEAD = (
            CANDIDATE_REPO,
            CANDIDATE_PYROOT,
            CANDIDATE_WHEEL,
            CANDIDATE_HEAD,
        )
    else:
        r.CONTROL_REPO, r.CONTROL_PYROOT, r.CONTROL_WHEEL, r.CONTROL_HEAD = (
            ORIGINAL_CONTROL
        )
    return spec


def preflight_vehicle():
    for label, expected_head, expected_wheel, repo, pyroot in (
        (
            "candidate",
            CANDIDATE_HEAD,
            CANDIDATE_WHEEL,
            CANDIDATE_REPO,
            CANDIDATE_PYROOT,
        ),
        ("scratch", SCRATCH_HEAD, scratch_wheel_md5(), SCRATCH_REPO, SCRATCH_PYROOT),
    ):
        if expected_wheel is None:
            raise RuntimeError(f"SCRATCH_BUILD_NOT_READY:{label}")
        actual_head = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
        if (
            actual_head != expected_head
            or subprocess.check_output(
                ["git", "-C", str(repo), "status", "--porcelain"], text=True
            ).strip()
        ):
            raise RuntimeError(f"VEHICLE_SOURCE_STATE_MISMATCH:{label}:{actual_head}")
        library = pyroot / "mlx/lib/libmlx.so"
        if not library.exists() or r.md5_file(library) != expected_wheel:
            raise RuntimeError(f"VEHICLE_WHEEL_MISMATCH:{label}")


def record_probe_witness():
    repo_value = os.environ.get("R263V3_RECORD_REPO")
    expected_head = os.environ.get("R263V3_RECORD_HEAD")
    if not repo_value or not expected_head:
        raise RuntimeError("R263V3_RECORD_REPO_AND_HEAD_REQUIRED")
    repo = Path(repo_value).resolve()
    actual_head = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual_head != expected_head:
        raise RuntimeError(
            f"R263V3_RECORD_HEAD_MISMATCH file={r.PROBE} expected={expected_head} actual={actual_head}"
        )
    dirty = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain"], text=True
    ).strip()
    if dirty:
        raise RuntimeError(f"R263V3_RECORD_WORKTREE_DIRTY:{dirty[:500]}")
    tracked_bytes = subprocess.check_output(
        ["git", "-C", str(repo), "show", f"HEAD:{RECORD_PROBE_REL}"]
    )
    tracked_md5 = hashlib.md5(tracked_bytes).hexdigest()
    runtime_md5 = r.md5_file(r.PROBE)
    if runtime_md5 != tracked_md5:
        raise RuntimeError(
            f"R263V3_PROBE_TRACKED_MISMATCH file={r.PROBE} runtime_md5={runtime_md5} tracked_md5={tracked_md5} head={actual_head}"
        )
    return {
        "record_repo": str(repo),
        "record_head": actual_head,
        "tracked_probe_path": RECORD_PROBE_REL,
        "tracked_probe_md5": tracked_md5,
        "executed_probe_path": str(r.PROBE.resolve()),
        "executed_probe_md5": runtime_md5,
        "tracked_probe_match": True,
    }


def launch_schedule():
    if os.environ.get("R263V3_MODE") == "1":
        return {
            label: {
                "launch_index": index + 1,
                "launcher_sleep_before_s": 0 if index == 0 else 30,
            }
            for index, label in enumerate(ALL_LABELS)
        }
    if os.environ.get("R262_MODE") == "1":
        return {
            label: {
                "launch_index": index + 1,
                "launcher_sleep_before_s": 0 if index == 0 else 90,
            }
            for index, label in enumerate(ALL_LABELS)
        }
    if os.environ.get("R261_MODE") == "1":
        return {
            label: {
                "launch_index": index + 1,
                "launcher_sleep_before_s": 0 if index == 0 else 90,
            }
            for index, label in enumerate(ALL_LABELS)
        }
    if os.environ.get("R260_MODE") == "1":
        return {
            label: {"launch_index": index + 1, "launcher_sleep_before_s": 0}
            for index, label in enumerate(ALL_LABELS)
        }
    if os.environ.get("R259_MODE") == "1":
        return {
            label: {
                "launch_index": index + 1,
                "launcher_sleep_before_s": 0 if index == 0 else 90,
            }
            for index, label in enumerate(ALL_LABELS)
        }
    spaced = {"B1", "B2", "A2"}
    return {
        label: {
            "launch_index": index + 1,
            "launcher_sleep_before_s": 90 if label in spaced else 0,
        }
        for index, label in enumerate(ALL_LABELS)
    }


def dry_run():
    record_witness = record_probe_witness()
    commands = {}
    environment_diffs = {}
    wheel_witnesses = {}
    for label, spec in ARM_SPECS.items():
        set_vehicle(label)
        our_env(label, spec["arm"], spec["reps"])
        environment_diffs[label] = ENV_DIFF_BY_LABEL[label]
        commands[label] = (
            r.reference_command()
            if spec["kind"] == "reference"
            else r.our_command(label)
        )
        library_md5 = (
            r.md5_file(r.CONTROL_PYROOT / "mlx/lib/libmlx.so")
            if spec["kind"] == "candidate"
            else r.REFERENCE_SERVER_MD5
        )
        wheel_witnesses[label] = {
            "wheel_md5": r.CONTROL_WHEEL,
            "library_md5": library_md5,
            "repo_head": r.CONTROL_HEAD,
            "repo": str(r.CONTROL_REPO),
            "pyroot": str(r.CONTROL_PYROOT),
        }
        expected_knobs = {name: ("NONE", "ABSENT") for name in ARM_SPECS}
        for name in ARM_SPECS:
            if _is_fixed_cap(name):
                expected_knobs[name] = (
                    "MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES",
                    "6272581632",
                )
            elif _is_r259_max(name):
                expected_knobs[name] = ("MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES", "1")
        expected_name, expected_value = expected_knobs[label]
        r.log(
            f"R257-LOAD-WITNESS-EXPECTED phase={label} name={expected_name} value={expected_value} so_md5={r.CONTROL_WHEEL}"
        )
    r.CONTROL_REPO, r.CONTROL_PYROOT, r.CONTROL_WHEEL, r.CONTROL_HEAD = ORIGINAL_CONTROL
    snapshot = r.device_snapshot()
    free = snapshot.get("free_bytes")
    status, error = "PASS", None
    if not isinstance(free, int) or free < r.MEMORY_FLOOR_BYTES:
        status, error = "STOP_DEVICE_FLOOR", f"DEVICE_FLOOR:{free}"
    elif snapshot.get("target_occupants"):
        status, error = (
            "STOP_FOREIGN_OCCUPANT",
            f"TARGET_OCCUPANTS:{json.dumps(snapshot['target_occupants'], sort_keys=True)}",
        )
    schedule = launch_schedule()
    r.log(
        f"R255-DRY-RUN-COUNT process_count={PROCESS_COUNT} hard_stop_active_card_s={r.CAP_S}"
    )
    r.log(f"R255-DRY-RUN-LAUNCH-SCHEDULE {json.dumps(schedule, sort_keys=True)}")
    expected_release_counts = {
        label: 1 if "-OFF-" in label else 2 for label in commands
    }
    requested_allocation_bytes = int(
        os.environ.get("R263V3_DRY_ALLOCATION_BYTES", "117440512")
    )
    for label, command in commands.items():
        witness = wheel_witnesses[label]
        runtime_probe_md5 = r.md5_file(r.PROBE)
        r.log(
            f"R255-DRY-RUN-RESOLVED phase={label} command={json.dumps(command)} wheel_md5={witness['wheel_md5']} repo_head={witness['repo_head']} launch={json.dumps(schedule[label], sort_keys=True)} window_a_driver={r.PROBE} window_a_driver_md5={WINDOW_A_DRIVER_MD5} runtime_probe_md5={runtime_probe_md5} tracked_probe_md5={record_witness['tracked_probe_md5']} record_head={record_witness['record_head']} record_repo={record_witness['record_repo']} tracked_probe_match=true expected_release_count={expected_release_counts[label]} requested_allocation_bytes={requested_allocation_bytes} environment_diff={json.dumps(environment_diffs[label], sort_keys=True)}"
        )
    r.log(f"R255-DRY-RUN-DEVICE {json.dumps(snapshot, sort_keys=True)}")
    return {
        "status": status,
        "error": error,
        "commands": commands,
        "environment_diffs": environment_diffs,
        "wheel_witnesses": wheel_witnesses,
        "process_count": PROCESS_COUNT,
        "launch_schedule": schedule,
        "candidate_wheel_md5": CANDIDATE_WHEEL,
        "window_a_driver": str(r.PROBE),
        "window_a_driver_md5": WINDOW_A_DRIVER_MD5,
        "record_probe": record_witness,
        "expected_release_counts": expected_release_counts,
        "requested_allocation_bytes": requested_allocation_bytes,
        "resolved_interpreter": str(r.PY),
        "prompt_n": 978,
        "device_pre_session": snapshot,
    }


def values(item):
    walls = [
        value for value in item.get("walls_ms", []) if isinstance(value, (int, float))
    ]
    if not walls:
        return {"median_ms": None, "se_ms": None, "spread_ms": None, "walls_ms": walls}
    median = statistics.median(walls)
    se = statistics.stdev(walls) / (len(walls) ** 0.5) if len(walls) > 1 else 0.0
    return {
        "median_ms": median,
        "se_ms": se,
        "spread_ms": max(walls) - min(walls),
        "walls_ms": walls,
    }


def slope_t(walls):
    if len(walls) < 4:
        return {"slope_ms_per_rep": None, "se": None, "t": None}
    xs = list(range(len(walls)))
    x_mean = statistics.mean(xs)
    y_mean = statistics.mean(walls)
    denominator = sum((x - x_mean) ** 2 for x in xs)
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, walls)) / denominator
    residual = sum(
        (y - (y_mean + slope * (x - x_mean))) ** 2 for x, y in zip(xs, walls)
    )
    se = (
        (residual / (len(walls) - 2) / denominator) ** 0.5
        if len(walls) > 2 and denominator
        else None
    )
    return {"slope_ms_per_rep": slope, "se": se, "t": slope / se if se else None}


def arm_failed(item):
    if item is None:
        return True
    if item.get("status") == "NULL":
        return False
    return (
        item.get("status") != "COMPLETE"
        or (item.get("identity") or {}).get("status") != "MATCH"
        or item.get("closure_gate_pass") is not True
        or item.get("rc") != 0
    )


def round_stop_reason(phases, executed_labels=None):
    by_label = {item["label"]: item for item in phases}
    executed = set(executed_labels if executed_labels is not None else by_label)
    for label in executed:
        item = by_label.get(label) or {}
        error_text = str(item.get("error") or "").upper()
        pre_occupants = (item.get("device_pre_phase") or {}).get(
            "target_occupants"
        ) or []
        if (
            item.get("death_list")
            or item.get("shared_state_contamination")
            or pre_occupants
            or any(token in error_text for token in ("DEATH", "HSA", "CONTAMINATION"))
        ):
            return f"SHARED_STATE_OR_DEATH:{label}"
    leg = ("R257-MAX", "R257-DEFAULT", "R257-BASELINE")
    if all(label in executed for label in leg) and all(
        arm_failed(by_label.get(label)) for label in leg
    ):
        return f"LEG_FAILED:{leg[0]}"
    return None


def evaluate(phases):
    by_label = {item["label"]: item for item in phases}
    invalid = []
    null_arms = []
    for label in ARM_SPECS:
        item = by_label.get(label)
        if item is None:
            invalid.append(label)
            continue
        if item.get("status") == "NULL":
            null_arms.append(label)
            continue
        if (
            item.get("status") != "COMPLETE"
            or (item.get("identity") or {}).get("status") != "MATCH"
            or item.get("closure_gate_pass") is not True
            or item.get("rc") != 0
        ):
            invalid.append(label)
            continue
        if item.get("r257_load_witness_pass") is not True:
            null_arms.append(label)
            continue
        if (
            label == "R257-MAX"
            and s3_counter_gate(
                label, item.get("r255_repetitions", []), ARM_SPECS[label]["steady"]
            )
            is not True
        ):
            null_arms.append(label)
    arm_values = {label: values(item) for label, item in by_label.items()}
    stop_reason = round_stop_reason(phases)
    if stop_reason:
        reads = {
            letter: {"condition_met": False, "outcome": "VOID_AS_EXECUTED"}
            for letter in "abc"
        }
        return {
            "status": "VOID_AS_EXECUTED",
            "stop_reason": stop_reason,
            "invalid_arms": invalid,
            "null_arms": null_arms,
            "arm_values": arm_values,
            "reads": reads,
        }

    def median(label):
        return arm_values[label]["median_ms"]

    def se(label):
        return arm_values[label]["se_ms"]

    max_valid = "R257-MAX" not in invalid and "R257-MAX" not in null_arms
    baseline_valid = "R257-BASELINE" not in invalid and "R257-BASELINE" not in null_arms
    max_median = median("R257-MAX") if max_valid else None
    read_a = max_valid and abs(max_median - FIRST_REP_LEVEL_MS) <= 3
    read_b = (
        max_valid and PLATEAU_BAND_MS[0] - 3 <= max_median <= PLATEAU_BAND_MS[1] + 3
    )
    if not max_valid:
        reads = {
            letter: {"condition_met": False, "outcome": "UNJUDGED"} for letter in "abc"
        }
        return {
            "status": "VOID_AS_EXECUTED",
            "stop_reason": "INSTRUMENT_FIX_FAILED",
            "invalid_arms": invalid,
            "null_arms": null_arms,
            "arm_values": arm_values,
            "reads": reads,
            "instrument_fix_proven": False,
            "residency_question_status": "UNJUDGED",
        }
    baseline_control_pass = False
    if baseline_valid:
        baseline_item = by_label["R257-BASELINE"]
        steady = [
            item
            for item in baseline_item.get("r255_repetitions", [])
            if not item.get("cold") and isinstance(item.get("hits"), (int, float))
        ]
        baseline_control_pass = (
            len(steady) == ARM_SPECS["R257-BASELINE"]["steady"]
            and all(
                item.get("cap") == 3107979264
                and item.get("effective_cap") == 6272581632
                and item.get("hits") == 125
                for item in steady
            )
            and PLATEAU_BAND_MS[0] <= median("R257-BASELINE") <= PLATEAU_BAND_MS[1]
        )
    if not baseline_control_pass:
        reads = {
            letter: {"condition_met": False, "outcome": "NO_CONTROL"}
            for letter in "abc"
        }
        return {
            "status": "VOID_AS_EXECUTED",
            "stop_reason": "NO_CONTROL",
            "invalid_arms": invalid,
            "null_arms": null_arms,
            "arm_values": arm_values,
            "reads": reads,
            "instrument_fix_proven": True,
            "residency_question_status": "UNJUDGED",
        }
    baseline_median = median("R257-BASELINE")
    baseline_se = se("R257-BASELINE")
    delta = abs(baseline_median - BANKED_GRADED_MEDIAN_MS)
    combined_sem = (baseline_se**2 + BANKED_GRADED_SEM_MS**2) ** 0.5
    state_term = delta > combined_sem
    control_outcome = (
        "SHARED_CARD_STATE_TERM" if state_term else "NO_STATE_TERM_DETECTED"
    )
    reads = {
        "a": {
            "condition_met": read_a,
            "outcome": (
                "RESIDENCY_IS_PLATEAU_STEP"
                if read_a
                else ("RESIDENCY_NOT_PLATEAU_STEP" if max_valid else "UNJUDGED")
            ),
            "max_median_ms": max_median,
            "first_level_ms": FIRST_REP_LEVEL_MS,
            "null_arms": null_arms,
            "invalid_arms": invalid,
        },
        "b": {
            "condition_met": read_b,
            "outcome": (
                "RESIDENCY_NOT_PLATEAU_STEP"
                if read_b
                else ("PLATEAU_HAS_ANOTHER_CAUSE" if max_valid else "UNJUDGED")
            ),
            "plateau_band_ms": list(PLATEAU_BAND_MS),
            "expanded_band_ms": [PLATEAU_BAND_MS[0] - 3, PLATEAU_BAND_MS[1] + 3],
            "max_median_ms": max_median,
            "null_arms": null_arms,
            "invalid_arms": invalid,
        },
        "c": {
            "condition_met": state_term,
            "outcome": control_outcome,
            "baseline_median_ms": baseline_median,
            "banked_graded_median_ms": BANKED_GRADED_MEDIAN_MS,
            "delta_ms": delta,
            "combined_sem_ms": combined_sem,
            "baseline_se_ms": baseline_se,
            "banked_graded_sem_ms": BANKED_GRADED_SEM_MS,
            "baseline_control_pass": True,
            "invalid_arms": invalid,
        },
    }
    if read_a:
        reads["a"]["lever"] = "STOP_MATERIALIZING_FULL_WIDTH_COPY"
        reads["a"]["cost_note"] = "resident full-width copy COSTS about 6 ms"
    return {
        "status": "EVALUATED",
        "reads": reads,
        "arm_values": arm_values,
        "invalid_arms": invalid,
        "null_arms": null_arms,
        "instrument_fix_proven": True,
        "residency_question_status": "PLATEAU_STEP" if read_a else "NOT_PLATEAU_STEP",
        "round_label": "LOAD_WITNESS_PER_ARM_EXCLUSION",
        "grade_publishes": False,
        "percentage_from_round": "NOT_PUBLISHED",
    }


def evaluate_r255c_unused(phases):
    by_label = {item["label"]: item for item in phases}
    invalid = []
    null_arms = []
    reference_invalid = []
    for label, spec in ARM_SPECS.items():
        item = by_label.get(label)
        if item is None:
            (reference_invalid if spec["kind"] == "reference" else invalid).append(
                label
            )
            continue
        if spec["kind"] == "reference":
            if item.get("status") != "COMPLETE" or item.get("rc", 0) != 0:
                reference_invalid.append(label)
            continue
        if item.get("status") == "NULL" and label.startswith("S3b-"):
            null_arms.append(label)
            continue
        if (
            item.get("status") != "COMPLETE"
            or (item.get("identity") or {}).get("status") != "MATCH"
            or item.get("closure_gate_pass") is not True
            or item.get("rc") != 0
        ):
            invalid.append(label)
            continue
        if (
            label.startswith("S3b-")
            and s3_counter_gate(label, item.get("r255_repetitions", []), spec["steady"])
            is not True
        ):
            null_arms.append(label)
    arm_values = {label: values(item) for label, item in by_label.items()}
    stop_reason = round_stop_reason(phases)
    if stop_reason:
        reads = {
            letter: {"condition_met": False, "outcome": "VOID_AS_EXECUTED"}
            for letter in "abcde"
        }
        reads["c"] = {
            "condition_met": bool(null_arms),
            "outcome": "UNJUDGED" if null_arms else "VOID_AS_EXECUTED",
            "null_arms": null_arms,
        }
        reads["e"] = {
            "condition_met": bool(reference_invalid),
            "outcome": "REFERENCE_ABSENT" if reference_invalid else "VOID_AS_EXECUTED",
            "absolute_percentages": (
                "WITHHELD" if reference_invalid else "NOT_PUBLISHED"
            ),
            "invalid_arms": reference_invalid,
        }
        return {
            "status": "VOID_AS_EXECUTED",
            "stop_reason": stop_reason,
            "invalid_arms": invalid + reference_invalid,
            "null_arms": null_arms,
            "reference_absent": bool(reference_invalid),
            "arm_values": arm_values,
            "reads": reads,
        }

    def median(label):
        return arm_values[label]["median_ms"]

    def se(label):
        return arm_values[label]["se_ms"]

    s3_labels = [
        f"S3b-{index}"
        for index in range(1, 5)
        if f"S3b-{index}" not in invalid and f"S3b-{index}" not in null_arms
    ]
    s5_labels = [label for label in ("S5-ON", "S5-OFF") if label not in invalid]
    s3_medians = [median(label) for label in s3_labels]
    first_level = FIRST_REP_LEVEL_MS
    read_a = bool(s3_labels) and all(
        abs(value - first_level) <= 3 for value in s3_medians
    )
    read_b = bool(s3_labels) and all(
        PLATEAU_BAND_MS[0] - 3 <= value <= PLATEAU_BAND_MS[1] + 3
        for value in s3_medians
    )
    knob_closed = bool(null_arms)
    if len(s5_labels) == 2:
        on_median, off_median = median("S5-ON"), median("S5-OFF")
        on_se, off_se = se("S5-ON"), se("S5-OFF")
        redirect_delta = abs(on_median - off_median)
        redirect_relative = (
            redirect_delta / max(abs(on_median), abs(off_median))
            if max(abs(on_median), abs(off_median))
            else None
        )
        redirect_matters = (
            redirect_delta >= 2 and redirect_delta > on_se and redirect_delta > off_se
        )
        environment_closed = redirect_relative is not None and redirect_relative <= 0.02
        redirect_outcome = (
            "REDIRECT_MATTERS_IN_SESSION"
            if redirect_matters
            else ("ENVIRONMENT_QUESTION_CLOSED" if environment_closed else "UNRESOLVED")
        )
    else:
        on_median = off_median = on_se = off_se = redirect_delta = redirect_relative = (
            None
        )
        redirect_matters = environment_closed = False
        redirect_outcome = "ARMS_EXCLUDED"
    reference_absent = bool(reference_invalid)
    reference_deviations = {}
    if not reference_absent:
        reference_deviations = {
            "S6-TAIL": abs(median("S6-TAIL") - r.REFERENCE_FACE_MS)
            / r.REFERENCE_FACE_MS
        }
    context_only = any(value > 0.05 for value in reference_deviations.values())
    reads = {
        "a": {
            "condition_met": read_a,
            "outcome": (
                "RESIDENCY_IS_PLATEAU_COST"
                if read_a
                else ("RESIDENCY_NOT_PLATEAU_COST" if s3_labels else "ARMS_EXCLUDED")
            ),
            "first_level_ms": first_level,
            "s3b_medians_ms": s3_medians,
            "differences_ms": [value - first_level for value in s3_medians],
            "null_arms": null_arms,
            "invalid_arms": invalid,
        },
        "b": {
            "condition_met": read_b,
            "outcome": (
                "RESIDENCY_NOT_PLATEAU_COST"
                if read_b
                else ("STEP_HAS_ANOTHER_CAUSE" if s3_labels else "ARMS_EXCLUDED")
            ),
            "plateau_band_ms": list(PLATEAU_BAND_MS),
            "expanded_band_ms": [PLATEAU_BAND_MS[0] - 3, PLATEAU_BAND_MS[1] + 3],
            "s3b_medians_ms": s3_medians,
            "null_arms": null_arms,
            "invalid_arms": invalid,
        },
        "c": {
            "condition_met": knob_closed,
            "outcome": (
                "BYTE_CAP_KNOB_DOES_NOT_EXIST"
                if knob_closed
                else ("COUNTER_PASS" if s3_labels else "ARMS_EXCLUDED")
            ),
            "null_arms": null_arms,
            "knob_family_status": "UNJUDGED" if knob_closed else "NOT_CLOSED",
            "residency_question_status": "UNJUDGED" if knob_closed else "OPEN",
        },
        "d": {
            "condition_met": redirect_matters,
            "outcome": redirect_outcome,
            "redirect_delta_ms": redirect_delta,
            "redirect_relative_difference": redirect_relative,
            "on_se_ms": on_se,
            "off_se_ms": off_se,
            "environment_question_closed": environment_closed,
            "invalid_arms": [
                label for label in ("S5-ON", "S5-OFF") if label in invalid
            ],
        },
        "e": {
            "condition_met": reference_absent,
            "outcome": (
                "REFERENCE_ABSENT"
                if reference_absent
                else ("CONTEXT_ONLY" if context_only else "WITHIN_ANCHOR_TOLERANCE")
            ),
            "reference_deviations_fraction": reference_deviations,
            "anchor_face_ms": r.REFERENCE_FACE_MS,
            "absolute_percentages": "WITHHELD" if reference_absent else "NOT_PUBLISHED",
            "invalid_arms": reference_invalid,
        },
    }
    return {
        "status": "EVALUATED",
        "reads": reads,
        "arm_values": arm_values,
        "invalid_arms": invalid + reference_invalid,
        "null_arms": null_arms,
        "reference_absent": reference_absent,
        "knob_family_status": "UNJUDGED" if knob_closed else "NOT_CLOSED",
        "round_label": "PER_ARM_EXCLUSION",
        "grade_publishes": False,
        "percentage_from_round": (
            "WITHHELD_REFERENCE_ABSENT" if reference_absent else "NOT_PUBLISHED"
        ),
        "context_only": context_only,
    }


def evaluate_r255b_unused(phases):
    by_label = {item["label"]: item for item in phases}
    invalid = []
    null_arms = []
    reference_invalid = []
    for label, spec in ARM_SPECS.items():
        item = by_label.get(label)
        if item is None:
            (reference_invalid if spec["kind"] == "reference" else invalid).append(
                label
            )
            continue
        if spec["kind"] == "reference":
            if item.get("status") != "COMPLETE" or item.get("rc", 0) != 0:
                reference_invalid.append(label)
            continue
        if item.get("status") == "NULL" and label.startswith("S3-"):
            null_arms.append(label)
            continue
        if item.get("status") != "COMPLETE":
            invalid.append(label)
            continue
        if (
            (item.get("identity") or {}).get("status") != "MATCH"
            or item.get("closure_gate_pass") is not True
            or item.get("rc") != 0
        ):
            invalid.append(label)
            continue
        if (
            label.startswith("S3-")
            and s3_counter_gate(label, item.get("r255_repetitions", []), spec["steady"])
            is not True
        ):
            null_arms.append(label)
    arm_values = {label: values(item) for label, item in by_label.items()}
    if invalid:
        reads = {
            letter: {"condition_met": False, "outcome": "VOID_AS_EXECUTED"}
            for letter in "abcdefghi"
        }
        reads["g"] = {
            "condition_met": True,
            "outcome": "ARMS_EXCLUDED",
            "invalid_arms": invalid + reference_invalid,
        }
        return {
            "status": "VOID_AS_EXECUTED",
            "invalid_arms": invalid + reference_invalid,
            "null_arms": null_arms,
            "arm_values": arm_values,
            "reads": reads,
        }

    def median(label):
        return arm_values[label]["median_ms"]

    def se(label):
        return arm_values[label]["se_ms"]

    s1_labels = [f"S1-{index}" for index in range(1, 5)]
    s3_labels = [
        f"S3-{index}" for index in range(1, 5) if f"S3-{index}" not in null_arms
    ]
    s4_labels = ["S4-1", "S4-2"]
    s1_medians = [median(label) for label in s1_labels]
    s3_medians = [median(label) for label in s3_labels]
    s4_medians = [median(label) for label in s4_labels]
    first_level = (
        by_label["S2"]["walls_ms"][0]
        if by_label["S2"].get("walls_ms")
        else FIRST_REP_LEVEL_MS
    )
    read_a = bool(s3_labels) and all(
        abs(value - first_level) <= 3 for value in s3_medians
    )
    read_b = bool(s3_labels) and all(
        PLATEAU_BAND_MS[0] - 3 <= value <= PLATEAU_BAND_MS[1] + 3
        for value in s3_medians
    )
    residency_open = bool(null_arms)
    s4_lands = all(abs(value - 128.9090) <= 3 for value in s4_medians)
    s4_steps = {}
    for label in s4_labels:
        walls = by_label[label].get("walls_ms") or []
        s4_steps[label] = slope_t(walls[1:]) if len(walls) > 1 else slope_t(walls)
    s4_step_removed = all(
        item["t"] is not None and abs(item["t"]) < 3 for item in s4_steps.values()
    )
    read_c = s4_lands or s4_step_removed
    s1_spread = max(s1_medians) - min(s1_medians)
    s1_outcome = (
        "STABILITY_LEAD_SUPPORT"
        if s1_spread < 2
        else ("ASYMMETRY_LEAD_DIES" if s1_spread >= 4 else "UNRESOLVED")
    )
    on_median, off_median = median("S5-ON"), median("S5-OFF")
    on_se, off_se = se("S5-ON"), se("S5-OFF")
    redirect_delta = abs(on_median - off_median)
    redirect_relative = (
        redirect_delta / max(abs(on_median), abs(off_median))
        if max(abs(on_median), abs(off_median))
        else None
    )
    redirect_matters = (
        redirect_delta >= 2 and redirect_delta > on_se and redirect_delta > off_se
    )
    environment_closed = redirect_relative is not None and redirect_relative <= 0.02
    reference_absent = bool(reference_invalid)
    reference_deviations = {}
    if not reference_absent:
        reference_deviations = {
            "S6-TAIL": abs(median("S6-TAIL") - r.REFERENCE_FACE_MS)
            / r.REFERENCE_FACE_MS
        }
    context_only = any(value > 0.05 for value in reference_deviations.values())
    reads = {
        "a": {
            "condition_met": read_a,
            "outcome": (
                "RESIDENCY_QUESTION_OPEN"
                if residency_open and not s3_labels
                else (
                    "RESIDENCY_IS_PLATEAU_COST"
                    if read_a
                    else "RESIDENCY_NOT_PLATEAU_COST"
                )
            ),
            "first_level_ms": first_level,
            "s3_medians_ms": s3_medians,
            "differences_ms": [value - first_level for value in s3_medians],
            "null_arms": null_arms,
        },
        "b": {
            "condition_met": read_b,
            "outcome": (
                "RESIDENCY_QUESTION_OPEN"
                if residency_open and not s3_labels
                else (
                    "RESIDENCY_NOT_PLATEAU_COST" if read_b else "STEP_HAS_ANOTHER_CAUSE"
                )
            ),
            "plateau_band_ms": list(PLATEAU_BAND_MS),
            "expanded_band_ms": [PLATEAU_BAND_MS[0] - 3, PLATEAU_BAND_MS[1] + 3],
            "s3_medians_ms": s3_medians,
            "null_arms": null_arms,
        },
        "c": {
            "condition_met": read_c,
            "outcome": "NAMED_SITE_SUPPORTED" if read_c else "NAMED_SITE_REFUTED",
            "lands_within_3ms": s4_lands,
            "step_removed": s4_step_removed,
            "s4_medians_ms": s4_medians,
            "s4_steps": s4_steps,
        },
        "d": {
            "condition_met": s1_spread < 2,
            "outcome": s1_outcome,
            "s1_medians_ms": s1_medians,
            "spread_ms": s1_spread,
            "asymmetry_lead_dies": s1_spread >= 4,
        },
        "e": {
            "condition_met": redirect_matters,
            "outcome": (
                "REDIRECT_MATTERS_IN_SESSION"
                if redirect_matters
                else (
                    "ENVIRONMENT_QUESTION_CLOSED"
                    if environment_closed
                    else "UNRESOLVED"
                )
            ),
            "redirect_delta_ms": redirect_delta,
            "redirect_relative_difference": redirect_relative,
            "on_se_ms": on_se,
            "off_se_ms": off_se,
            "environment_question_closed": environment_closed,
        },
        "f": {
            "condition_met": True if reference_absent else context_only,
            "outcome": (
                "REFERENCE_ABSENT"
                if reference_absent
                else ("CONTEXT_ONLY" if context_only else "WITHIN_ANCHOR_TOLERANCE")
            ),
            "reference_deviations_fraction": reference_deviations,
            "anchor_face_ms": r.REFERENCE_FACE_MS,
            "absolute_percentages": "WITHHELD" if reference_absent else "NOT_PUBLISHED",
            "invalid_arms": reference_invalid,
        },
        "g": {
            "condition_met": bool(invalid or null_arms or reference_invalid),
            "outcome": (
                "ARMS_EXCLUDED"
                if invalid or null_arms or reference_invalid
                else "NO_INVALID_ARMS"
            ),
            "invalid_arms": invalid + reference_invalid,
            "null_arms": null_arms,
        },
        "h": {
            "condition_met": not null_arms,
            "outcome": "S3_COUNTER_PASS" if not null_arms else "S3_NULL_ARMS",
            "null_arms": null_arms,
            "residency_question_open": residency_open,
        },
        "i": {
            "condition_met": reference_absent,
            "outcome": "REFERENCE_ABSENT" if reference_absent else "REFERENCE_PRESENT",
            "absolute_percentages": "WITHHELD" if reference_absent else "NOT_PUBLISHED",
            "invalid_arms": reference_invalid,
        },
    }
    return {
        "status": "EVALUATED",
        "reads": reads,
        "arm_values": arm_values,
        "invalid_arms": invalid + reference_invalid,
        "null_arms": null_arms,
        "reference_absent": reference_absent,
        "residency_question_open": residency_open,
        "round_label": "DISJUNCTIVE_VARIATION_SOURCES",
        "grade_publishes": False,
        "percentage_from_round": (
            "WITHHELD_REFERENCE_ABSENT" if reference_absent else "NOT_PUBLISHED"
        ),
        "context_only": context_only,
    }


def terminal_report(phases, evaluation):
    by_label = {item["label"]: item for item in phases}
    for label in ALL_LABELS:
        item = by_label.get(label)
        if item is None:
            r.log(
                f"R255-TERMINAL-ARM phase={label} rc=NOT_RUN median_ms=NOT_RUN spread_ms=NOT_RUN status=NOT_RUN"
            )
            continue
        identity = (item.get("identity") or {}).get(
            "status", "NOT_APPLICABLE_REFERENCE"
        )
        mechanism = dict(item.get("r255_mechanism", {}))
        mechanism["arm_label"] = {
            "R257-MAX": "BYTE_CAP_FIX",
            "R257-DEFAULT": "CAPPED_NO_GROWTH_STATE",
            "R257-BASELINE": "CONTROL_OF_CONTROL",
        }.get(label, "UNKNOWN")
        r.log(
            f"R255-TERMINAL-ARM phase={label} rc={item.get('rc', 'NOT_RUN')} median_ms={item.get('median_ms', 'NOT_RUN')} spread_ms={item.get('spread_ms', 'NOT_RUN')} status={item.get('status', 'NOT_RUN')} identity={identity} closure_gate_pass={item.get('closure_gate_pass', True)} wheel_md5={item.get('control_wheel_md5', 'NOT_RUN')} library_md5={item.get('library_md5', item.get('reference_server_md5', 'NOT_RUN'))} repo_head={item.get('control_head', 'NOT_RUN')} mechanism={json.dumps(mechanism, sort_keys=True)}"
        )
        walls = item.get("walls_ms")
        if not isinstance(walls, list):
            walls = [
                record.get("wall_ms")
                for record in item.get("r255_repetitions", [])
                if isinstance(record.get("wall_ms"), (int, float))
            ]
        r.log(f"R255-TERMINAL-WALLS phase={label} wall_array_ms={json.dumps(walls)}")
        if item.get("r255_repetitions") is not None:
            r.log(
                f"R255-TERMINAL-REPETITIONS phase={label} records={json.dumps(item.get('r255_repetitions', []), sort_keys=True)}"
            )
    for letter in "abc":
        r.log(
            f"R255-READ {letter} {json.dumps(evaluation.get('reads', {}).get(letter, {}), sort_keys=True)}"
        )


def write_analysis(
    status,
    error,
    phases,
    dry,
    evaluation,
    started,
    done,
    elapsed,
    stop_reason,
    final_settled=None,
):
    analysis = {
        "status": status,
        "error": error,
        "cause_line": "CAUSE=UNNAMED",
        "session_label": os.environ.get("R258_SESSION_LABEL", "R258"),
        "session": {
            "start_iso": started,
            "done_iso": done,
            "elapsed_s": elapsed,
            "executed_phase_order": list(r.EXECUTED_PHASES),
        },
        "actual_elapsed_s": elapsed,
        "hard_stop_s": r.CAP_S,
        "phase_cap_s": r.PHASE_CAP_S,
        "phases": phases,
        "read_evaluation": evaluation,
        "dry_run": dry,
        "final_settled": final_settled,
        "reference_face_ms": r.REFERENCE_FACE_MS,
        "bank_range_ms": [r.BANK_LOW_MS, r.BANK_HIGH_MS],
        "reference_server_md5": r.REFERENCE_SERVER_MD5,
        "gguf_md5": r.GGUF_MD5,
        "control_wheel_md5": r.CONTROL_WHEEL,
        "window_a_driver_md5": WINDOW_A_DRIVER_MD5,
        "percentage": "NOT_RUN",
        "anchor_percentage": "NOT_RUN",
        "decode": "FROZEN",
        "anchors": "UNCHANGED",
        "vllm": "UNTOUCHED",
        "pr": "UNCHANGED",
    }
    (r.ROOT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    return analysis


def write_witness_ledger(phases):
    if os.environ.get("R263V3_MODE") != "1":
        return
    processes = {}
    for item in phases:
        label = item.get("label", "UNKNOWN")
        records = item.get("r255_repetitions") or []
        processes[label] = {
            "log": str(r.ROOT / f"{label}.log"),
            "result": str(r.ROOT / f"{label}.json"),
            "record_count": len(records),
            "memory_read_count": sum(
                1
                for record in records
                if isinstance(record.get("cache_memory_after_region_bytes"), int)
            ),
            "tracked_witness": item.get("r263v3_tracked_witness"),
            "exit_witness": item.get("r263v3_exit_witness"),
            "records": [
                {
                    "rep": record.get("rep"),
                    "release_call_count": record.get("release_call_count"),
                    "cache_memory_before_region_bytes": record.get(
                        "cache_memory_before_region_bytes"
                    ),
                    "cache_memory_after_region_bytes": record.get(
                        "cache_memory_after_region_bytes"
                    ),
                    "stream_sha": record.get("stream_sha"),
                    "wall_ms": record.get("wall_ms"),
                }
                for record in records
            ],
        }
    (r.ROOT / "WITNESS-LEDGER.json").write_text(
        json.dumps({"processes": processes}, indent=2, sort_keys=True) + "\n"
    )


def terminal_done_guard(error=None):
    if r.SESSION_LOG is None:
        return
    text = r.SESSION_LOG.read_text(errors="replace")
    if "R255-SESSION-DONE" in text:
        return
    started = getattr(r, "START_MONO", None)
    elapsed = time.monotonic() - started if started is not None else 0.0
    r.log(
        f"R255-SESSION-DONE iso={r.iso_now()} wall_elapsed_s={elapsed:.6f} "
        f"active_card_elapsed_s={elapsed:.6f} executed_phase_order={json.dumps(r.EXECUTED_PHASES)} "
        f"status=GATE_FAIL error={error or 'TERMINAL_GUARD'}"
    )


def opening_report():
    import subprocess

    lines = [f"R255-OPENING lock_path={LOCK_PATH}"]
    try:
        with LOCK_PATH.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            handle.write("r255-candidate-state\n")
            handle.flush()
        lines.append(f"R255-LOCK-APPEND status=SUCCEEDED lock_path={LOCK_PATH}")
    except Exception as exc:
        lines.append(
            f"R255-LOCK-APPEND status=FAILED lock_path={LOCK_PATH} error={type(exc).__name__}: {exc}"
        )
        print("\n".join(lines), flush=True)
        raise
    cache_paths = {
        "LLAMA_CACHE": str(CACHE_ROOT),
        "XDG_CACHE_HOME": str(XDG_CACHE),
        "HF_HOME": str(HF_HOME),
        "HF_HUB_CACHE": str(HF_HUB_CACHE),
        "TMPDIR": "/var/tmp",
        "REFERENCE_CWD": str(REFERENCE_CWD),
    }
    lines.append("R255-CACHE-PATHS " + json.dumps(cache_paths, sort_keys=True))
    print("\n".join(lines), flush=True)
    printed_count = len(lines)
    pre = r.guard("pre-arm")
    r.log(f"R255-PRE-ARM-OCCUPANTS {json.dumps(pre, sort_keys=True)}")
    r.poll_settled("pre-arm", pre.get("free_bytes"))
    commands = [
        ("DF_HOME", ["df", "-h", str(r.AHOME)]),
        ("QUOTA_REPORT", ["sh", "-c", "quota 2>&1; getquota 2>&1"]),
        ("HOME_SIZE", ["du", "-sh", str(r.AHOME)]),
        (
            "HOME_FIVE_LARGEST",
            ["sh", "-c", f"du -sh {r.AHOME}/* 2>/dev/null | sort -h | tail -5"],
        ),
    ]
    for label, command in commands:
        try:
            proc = subprocess.run(
                command, capture_output=True, text=True, timeout=25, check=False
            )
            lines.append(
                f"R255-{label} rc={proc.returncode}\n{(proc.stdout + proc.stderr).strip()}"
            )
        except Exception as exc:  # noqa: BLE001
            lines.append(f"R255-{label} error={type(exc).__name__}: {exc}")
    print("\n".join(lines[printed_count:]), flush=True)
    Path(os.environ.get("R255_OPENING_LOG", "/var/tmp/r258-opening.log")).write_text(
        "\n".join(lines) + "\n"
    )


def load_resume_phases():
    if RESUME_FROM is None:
        return []
    if RESUME_FROM == r.ROOT.resolve():
        raise RuntimeError("R263V3_RESUME_ROOT_MUST_DIFFER")
    phases = []
    for label in ALL_LABELS:
        source = RESUME_FROM / f"{label}.json"
        if not source.exists():
            continue
        item = json.loads(source.read_text())
        if item.get("status") != "COMPLETE" or item.get("rc") != 0:
            raise RuntimeError(f"R263V3_RESUME_INVALID:{label}")
        if (item.get("identity") or {}).get("status") != "MATCH":
            raise RuntimeError(f"R263V3_RESUME_IDENTITY:{label}")
        (r.ROOT / f"{label}.json").write_text(
            json.dumps(item, indent=2, sort_keys=True) + "\n"
        )
        source_log = RESUME_FROM / f"{label}.log"
        if source_log.exists():
            shutil.copy2(source_log, r.ROOT / f"{label}.log")
        r.EXECUTED_PHASES.append(label)
        phases.append(item)
        r.log(
            f"R263V3-RESUME-PRIOR phase={label} source={source} result_sha256={item.get('result_sha256')}"
        )
    return phases


def _main():
    global CARD_SLEEP_S
    CARD_SLEEP_S = 0.0
    r.preflight()
    preflight_vehicle()
    if r.md5_file(r.PROBE) != WINDOW_A_DRIVER_MD5:
        raise RuntimeError("WINDOW_A_DRIVER_MD5_MISMATCH")
    record_witness = record_probe_witness()
    r.log("R263V3-RECORD-WITNESS " + json.dumps(record_witness, sort_keys=True))
    r.BANKED = json.loads(r.BANKED_FILE.read_text())
    payload = r.prompt_ids()
    r.ROOT.mkdir(parents=True)
    r.SESSION_LOG = r.ROOT / "session.log"
    r.log(
        f"R255-IDENTITY-GATE prompt_n={payload['prompt_tokens']} prompt_sha256={payload['prompt_sha256']}"
    )
    dry = dry_run()
    (r.ROOT / "dry-run.json").write_text(
        json.dumps(dry, indent=2, sort_keys=True) + "\n"
    )
    if dry["status"] != "PASS":
        write_analysis(
            dry["status"],
            dry.get("error"),
            [],
            dry,
            {"status": "NOT_EVALUATED"},
            None,
            None,
            0.0,
            None,
        )
        return 1
    if os.environ.get("R263V3_DRY_WITNESS") == "1":
        for label, spec in ARM_SPECS.items():
            set_vehicle(label)
            env = our_env(label, spec["arm"], spec["reps"])
            env["R72_G3_DRY_RUN"] = "1"
            env["R263V3_WITNESS_DRY_RUN"] = "1"
            log_path = r.ROOT / f"{label}-witness-dry.log"
            with log_path.open("w") as handle:
                proc = subprocess.run(
                    dry["commands"][label],
                    cwd=CANDIDATE_REPO,
                    env=env,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    timeout=120,
                    check=False,
                )
            text = log_path.read_text(errors="replace")
            witness_match = re.search(
                r"^R263V3-WITNESS-DRY-RUN (\{.*\})$", text, re.MULTILINE
            )
            exit_match = re.search(
                r"^R263V3-EXIT-WITNESS (\{.*\})$", text, re.MULTILINE
            )
            tracked_match = re.search(r"^R263V3-TRACKED (\{.*\})$", text, re.MULTILINE)
            witness = json.loads(witness_match.group(1)) if witness_match else {}
            exit_witness = json.loads(exit_match.group(1)) if exit_match else {}
            tracked = json.loads(tracked_match.group(1)) if tracked_match else {}
            expected_release = 1 if "-OFF-" in label else 2
            cache_state = exit_witness.get("cache_file_state", {})
            checks = {
                "rc": proc.returncode == 0,
                "witness_present": bool(witness_match),
                "release_count": witness.get("release_call_count") == expected_release,
                "outside_memory_read": isinstance(
                    witness.get("cache_memory_after_region_bytes"), int
                ),
                "tracked_probe": bool(tracked)
                and tracked.get("tracked_probe_match") is True,
                "exit_witness": bool(exit_witness)
                and exit_witness.get("source_md5_at_exit")
                == tracked.get("tracked_probe_md5"),
                "bytecode_disabled": bool(exit_witness)
                and cache_state.get("dont_write_bytecode") is True
                and cache_state.get("cache_exists") is False,
            }
            r.log(
                f"R263V3-DRY-WITNESS-RESULT phase={label} rc={proc.returncode} checks={json.dumps(checks, sort_keys=True)} log={log_path}"
            )
            if not all(checks.values()):
                r.log(
                    f"R263V3-DRY-WITNESS-FAIL phase={label} witness={json.dumps(witness, sort_keys=True)} exit={json.dumps(exit_witness, sort_keys=True)}"
                )
                return 1
        r.log("R263V3-DRY-WITNESS-PASS")
    if os.environ.get("R255_DRY_RUN_ONLY") == "1":
        write_analysis(
            "DRY_RUN_PASS",
            None,
            [],
            dry,
            {"status": "NOT_EVALUATED"},
            None,
            None,
            0.0,
            None,
        )
        r.log("R255-DRY-RUN-PASS")
        return 0
    r.START_ISO = r.iso_now()
    r.START_MONO = time.monotonic()
    r.EXECUTED_PHASES.clear()

    def remaining_active():
        return max(0.0, r.CAP_S - ((time.monotonic() - r.START_MONO) - CARD_SLEEP_S))

    r.remaining = remaining_active
    base_phase_remaining = r.phase_remaining

    def active_phase_remaining(started):
        return max(0.0, min(base_phase_remaining(started), remaining_active()))

    r.phase_remaining = active_phase_remaining
    schedule = launch_schedule()
    run_plan = {
        "start_iso": r.START_ISO,
        "cap_s": r.CAP_S,
        "phase_cap_s": PHASE_CAP_CONFIG,
        "executed_phase_order": list(ALL_LABELS),
        "arm_specs": ARM_SPECS,
        "process_count": PROCESS_COUNT,
        "launch_schedule": schedule,
        "reference_warmups_discarded": 3,
        "reference_measured_repetitions": 11,
        "control_wheel_md5": ORIGINAL_CONTROL[2],
        "control_head": ORIGINAL_CONTROL[3],
        "candidate_wheel_md5": CANDIDATE_WHEEL,
        "candidate_head": CANDIDATE_HEAD,
        "window_a_driver": str(r.PROBE),
        "window_a_driver_md5": WINDOW_A_DRIVER_MD5,
        "record_probe": dry["record_probe"],
        "prompt_sha256": payload["prompt_sha256"],
        "prompt_n": 978,
        "lock_path": str(LOCK_PATH),
        "environment_diffs": dry["environment_diffs"],
        "wheel_witnesses": dry["wheel_witnesses"],
        "cause_line": "CAUSE=UNNAMED",
    }
    run_plan["expected_release_counts"] = dry["expected_release_counts"]
    run_plan["requested_allocation_bytes"] = dry["requested_allocation_bytes"]
    if RESUME_FROM is not None:
        run_plan["resume_from"] = str(RESUME_FROM)
        (r.ROOT / "run-plan.json").write_text(
            json.dumps(run_plan, indent=2, sort_keys=True) + "\n"
        )
    else:
        (r.ROOT / "run-plan.json").write_text(
            json.dumps(run_plan, indent=2, sort_keys=True) + "\n"
        )
    lock = LOCK_PATH.open("a")
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("GPU_LOCK")
        lock.write("r255-candidate-state\n")
        lock.flush()
        r.log(
            f"R255-SESSION-START iso={r.START_ISO} cap_s={r.CAP_S} phase_cap_s={PHASE_CAP_CONFIG} process_count={PROCESS_COUNT}"
        )
        phases = load_resume_phases()
        stop_reason = None
        for label, spec in ARM_SPECS.items():
            if label in r.EXECUTED_PHASES:
                r.log(f"R263V3-RESUME-SKIP phase={label}")
                continue
            sleep_seconds = schedule[label]["launcher_sleep_before_s"]
            if sleep_seconds:
                sleep_started = time.monotonic()
                r.log(
                    f"R255-LAUNCH-SLEEP phase={label} seconds={sleep_seconds} start_iso={r.iso_now()}"
                )
                time.sleep(sleep_seconds)
                CARD_SLEEP_S += time.monotonic() - sleep_started
            r.log(f"R263V3-LAUNCH-START phase={label} iso={r.iso_now()}")
            if remaining_active() <= 0:
                stop_reason = "CARD_HARD_STOP"
                break
            set_vehicle(label)
            r.EXECUTED_PHASES.append(label)
            r.log(
                f"R255-LAUNCH phase={label} iso={r.iso_now()} wheel_md5={r.CONTROL_WHEEL} repo_head={r.CONTROL_HEAD}"
            )
            try:
                if spec["kind"] == "reference":
                    result = r.reference_phase(label, payload["ids"], 3, 11)
                    result["arm_kind"] = "reference"
                    result["identity"] = {"status": "NOT_APPLICABLE_REFERENCE"}
                    result["closure_gate_pass"] = True
                    result["rc"] = 0 if result.get("status") == "COMPLETE" else 1
                    result["library_exit_code"] = result["rc"]
                    result["exit_code_captured"] = True
                    result["r255_mechanism"] = {
                        "reference": "frozen anchor face",
                        "non_blocking": True,
                    }
                    result["result_sha256"] = r.result_digest(result)
                    (r.ROOT / f"{label}.json").write_text(
                        json.dumps(result, indent=2, sort_keys=True) + "\n"
                    )
                    r.log(
                        f"R255-PHASE-DONE phase={label} status={result.get('status')} rc={result['rc']}"
                    )
                else:
                    result = r.our_phase(
                        label, spec["arm"], spec["reps"], spec["steady"]
                    )
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
                result = {
                    "label": label,
                    "status": "GATE_FAIL",
                    "error": error,
                    "rc": 1,
                    "identity": {"status": "NOT_EVALUABLE"},
                    "closure_gate_pass": False,
                    "walls_ms": [],
                    "arm_kind": spec["kind"],
                }
                result["result_sha256"] = r.result_digest(result)
                (r.ROOT / f"{label}.json").write_text(
                    json.dumps(result, indent=2, sort_keys=True) + "\n"
                )
                r.log(
                    f"R255-PHASE-DONE phase={label} status=GATE_FAIL rc=1 error={error}"
                )
            phases.append(result)
            if spec["kind"] == "reference" and result.get("status") != "COMPLETE":
                r.log(
                    f"R255-REFERENCE-ABSENT phase={label} error={result.get('error')}"
                )
                continue
            if label == "R257-MAX" and result.get("status") == "NULL":
                r.log(
                    f"R255-NULL-ARM phase={label} error={result.get('error')} excluded_from_reads=a,b"
                )
            if (
                spec["kind"] == "candidate"
                and (result.get("identity") or {}).get("status") == "MATCH"
            ):
                try:
                    bad_answer = answer.answer_bad(result)
                except Exception as exc:  # noqa: BLE001
                    bad_answer = True
                    r.log(
                        f"R255-ANSWER-CHECK-ERROR phase={label} error={type(exc).__name__}: {exc}"
                    )
                if bad_answer:
                    r.log(
                        f"R255-ANSWER-IDENTITY-MISMATCH phase={label} evaluator={json.dumps(answer.comparison_lines(result), sort_keys=True)}"
                    )
                    result["status"] = "GATE_FAIL"
                    result["error"] = "R255_ANSWER_CHECK_FAIL"
                    result["result_sha256"] = r.result_digest(result)
                    (r.ROOT / f"{label}.json").write_text(
                        json.dumps(result, indent=2, sort_keys=True) + "\n"
                    )
            stop_reason = round_stop_reason(phases, r.EXECUTED_PHASES)
            if stop_reason:
                break
        write_witness_ledger(phases)
        eval_spec = importlib.util.spec_from_file_location(
            "r258_eval", SCRIPT_DIR / os.environ.get("R258_EVAL_MODULE", "r258_eval.py")
        )
        eval_module = importlib.util.module_from_spec(eval_spec)
        eval_spec.loader.exec_module(eval_module)
        evaluation = eval_module.evaluate(phases, ARM_SPECS)
        eval_module.terminal_report(phases, evaluation, r.log, ALL_LABELS)
        if evaluation.get("status") == "VOID_AS_EXECUTED":
            status = "VOID_AS_EXECUTED"
        elif stop_reason or evaluation.get("status") != "EVALUATED":
            status = "GATE_FAIL"
        else:
            status = "COMPLETE"
        done_iso = r.iso_now()
        wall_elapsed = time.monotonic() - r.START_MONO
        active_elapsed = wall_elapsed - CARD_SLEEP_S
        r.log(
            f"R255-SESSION-DONE iso={done_iso} wall_elapsed_s={wall_elapsed:.6f} active_card_elapsed_s={active_elapsed:.6f} launcher_sleep_s={CARD_SLEEP_S:.6f} executed_phase_order={json.dumps(r.EXECUTED_PHASES)}"
        )
        analysis = write_analysis(
            status,
            stop_reason,
            phases,
            dry,
            evaluation,
            r.START_ISO,
            done_iso,
            wall_elapsed,
            stop_reason,
        )
        analysis["environment_diffs"] = dry["environment_diffs"]
        analysis["lock_path"] = str(LOCK_PATH)
        analysis["control_wheel_md5"] = ORIGINAL_CONTROL[2]
        analysis["candidate_wheel_md5"] = CANDIDATE_WHEEL
        analysis["reference_absent"] = evaluation.get("reference_absent", False)
        analysis["null_arms"] = evaluation.get("null_arms", [])
        analysis["wheel_witnesses"] = dry["wheel_witnesses"]
        analysis["process_count"] = PROCESS_COUNT
        analysis["launch_schedule"] = launch_schedule()
        analysis["launcher_sleep_s"] = CARD_SLEEP_S
        analysis["active_card_elapsed_s"] = active_elapsed
        analysis["wall_elapsed_s"] = wall_elapsed
        analysis["reference_warmups_discarded"] = 3
        analysis["reference_measured_repetitions"] = 11
        if RESUME_FROM is not None:
            analysis["resume"] = {
                "from": str(RESUME_FROM),
                "prior_phases": [
                    item["label"]
                    for item in phases
                    if (RESUME_FROM / f"{item['label']}.json").exists()
                ],
                "continuation_active_card_elapsed_s": active_elapsed,
                "prior_active_card_elapsed_s": None,
                "prior_active_card_elapsed_note": "NOT_RECORDED_BEFORE_LAUNCHER_STOP",
            }
        (r.ROOT / "analysis.json").write_text(
            json.dumps(analysis, indent=2, sort_keys=True) + "\n"
        )
        r.log(
            f"R255-RESULT {json.dumps({'status': status, 'error': stop_reason, 'wall_elapsed_s': wall_elapsed, 'active_card_elapsed_s': active_elapsed, 'phases': r.EXECUTED_PHASES}, sort_keys=True)}"
        )
        return 0 if status == "COMPLETE" else 1
    finally:
        terminal_done_guard()
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def main():
    try:
        opening_report()
        return _main()
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
        r.ROOT.mkdir(parents=True, exist_ok=True)
        r.SESSION_LOG = r.ROOT / "session.log"
        r.log(f"R255-FIRST-COMMAND-ERROR {error}")
        (r.ROOT / "first-command-error.txt").write_text(error + "\n")
        terminal_done_guard(error)
        if not (r.ROOT / "analysis.json").exists():
            started = getattr(r, "START_MONO", None)
            elapsed = time.monotonic() - started if started is not None else 0.0
            analysis = write_analysis(
                "GATE_FAIL",
                error,
                [],
                {"status": "NOT_RUN"},
                {"status": "NOT_EVALUATED"},
                getattr(r, "START_ISO", None),
                r.iso_now(),
                elapsed,
                error,
            )
            analysis["active_card_elapsed_s"] = elapsed
            analysis["wall_elapsed_s"] = elapsed
            (r.ROOT / "analysis.json").write_text(
                json.dumps(analysis, indent=2, sort_keys=True) + "\n"
            )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
