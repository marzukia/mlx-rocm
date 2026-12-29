#!/usr/bin/env python3
"""R253 redirect-off/on instrument-state control on window A."""

import fcntl
import importlib.util
import json
import os
import re
import statistics
import subprocess
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "r253_r242_base", SCRIPT_DIR / "r242_driver.py"
)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
answer_spec = importlib.util.spec_from_file_location(
    "r253_answer_check", SCRIPT_DIR / "answer_check.py"
)
answer = importlib.util.module_from_spec(answer_spec)
answer_spec.loader.exec_module(answer)

WINDOW_A_DRIVER_MD5 = "827fc065c4d507d7549af16a45b98846"
CANDIDATE_WHEEL = "2c9dfd4e5611b5defd39e3d745d4c95d"
CANDIDATE_REPO = Path("/var/tmp/r230-lane")
CANDIDATE_PYROOT = CANDIDATE_REPO / "python"
CANDIDATE_HEAD = "17b7e4953e37187595d783d51704f4fb879998e1"
LOCK_PATH = Path("/var/tmp/gpu.lock.1")
CACHE_ROOT = Path("/var/tmp/r253-cache")
REFERENCE_CWD = Path("/var/tmp/r253-reference-cwd")
XDG_CACHE = Path("/var/tmp/r253-xdg-cache")
HF_HOME = Path("/var/tmp/r253-hf-home")
HF_HUB_CACHE = Path("/var/tmp/r253-hf-cache")
BRACKET_MISSING = False
for path in (CACHE_ROOT, REFERENCE_CWD, XDG_CACHE, HF_HOME, HF_HUB_CACHE):
    path.mkdir(parents=True, exist_ok=True)
CARD_SLEEP_S = 0.0

r.ROOT = Path(os.environ.get("R253_RUN_ROOT", "/var/tmp/r253-runs"))
r.PROBE = Path(os.environ.get("R253_PROBE", str(SCRIPT_DIR / "r115_probe.py")))
r.BANKED_FILE = Path(
    os.environ.get("R253_BANKED_FILE", str(SCRIPT_DIR.parent / "banked-board.json"))
)
r.CAP_S = float(os.environ.get("R253_CAP_S", "300"))
r.PHASE_CAP_S = float(os.environ.get("R253_PHASE_CAP_S", "300"))
r.REFERENCE_FACE_MS = 101.778
r.PORT = int(os.environ.get("R253_PORT", "59999"))

base_control_env = r.control_env
INHERITED_ENV = base_control_env()
ENV_DIFF_BY_LABEL = {}
LEG1_LABELS = ("L1A", "L1B")
LEG2_PROCESS_COUNT = 8
LEG2_LABELS = tuple(f"L2-{index}" for index in range(1, LEG2_PROCESS_COUNT + 1))
ALL_LABELS = LEG1_LABELS + LEG2_LABELS
LEG2_LAUNCH_INTERVAL_S = 180
DESIGN_PROCESS_COUNT = len(LEG1_LABELS) + len(LEG2_LABELS)


def our_env(label, arm, reps):
    env = base_control_env()
    env.update(
        {
            "R70_REPO": str(r.CONTROL_REPO),
            "R70_EXPECTED_SO_MD5": r.CONTROL_WHEEL,
            "R70_BINARY_SOURCE": "R253_control",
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
            "R253_LABEL": label,
            "R253_ARM": arm,
            "R253_REGION": "A",
            "LLAMA_CACHE": str(CACHE_ROOT),
            "XDG_CACHE_HOME": str(XDG_CACHE),
            "HF_HOME": str(HF_HOME),
            "HF_HUB_CACHE": str(HF_HUB_CACHE),
            "TMPDIR": "/var/tmp",
        }
    )
    keys = ("TMPDIR", "XDG_CACHE_HOME", "HF_HOME", "LLAMA_CACHE", "PYTHONPATH")
    diff = {
        key: {"inherited": INHERITED_ENV.get(key), "resolved": env.get(key)}
        for key in keys
    }
    ENV_DIFF_BY_LABEL[label] = diff
    r.log(f"R253-ENV phase={label} diff={json.dumps(diff, sort_keys=True)}")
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
            f"R253-VRAM-SAMPLE phase={phase} sample={sample} pre_stop_free={pre_stop_free} free_bytes={free} target_occupants={json.dumps(snapshot.get('target_occupants', []), sort_keys=True)}"
        )
        equal_samples = equal_samples + 1 if previous == free else 0
        previous = free
        if sample >= 10 and equal_samples >= 5:
            break
        if sample < 50:
            time.sleep(0.2)
    settled = sample >= 10 and equal_samples >= 5
    r.log(
        f"R253-VRAM-SETTLED phase={phase} samples={sample} pre_stop_free={pre_stop_free} free_bytes={snapshot.get('free_bytes') if snapshot else None} settled={int(settled)}"
    )
    if not settled:
        raise RuntimeError(f"VRAM_NOT_SETTLED:{phase}")
    return snapshot


r.poll_settled = poll_settled
base_our_phase = r.our_phase


def our_phase_with_witness(label, arm, reps, steady_required):
    with LOCK_PATH.open("a") as handle:
        handle.write(f"r253-phase-{label}\n")
        handle.flush()
    r.log(f"R253-LOCK-APPEND status=SUCCEEDED phase={label} lock={LOCK_PATH}")
    pre = r.guard(label + "-pre-arm")
    r.log(f"R253-PRE-ARM-OCCUPANTS phase={label} {json.dumps(pre, sort_keys=True)}")
    r.poll_settled(label + "-pre-arm", pre.get("free_bytes"))
    return base_our_phase(label, arm, reps, steady_required)


r.our_phase = our_phase_with_witness
base_r253_phase = r.our_phase


def our_phase_r253(label, arm, reps, steady_required):
    try:
        result = base_r253_phase(label, arm, reps, steady_required)
    except Exception as exc:
        r.log(
            f"R253-PHASE-DONE phase={label} status=ERROR error={type(exc).__name__}: {exc}"
        )
        raise
    log_path = r.ROOT / f"{label}.log"
    text = log_path.read_text(errors="replace") if log_path.exists() else ""
    records = []
    for line in text.splitlines():
        if not line.startswith("R70-REP "):
            continue
        try:
            item = json.loads(line.split("R70-REP ", 1)[1])
        except json.JSONDecodeError:
            continue
        phase = item.get("phase_ms") or {}
        wall = item.get("wall_ms")
        closure = None
        if isinstance(wall, (int, float)) and all(
            isinstance(phase.get(key), (int, float))
            for key in (
                "prompt_build_ms",
                "first_decode_enqueue_ms",
                "first_token_sync_ms",
            )
        ):
            closure = (
                wall
                - phase["prompt_build_ms"]
                - phase["first_decode_enqueue_ms"]
                - phase["first_token_sync_ms"]
            )
        records.append(
            {
                "rep": item.get("rep"),
                "cold": item.get("rep") == 0,
                "region": "A",
                "wall_ms": wall,
                "prompt_build_ms": phase.get("prompt_build_ms"),
                "first_decode_enqueue_ms": phase.get("first_decode_enqueue_ms"),
                "first_token_sync_ms": phase.get("first_token_sync_ms"),
                "closure_residual_ms": closure,
                "cache_peak": item.get("cache_peak"),
                "effective_cap": item.get("effective_cap"),
                "hits": item.get("hits"),
                "inserts": item.get("inserts"),
                "evictions": item.get("evictions"),
                "resident_entries": item.get("resident_entries"),
                "non_cache_active_bytes": item.get("non_cache_active_bytes"),
                "stream_sha": item.get("stream_sha"),
            }
        )
    steady = [
        item
        for item in records
        if not item.get("cold")
        and isinstance(item.get("closure_residual_ms"), (int, float))
    ]
    closure_max = max(
        (abs(item["closure_residual_ms"]) for item in steady), default=None
    )
    closure_pass = closure_max is not None and closure_max <= 0.14
    identity = result.get("identity") or {}
    algorithms = sorted(
        set(re.findall(r"\[gemm-decide\].*?\balgo=([0-9a-fA-F]+)", text))
    )
    result["r253_repetitions"] = records
    result["closure_max_steady_ms"] = closure_max
    result["closure_gate_pass"] = closure_pass
    result["algorithm_ids"] = algorithms
    result["library_exit_code"] = result.get("rc")
    result["exit_code_captured"] = True
    if identity.get("status") != "MATCH" or not closure_pass:
        result["status"] = "GATE_FAIL"
        result["error"] = "R253_IDENTITY_OR_CLOSURE_GATE"
    result["result_sha256"] = r.result_digest(result)
    (r.ROOT / f"{label}.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    r.log(
        f"R253-PHASE-DONE phase={label} status={result.get('status')} rc={result.get('rc')} identity={identity.get('status')} closure_max_steady_ms={closure_max} closure_gate_pass={closure_pass} algorithm_ids={json.dumps(algorithms)}"
    )
    return result


r.our_phase = our_phase_r253


def launch_schedule():
    schedule = {}
    for index, label in enumerate(LEG2_LABELS):
        schedule[label] = {
            "launch_index": index + 1,
            "launcher_sleep_before_s": 0 if index == 0 else LEG2_LAUNCH_INTERVAL_S,
            "launch_offset_from_first_leg2_s": index * LEG2_LAUNCH_INTERVAL_S,
        }
    return schedule


def dry_run():
    commands = {label: r.our_command(label) for label in ALL_LABELS}
    environment_diffs = {}
    for label in ALL_LABELS:
        our_env(label, "control", 28 if label in LEG1_LABELS else 10)
        environment_diffs[label] = ENV_DIFF_BY_LABEL[label]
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
        f"R253-DRY-RUN-COUNT leg1_processes={len(LEG1_LABELS)} leg2_processes={len(LEG2_LABELS)} total_processes={DESIGN_PROCESS_COUNT}"
    )
    r.log(f"R253-DRY-RUN-LAUNCH-SCHEDULE {json.dumps(schedule, sort_keys=True)}")
    for label, command in commands.items():
        r.log(
            f"R253-DRY-RUN-RESOLVED phase={label} command={json.dumps(command)} control_wheel_md5={r.CONTROL_WHEEL} control_head={r.CONTROL_HEAD} launch={json.dumps(schedule.get(label, {}), sort_keys=True)} window_a_driver={r.PROBE} window_a_driver_md5={WINDOW_A_DRIVER_MD5} environment_diff={json.dumps(environment_diffs[label], sort_keys=True)}"
        )
    r.log(f"R253-DRY-RUN-DEVICE {json.dumps(snapshot, sort_keys=True)}")
    return {
        "status": status,
        "error": error,
        "commands": commands,
        "environment_diffs": environment_diffs,
        "control_wheel_md5": r.CONTROL_WHEEL,
        "control_head": r.CONTROL_HEAD,
        "window_a_driver": str(r.PROBE),
        "window_a_driver_md5": WINDOW_A_DRIVER_MD5,
        "resolved_interpreter": str(r.PY),
        "prompt_n": 978,
        "leg1_process_count": len(LEG1_LABELS),
        "leg2_process_count": len(LEG2_LABELS),
        "process_count": DESIGN_PROCESS_COUNT,
        "launch_schedule": schedule,
        "device_pre_session": snapshot,
    }


def evaluate(phases):
    by_label = {item["label"]: item for item in phases}
    leg1_labels = LEG1_LABELS
    leg2_labels = LEG2_LABELS
    labels = ALL_LABELS
    invalid = [
        label
        for label in labels
        if label not in by_label
        or by_label[label].get("status") != "COMPLETE"
        or (by_label[label].get("identity") or {}).get("status") != "MATCH"
        or by_label[label].get("closure_gate_pass") is not True
        or by_label[label].get("rc") != 0
    ]
    if invalid:
        return {
            "status": "VOID_AS_EXECUTED",
            "invalid_arms": invalid,
            "reads": {"d": {"condition_met": True, "outcome": "VOID_AS_EXECUTED"}},
        }

    def leg1_stats(label):
        item = by_label[label]
        records = item.get("r253_repetitions") or []
        walls = [
            record.get("wall_ms")
            for record in records
            if not record.get("cold")
            and isinstance(record.get("wall_ms"), (int, float))
        ]
        n = len(walls)
        if n < 3:
            return {
                "label": label,
                "n": n,
                "slope_ms_per_rep": None,
                "slope_se": None,
                "t": None,
                "first_half_median_ms": None,
                "second_half_median_ms": None,
                "half_median_difference_ms": None,
                "position_driver": False,
            }
        x_mean = (n - 1) / 2
        y_mean = statistics.mean(walls)
        denominator = sum((index - x_mean) ** 2 for index in range(n))
        slope = (
            sum(
                (index - x_mean) * (value - y_mean) for index, value in enumerate(walls)
            )
            / denominator
        )
        residual = sum(
            (value - (y_mean + slope * (index - x_mean))) ** 2
            for index, value in enumerate(walls)
        )
        slope_se = (
            (residual / (n - 2) / denominator) ** 0.5 if n > 2 and denominator else None
        )
        t_value = slope / slope_se if slope_se else None
        split = n // 2
        first = statistics.median(walls[:split])
        second = statistics.median(walls[split:])
        half_difference = second - first
        position_driver = (t_value is not None and abs(t_value) >= 3) or abs(
            half_difference
        ) >= 3
        return {
            "label": label,
            "n": n,
            "slope_ms_per_rep": slope,
            "slope_se": slope_se,
            "t": t_value,
            "first_half_median_ms": first,
            "second_half_median_ms": second,
            "half_median_difference_ms": half_difference,
            "position_driver": position_driver,
        }

    leg1 = [leg1_stats(label) for label in leg1_labels]
    leg2_medians = [by_label[label].get("median_ms") for label in leg2_labels]
    leg2_span = max(leg2_medians) - min(leg2_medians)
    leg2_in_band = all(131.9404 <= value <= 138.8661 for value in leg2_medians)
    both_leg1_flat = not any(item["position_driver"] for item in leg1)
    read_a = not both_leg1_flat
    read_b = both_leg1_flat and leg2_span >= 2
    read_c = both_leg1_flat and leg2_in_band and leg2_span < 2
    contaminated = read_a and read_b
    if contaminated:
        round_label = "CONTAMINATED_BOTH"
    elif read_a:
        round_label = "POSITION_DEPENDENT"
    elif read_b:
        round_label = "START_TIME_DEPENDENT"
    elif read_c:
        round_label = "INSTRUMENT_RECOVERED"
    else:
        round_label = "UNRESOLVED"
    reads = {
        "a": {
            "condition_met": read_a,
            "outcome": "POSITION_DEPENDENT" if read_a else "LEG1_FLAT",
        },
        "b": {
            "condition_met": read_b,
            "outcome": "START_TIME_DEPENDENT" if read_b else "NOT_MET",
        },
        "c": {
            "condition_met": read_c,
            "outcome": "INSTRUMENT_RECOVERED" if read_c else "NOT_RECOVERED",
        },
        "d": {"condition_met": False, "outcome": "NO_INVALID_ARMS"},
    }
    return {
        "status": "EVALUATED",
        "reads": reads,
        "round_label": round_label,
        "contaminated_both": contaminated,
        "leg1_stats": leg1,
        "leg2_medians_ms": leg2_medians,
        "leg2_span_ms": leg2_span,
        "leg2_in_band": leg2_in_band,
        "grade_publishes": False,
        "candidate_arm_required": True,
    }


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
        "session_label": "R253",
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


def opening_report():
    lines = [f"R253-OPENING lock_path={LOCK_PATH}"]
    try:
        with LOCK_PATH.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            handle.write("r253-drift-structure\n")
            handle.flush()
        lines.append(f"R253-LOCK-APPEND status=SUCCEEDED lock_path={LOCK_PATH}")
    except Exception as exc:
        lines.append(
            f"R253-LOCK-APPEND status=FAILED lock_path={LOCK_PATH} error={type(exc).__name__}: {exc}"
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
    lines.append("R253-CACHE-PATHS " + json.dumps(cache_paths, sort_keys=True))
    print("\n".join(lines), flush=True)
    printed_count = len(lines)
    pre = r.guard("pre-arm")
    r.log(f"R253-PRE-ARM-OCCUPANTS {json.dumps(pre, sort_keys=True)}")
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
                f"R253-{label} rc={proc.returncode}\n{(proc.stdout + proc.stderr).strip()}"
            )
        except Exception as exc:  # noqa: BLE001
            lines.append(f"R253-{label} error={type(exc).__name__}: {exc}")
    print("\n".join(lines[printed_count:]), flush=True)
    Path(os.environ.get("R253_OPENING_LOG", "/var/tmp/r253-opening.log")).write_text(
        "\n".join(lines) + "\n"
    )


def terminal_report(phases, evaluation):
    by_label = {item.get("label"): item for item in phases}
    for label in ALL_LABELS:
        item = by_label.get(label)
        if item is None:
            r.log(
                f"R253-TERMINAL-ARM phase={label} rc=NOT_RUN median_ms=NOT_RUN spread_ms=NOT_RUN status=NOT_RUN"
            )
            continue
        r.log(
            f"R253-TERMINAL-ARM phase={label} rc={item.get('rc', 'NOT_RUN')} median_ms={item.get('median_ms', 'NOT_RUN')} spread_ms={item.get('spread_ms', 'NOT_RUN')} status={item.get('status', 'NOT_RUN')}"
        )
        if label in LEG1_LABELS:
            records = item.get("r253_repetitions") or []
            walls = [
                record.get("wall_ms")
                for record in records
                if isinstance(record.get("wall_ms"), (int, float))
            ]
            r.log(
                f"R253-TERMINAL-LEG1-WALLS phase={label} wall_array_ms={json.dumps(walls)}"
            )
    r.log(f"R253-TERMINAL-EVALUATION {json.dumps(evaluation, sort_keys=True)}")


def _main():
    global CARD_SLEEP_S
    CARD_SLEEP_S = 0.0
    r.preflight()
    if r.md5_file(r.PROBE) != WINDOW_A_DRIVER_MD5:
        raise RuntimeError("WINDOW_A_DRIVER_MD5_MISMATCH")
    r.BANKED = json.loads(r.BANKED_FILE.read_text())
    payload = r.prompt_ids()
    r.ROOT.mkdir(parents=True)
    r.SESSION_LOG = r.ROOT / "session.log"
    r.log(
        f"R253-IDENTITY-GATE prompt_n={payload['prompt_tokens']} prompt_sha256={payload['prompt_sha256']}"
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
    if os.environ.get("R253_DRY_RUN_ONLY") == "1":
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
        r.log("R253-DRY-RUN-PASS")
        return 0
    r.START_ISO = r.iso_now()
    r.START_MONO = time.monotonic()
    r.EXECUTED_PHASES.clear()

    def remaining_active():
        return max(0.0, r.CAP_S - ((time.monotonic() - r.START_MONO) - CARD_SLEEP_S))

    r.remaining = remaining_active
    run_plan = {
        "start_iso": r.START_ISO,
        "cap_s": r.CAP_S,
        "phase_cap_s": r.PHASE_CAP_S,
        "executed_phase_order": list(ALL_LABELS),
        "leg1": "two separate processes, one cold plus 27 steady",
        "leg2": "eight fresh processes, one cold plus 9 steady, 180 s launcher spacing",
        "leg1_process_count": len(LEG1_LABELS),
        "leg2_process_count": len(LEG2_LABELS),
        "process_count": DESIGN_PROCESS_COUNT,
        "launch_schedule": launch_schedule(),
        "control_wheel_md5": r.CONTROL_WHEEL,
        "control_head": r.CONTROL_HEAD,
        "window_a_driver": str(r.PROBE),
        "window_a_driver_md5": WINDOW_A_DRIVER_MD5,
        "prompt_sha256": payload["prompt_sha256"],
        "prompt_n": 978,
        "lock_path": str(LOCK_PATH),
        "environment_diffs": dry["environment_diffs"],
        "cause_line": "CAUSE=UNNAMED",
    }
    (r.ROOT / "run-plan.json").write_text(
        json.dumps(run_plan, indent=2, sort_keys=True) + "\n"
    )
    lock = LOCK_PATH.open("a")
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("GPU_LOCK")
        lock.write("r253-drift-structure\n")
        lock.flush()
        r.log(
            f"R253-SESSION-START iso={r.START_ISO} cap_s={r.CAP_S} phase_cap_s={r.PHASE_CAP_S}"
        )
        phases = []
        stop_reason = None
        leg1_failure = None
        for label in ALL_LABELS:
            if label in LEG2_LABELS and label != LEG2_LABELS[0]:
                sleep_started = time.monotonic()
                r.log(
                    f"R253-LAUNCH-SLEEP phase={label} seconds=180 start_iso={r.iso_now()}"
                )
                time.sleep(180)
                CARD_SLEEP_S += time.monotonic() - sleep_started
            if remaining_active() <= 0:
                stop_reason = "CARD_HARD_STOP"
                break
            r.EXECUTED_PHASES.append(label)
            r.log(f"R253-LAUNCH phase={label} iso={r.iso_now()}")
            try:
                result = r.our_phase(
                    label,
                    "control",
                    28 if label in LEG1_LABELS else 10,
                    27 if label in LEG1_LABELS else 9,
                )
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
                result = {
                    "label": label,
                    "status": "GATE_FAIL",
                    "error": error,
                    "rc": 1,
                    "identity": {"status": "NOT_EVALUABLE"},
                    "r253_repetitions": [],
                }
                result["result_sha256"] = r.result_digest(result)
                (r.ROOT / f"{label}.json").write_text(
                    json.dumps(result, indent=2, sort_keys=True) + "\n"
                )
                r.log(
                    f"R253-PHASE-DONE phase={label} status=GATE_FAIL rc=1 error={error}"
                )
            phases.append(result)
            if result.get("status") != "COMPLETE":
                if label in LEG1_LABELS:
                    leg1_failure = label
                    r.log(
                        f"R253-LEG1-FAILED phase={label} continuing_leg2=true error={result.get('error')}"
                    )
                    continue
                stop_reason = f"FIRST_FAILED_PHASE:{label}"
                break
        if leg1_failure and not stop_reason:
            stop_reason = f"LEG1_FAILED_CONTINUED_LEG2:{leg1_failure}"
        evaluation = evaluate(phases)
        terminal_report(phases, evaluation)
        status = (
            "COMPLETE"
            if not stop_reason and evaluation.get("status") == "EVALUATED"
            else (
                "VOID_AS_EXECUTED"
                if evaluation.get("status") == "VOID_AS_EXECUTED"
                else "GATE_FAIL"
            )
        )
        done_iso = r.iso_now()
        wall_elapsed = time.monotonic() - r.START_MONO
        active_elapsed = wall_elapsed - CARD_SLEEP_S
        r.log(
            f"R253-SESSION-DONE iso={done_iso} wall_elapsed_s={wall_elapsed:.6f} active_card_elapsed_s={active_elapsed:.6f} launcher_sleep_s={CARD_SLEEP_S:.6f} executed_phase_order={json.dumps(r.EXECUTED_PHASES)}"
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
        analysis["control_wheel_md5"] = "637ff91e27b1ed966bec41335bd6e674"
        analysis["launcher_sleep_s"] = CARD_SLEEP_S
        analysis["active_card_elapsed_s"] = active_elapsed
        analysis["wall_elapsed_s"] = wall_elapsed
        analysis["process_count"] = DESIGN_PROCESS_COUNT
        analysis["launch_schedule"] = launch_schedule()
        (r.ROOT / "analysis.json").write_text(
            json.dumps(analysis, indent=2, sort_keys=True) + "\n"
        )
        r.log(
            f"R253-RESULT {json.dumps({'status': status, 'error': stop_reason, 'wall_elapsed_s': wall_elapsed, 'active_card_elapsed_s': active_elapsed, 'phases': r.EXECUTED_PHASES}, sort_keys=True)}"
        )
        return 0 if status == "COMPLETE" else 1
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def main():
    exit_status = "VOID_AS_EXECUTED"
    try:
        opening_report()
        rc = _main()
        exit_status = "COMPLETE" if rc == 0 else exit_status
        return rc
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
        r.ROOT.mkdir(parents=True, exist_ok=True)
        r.SESSION_LOG = r.ROOT / "session.log"
        r.log(f"R253-FIRST-COMMAND-ERROR {error}")
        (r.ROOT / "first-command-error.txt").write_text(error + "\n")
        if not (r.ROOT / "analysis.json").exists():
            write_analysis(
                "GATE_FAIL",
                error,
                [],
                {"status": "NOT_RUN"},
                {"status": "NOT_EVALUATED"},
                None,
                None,
                0.0,
                None,
            )
        return 1
    finally:
        try:
            if r.SESSION_LOG is None:
                r.ROOT.mkdir(parents=True, exist_ok=True)
                r.SESSION_LOG = r.ROOT / "session.log"
            r.log(f"R253-SESSION-DONE exit_status={exit_status}")
        except Exception as exc:  # noqa: BLE001
            print(
                f"R253-SESSION-DONE exit_status={exit_status} log_error={type(exc).__name__}: {exc}",
                flush=True,
            )


if __name__ == "__main__":
    raise SystemExit(main())
