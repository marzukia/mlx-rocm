#!/usr/bin/env python3
"""R252 redirect-off/on instrument-state control on window A."""

import fcntl
import importlib.util
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "r252_r242_base", SCRIPT_DIR / "r242_driver.py"
)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
answer_spec = importlib.util.spec_from_file_location(
    "r252_answer_check", SCRIPT_DIR / "answer_check.py"
)
answer = importlib.util.module_from_spec(answer_spec)
answer_spec.loader.exec_module(answer)

WINDOW_A_DRIVER_MD5 = "827fc065c4d507d7549af16a45b98846"
CANDIDATE_WHEEL = "2c9dfd4e5611b5defd39e3d745d4c95d"
CANDIDATE_REPO = Path("/var/tmp/r230-lane")
CANDIDATE_PYROOT = CANDIDATE_REPO / "python"
CANDIDATE_HEAD = "17b7e4953e37187595d783d51704f4fb879998e1"
LOCK_PATH = Path("/var/tmp/gpu.lock.1")
CACHE_ROOT = Path("/var/tmp/r252-cache")
REFERENCE_CWD = Path("/var/tmp/r252-reference-cwd")
XDG_CACHE = Path("/var/tmp/r252-xdg-cache")
HF_HOME = Path("/var/tmp/r252-hf-home")
HF_HUB_CACHE = Path("/var/tmp/r252-hf-cache")
BRACKET_MISSING = False

r.ROOT = Path(os.environ.get("R252_RUN_ROOT", "/var/tmp/r252-runs"))
r.PROBE = Path(os.environ.get("R252_PROBE", str(SCRIPT_DIR / "r115_probe.py")))
r.BANKED_FILE = Path(
    os.environ.get("R252_BANKED_FILE", str(SCRIPT_DIR.parent / "banked-board.json"))
)
r.CAP_S = float(os.environ.get("R252_CAP_S", "120"))
r.PHASE_CAP_S = float(os.environ.get("R252_PHASE_CAP_S", "120"))
r.REFERENCE_FACE_MS = 101.778
r.PORT = int(os.environ.get("R252_PORT", "59999"))

base_control_env = r.control_env
INHERITED_ENV = base_control_env()
ENV_DIFF_BY_LABEL = {}


def our_env(label, arm, reps):
    env = base_control_env()
    env.update(
        {
            "R70_REPO": str(r.CONTROL_REPO),
            "R70_EXPECTED_SO_MD5": r.CONTROL_WHEEL,
            "R70_BINARY_SOURCE": "R252_" + arm,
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
            "R252_LABEL": label,
            "R252_ARM": arm,
            "R252_REGION": "A",
        }
    )
    if label == "E2":
        env.update(
            {
                "LLAMA_CACHE": str(CACHE_ROOT),
                "XDG_CACHE_HOME": str(XDG_CACHE),
                "HF_HOME": str(HF_HOME),
                "HF_HUB_CACHE": str(HF_HUB_CACHE),
            }
        )
    else:
        for key in ("LLAMA_CACHE", "HF_HOME", "HF_HUB_CACHE"):
            env.pop(key, None)
        env["XDG_CACHE_HOME"] = "/var/tmp/cache"
    keys = ("TMPDIR", "XDG_CACHE_HOME", "HF_HOME", "LLAMA_CACHE", "PYTHONPATH")
    diff = {
        key: {"inherited": INHERITED_ENV.get(key), "resolved": env.get(key)}
        for key in keys
    }
    ENV_DIFF_BY_LABEL[label] = diff
    r.log(
        f"R252-ENV-DIFF phase={label} redirect={'ON' if label == 'E2' else 'OFF'} diff={json.dumps(diff, sort_keys=True)}"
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
            f"R252-VRAM-SAMPLE phase={phase} sample={sample} pre_stop_free={pre_stop_free} free_bytes={free} target_occupants={json.dumps(snapshot.get('target_occupants', []), sort_keys=True)}"
        )
        equal_samples = equal_samples + 1 if previous == free else 0
        previous = free
        if sample >= 10 and equal_samples >= 5:
            break
        if sample < 50:
            time.sleep(0.2)
    settled = sample >= 10 and equal_samples >= 5
    r.log(
        f"R252-VRAM-SETTLED phase={phase} samples={sample} pre_stop_free={pre_stop_free} free_bytes={snapshot.get('free_bytes') if snapshot else None} settled={int(settled)}"
    )
    if not settled:
        raise RuntimeError(f"VRAM_NOT_SETTLED:{phase}")
    return snapshot


r.poll_settled = poll_settled
base_our_phase = r.our_phase


def our_phase_with_witness(label, arm, reps, steady_required):
    with LOCK_PATH.open("a") as handle:
        handle.write(f"r252-phase-{label}\n")
        handle.flush()
    r.log(f"R252-LOCK-APPEND status=SUCCEEDED phase={label} lock={LOCK_PATH}")
    pre = r.guard(label + "-pre-arm")
    r.log(f"R252-PRE-ARM-OCCUPANTS phase={label} {json.dumps(pre, sort_keys=True)}")
    r.poll_settled(label + "-pre-arm", pre.get("free_bytes"))
    return base_our_phase(label, arm, reps, steady_required)


r.our_phase = our_phase_with_witness


def dry_run():
    labels = ("E1", "E2", "E3", "E1b")
    commands = {label: r.our_command(label) for label in labels}
    environment_diffs = {}
    control_repo, control_pyroot, control_wheel, control_head = (
        r.CONTROL_REPO,
        r.CONTROL_PYROOT,
        r.CONTROL_WHEEL,
        r.CONTROL_HEAD,
    )
    for label, arm in (
        ("E1", "control"),
        ("E2", "control"),
        ("E3", "candidate"),
        ("E1b", "control"),
    ):
        if arm == "candidate":
            r.CONTROL_REPO, r.CONTROL_PYROOT, r.CONTROL_WHEEL, r.CONTROL_HEAD = (
                CANDIDATE_REPO,
                CANDIDATE_PYROOT,
                CANDIDATE_WHEEL,
                CANDIDATE_HEAD,
            )
        else:
            r.CONTROL_REPO, r.CONTROL_PYROOT, r.CONTROL_WHEEL, r.CONTROL_HEAD = (
                control_repo,
                control_pyroot,
                control_wheel,
                control_head,
            )
        our_env(label, arm, 10)
        environment_diffs[label] = ENV_DIFF_BY_LABEL[label]
    r.CONTROL_REPO, r.CONTROL_PYROOT, r.CONTROL_WHEEL, r.CONTROL_HEAD = (
        control_repo,
        control_pyroot,
        control_wheel,
        control_head,
    )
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
    for label, command in commands.items():
        r.log(
            f"R252-DRY-RUN phase={label} command={json.dumps(command)} control_wheel_md5={r.CONTROL_WHEEL} candidate_wheel_md5={CANDIDATE_WHEEL} window_a_driver={r.PROBE} window_a_driver_md5={WINDOW_A_DRIVER_MD5} environment_diff={json.dumps(environment_diffs[label], sort_keys=True)}"
        )
    r.log(f"R252-DRY-RUN-DEVICE {json.dumps(snapshot, sort_keys=True)}")
    return {
        "status": status,
        "error": error,
        "commands": commands,
        "environment_diffs": environment_diffs,
        "control_wheel_md5": r.CONTROL_WHEEL,
        "candidate_wheel_md5": CANDIDATE_WHEEL,
        "window_a_driver": str(r.PROBE),
        "window_a_driver_md5": WINDOW_A_DRIVER_MD5,
        "resolved_interpreter": str(r.PY),
        "prompt_n": 978,
        "device_pre_session": snapshot,
    }


def evaluate(phases):
    by_label = {item["label"]: item for item in phases}
    required = ("E1", "E2", "E3")
    if any(label not in by_label for label in required) or any(
        by_label[label].get("status") != "COMPLETE" for label in required
    ):
        return {"status": "EVALUATED_WITH_ARM_FAILURE"}

    def values(label):
        item = by_label[label]
        walls = [
            value
            for value in item.get("walls_ms", [])
            if isinstance(value, (int, float))
        ]
        median = item.get("median_ms")
        se = statistics.stdev(walls) / (len(walls) ** 0.5) if len(walls) > 1 else 0.0
        return median, se, (max(walls) - min(walls)) if walls else None

    e1, se1, range1 = values("E1")
    e2, se2, _range2 = values("E2")
    e3, se3, _range3 = values("E3")
    if not all(isinstance(value, (int, float)) for value in (e1, e2, e3)):
        return {"status": "EVALUATED_WITH_ARM_FAILURE"}
    delta = abs(e2 - e1)
    read_a = delta >= 2.0 and delta > se1 and delta > se2
    read_b = abs(e2 - e1) / e1 <= 0.02 if e1 else False
    e1b_present = "E1b" in by_label and by_label["E1b"].get("status") == "COMPLETE"
    if e1b_present:
        e1b, seb1, range1b = values("E1b")
        scatter = max(value for value in (range1, range1b) if value is not None)
        read_c = abs(e1b - e1) > scatter
    else:
        e1b, seb1, range1b, scatter, read_c = None, None, None, None, False
    line = 127.2232
    margin = line - e3
    three_se = 3 * se3
    if margin > three_se:
        e3_decision = "PASS"
    elif margin < -three_se:
        e3_decision = "FAIL"
    else:
        e3_decision = "UNRESOLVED"
    control_medians = [e1, e2] + ([e1b] if e1b_present else [])
    controls_in_band = all(131.9404 <= value <= 138.8661 for value in control_medians)
    grade_eligible = read_a and not read_c and controls_in_band
    final_decision = e3_decision if grade_eligible else "UNRESOLVED"
    reads = {
        "a": {
            "condition_met": read_a,
            "outcome": (
                "MITIGATION_MOVED_WALL_E3_GRADED"
                if read_a
                else "MITIGATION_DID_NOT_MOVE_WALL"
            ),
        },
        "b": {
            "condition_met": read_b,
            "outcome": "ENVIRONMENT_NOT_CAUSE" if read_b else "ENVIRONMENT_DIFFERS",
        },
        "c": {
            "condition_met": read_c,
            "outcome": (
                "NO_GRADE_UNTIL_IN_BAND_CONTROL"
                if read_c
                else (
                    "SCATTER_WITHIN_PUBLISHED_RANGE" if e1b_present else "E1B_NOT_RUN"
                )
            ),
        },
        "d": {"condition_met": True, "outcome": "E3_MINUS_E1_DERIVED"},
    }
    return {
        "status": "EVALUATED",
        "reads": reads,
        "E1_median_ms": e1,
        "E2_median_ms": e2,
        "E3_median_ms": e3,
        "E1b_median_ms": e1b,
        "E1_standard_error_ms": se1,
        "E2_standard_error_ms": se2,
        "E3_standard_error_ms": se3,
        "E1b_standard_error_ms": seb1,
        "E1_E2_absolute_difference_ms": delta,
        "E1_E2_relative_difference": abs(e2 - e1) / e1 if e1 else None,
        "E1_E1b_absolute_difference_ms": abs(e1b - e1) if e1b_present else None,
        "published_scatter_ms": scatter,
        "E3_minus_E1_paired_difference_ms": e3 - e1,
        "paired_protocol": "E3_MINUS_E1_REDIRECT_OFF_MATCHED_9_REPS",
        "grade_line_ms": line,
        "E3_margin_ms": margin,
        "E3_three_standard_errors_ms": three_se,
        "E3_raw_decision": e3_decision,
        "controls_in_band": controls_in_band,
        "grade_eligible": grade_eligible,
        "final_decision": final_decision,
        "publication": "GRADEABLE" if grade_eligible else "MILLISECONDS_ONLY",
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
        "session_label": "R252",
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
    import subprocess

    lines = [f"R252-OPENING lock_path={LOCK_PATH}"]
    try:
        with LOCK_PATH.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            handle.write("r252-pair-repeats\n")
            handle.flush()
        lines.append(f"R252-LOCK-APPEND status=SUCCEEDED lock_path={LOCK_PATH}")
    except Exception as exc:
        lines.append(
            f"R252-LOCK-APPEND status=FAILED lock_path={LOCK_PATH} error={type(exc).__name__}: {exc}"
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
    lines.append("R252-CACHE-PATHS " + json.dumps(cache_paths, sort_keys=True))
    print("\n".join(lines), flush=True)
    printed_count = len(lines)
    pre = r.guard("pre-arm")
    r.log(f"R252-PRE-ARM-OCCUPANTS {json.dumps(pre, sort_keys=True)}")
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
                f"R252-{label} rc={proc.returncode}\n{(proc.stdout + proc.stderr).strip()}"
            )
        except Exception as exc:  # noqa: BLE001
            lines.append(f"R252-{label} error={type(exc).__name__}: {exc}")
    print("\n".join(lines[printed_count:]), flush=True)
    Path(os.environ.get("R252_OPENING_LOG", "/var/tmp/r252-opening.log")).write_text(
        "\n".join(lines) + "\n"
    )


def _main():
    r.preflight()
    if r.md5_file(r.PROBE) != WINDOW_A_DRIVER_MD5:
        raise RuntimeError("WINDOW_A_DRIVER_MD5_MISMATCH")
    if r.md5_file(CANDIDATE_PYROOT / "mlx/lib/libmlx.so") != CANDIDATE_WHEEL:
        raise RuntimeError("CANDIDATE_WHEEL_MISMATCH")
    candidate_head = subprocess.check_output(
        ["git", "-C", str(CANDIDATE_REPO), "rev-parse", "HEAD"], text=True
    ).strip()
    if (
        candidate_head != CANDIDATE_HEAD
        or subprocess.check_output(
            ["git", "-C", str(CANDIDATE_REPO), "status", "--porcelain"], text=True
        ).strip()
    ):
        raise RuntimeError(f"CANDIDATE_SOURCE_STATE_MISMATCH actual={candidate_head}")
    r.BANKED = json.loads(r.BANKED_FILE.read_text())
    payload = r.prompt_ids()
    r.ROOT.mkdir(parents=True)
    r.SESSION_LOG = r.ROOT / "session.log"
    r.log(
        f"R252-IDENTITY-GATE prompt_n={payload['prompt_tokens']} prompt_sha256={payload['prompt_sha256']}"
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
    if os.environ.get("R252_DRY_RUN_ONLY") == "1":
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
        r.log("R252-DRY-RUN-PASS")
        return 0
    r.START_ISO = r.iso_now()
    r.START_MONO = time.monotonic()
    r.EXECUTED_PHASES.clear()
    run_plan = {
        "start_iso": r.START_ISO,
        "cap_s": r.CAP_S,
        "phase_cap_s": r.PHASE_CAP_S,
        "executed_phase_order": ["E1", "E2", "E3", "E1b"],
        "control_wheel_md5": r.CONTROL_WHEEL,
        "candidate_wheel_md5": CANDIDATE_WHEEL,
        "control_head": r.CONTROL_HEAD,
        "candidate_head": CANDIDATE_HEAD,
        "window_a_driver": str(r.PROBE),
        "window_a_driver_md5": WINDOW_A_DRIVER_MD5,
        "prompt_sha256": payload["prompt_sha256"],
        "prompt_n": 978,
        "our_warmups_discarded": 1,
        "our_steady_repetitions": 9,
        "lock_path": str(LOCK_PATH),
        "environment_diffs": dry["environment_diffs"],
        "grade_line_ms": 127.2232,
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
        lock.write("r252-env-state-control\n")
        lock.flush()
        r.log(
            f"R252-SESSION-START iso={r.START_ISO} cap_s={r.CAP_S} phase_cap_s={r.PHASE_CAP_S} executed_phase_order=E1,E2,E3,E1b"
        )
        phases = []
        stop_reason = None
        control_repo, control_pyroot, control_wheel, control_head = (
            r.CONTROL_REPO,
            r.CONTROL_PYROOT,
            r.CONTROL_WHEEL,
            r.CONTROL_HEAD,
        )
        for label in ("E1", "E2", "E3", "E1b"):
            if r.remaining() <= 0:
                break
            r.EXECUTED_PHASES.append(label)
            if label in ("E1", "E2", "E1b"):
                r.CONTROL_REPO, r.CONTROL_PYROOT, r.CONTROL_WHEEL, r.CONTROL_HEAD = (
                    control_repo,
                    control_pyroot,
                    control_wheel,
                    control_head,
                )
                arm = "control"
            else:
                r.CONTROL_REPO, r.CONTROL_PYROOT, r.CONTROL_WHEEL, r.CONTROL_HEAD = (
                    CANDIDATE_REPO,
                    CANDIDATE_PYROOT,
                    CANDIDATE_WHEEL,
                    CANDIDATE_HEAD,
                )
                arm = "candidate"
            result = r.our_phase(label, arm, 10, 9)
            phases.append(result)
            if (
                answer.answer_bad(result)
                and result.get("identity", {}).get("status") == "MATCH"
            ):
                r.log(
                    f"R252-ANSWER-IDENTITY-MISMATCH phase={label} evaluator={json.dumps(answer.comparison_lines(result), sort_keys=True)} identity={json.dumps(result.get('identity'), sort_keys=True)}"
                )
                stop_reason = f"ANSWER_CHECK_FAIL:{label}"
                break
            if result.get("status") != "COMPLETE":
                stop_reason = f"FIRST_FAILED_PHASE:{label}"
                break
        evaluation = evaluate(phases)
        status = (
            "COMPLETE"
            if not stop_reason and evaluation.get("status") == "EVALUATED"
            else "GATE_FAIL"
        )
        done_iso = r.iso_now()
        elapsed = time.monotonic() - r.START_MONO
        r.log(
            f"R252-SESSION-DONE iso={done_iso} elapsed_s={elapsed:.6f} executed_phase_order={json.dumps(r.EXECUTED_PHASES)}"
        )
        analysis = write_analysis(
            status,
            stop_reason,
            phases,
            dry,
            evaluation,
            r.START_ISO,
            done_iso,
            elapsed,
            stop_reason,
        )
        analysis["environment_diffs"] = dry["environment_diffs"]
        analysis["lock_path"] = str(LOCK_PATH)
        analysis["control_wheel_md5"] = "637ff91e27b1ed966bec41335bd6e674"
        analysis["candidate_wheel_md5"] = CANDIDATE_WHEEL
        analysis["grade_line_ms"] = 127.2232
        (r.ROOT / "analysis.json").write_text(
            json.dumps(analysis, indent=2, sort_keys=True) + "\n"
        )
        r.log(
            f"R252-RESULT {json.dumps({'status': status, 'error': stop_reason, 'elapsed_s': elapsed, 'phases': r.EXECUTED_PHASES}, sort_keys=True)}"
        )
        return 0 if status == "COMPLETE" else 1
    finally:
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
        r.log(f"R252-FIRST-COMMAND-ERROR {error}")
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


if __name__ == "__main__":
    raise SystemExit(main())
