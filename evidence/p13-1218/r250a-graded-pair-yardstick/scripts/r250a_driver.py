#!/usr/bin/env python3
"""R250A yardstick/control/candidate/yardstick sequence on window A."""

import fcntl
import importlib.util
import json
import os
import subprocess
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "r250a_r242_base", SCRIPT_DIR / "r242_driver.py"
)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
answer_spec = importlib.util.spec_from_file_location(
    "r250a_answer_check", SCRIPT_DIR / "answer_check.py"
)
answer = importlib.util.module_from_spec(answer_spec)
answer_spec.loader.exec_module(answer)

WINDOW_A_DRIVER_MD5 = "827fc065c4d507d7549af16a45b98846"
CANDIDATE_WHEEL = "2c9dfd4e5611b5defd39e3d745d4c95d"
CANDIDATE_REPO = Path("/var/tmp/r230-lane")
CANDIDATE_PYROOT = CANDIDATE_REPO / "python"
CANDIDATE_HEAD = "17b7e4953e37187595d783d51704f4fb879998e1"
LOCK_PATH = Path("/var/tmp/gpu.lock.1")

r.ROOT = Path(os.environ.get("R250A_RUN_ROOT", "/var/tmp/r250a-runs"))
r.PROBE = Path(os.environ.get("R250A_PROBE", str(SCRIPT_DIR / "r115_probe.py")))
r.BANKED_FILE = Path(
    os.environ.get("R250A_BANKED_FILE", str(SCRIPT_DIR.parent / "banked-board.json"))
)
r.CAP_S = float(os.environ.get("R250A_CAP_S", "120"))
r.PHASE_CAP_S = float(os.environ.get("R250A_PHASE_CAP_S", "120"))
r.REFERENCE_FACE_MS = 101.778
r.PORT = int(os.environ.get("R250A_PORT", "59999"))

base_control_env = r.control_env


def our_env(label, arm, reps):
    env = base_control_env()
    env.update(
        {
            "R70_REPO": str(r.CONTROL_REPO),
            "R70_EXPECTED_SO_MD5": r.CONTROL_WHEEL,
            "R70_BINARY_SOURCE": "R250A_" + arm,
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
            "R250A_LABEL": label,
            "R250A_ARM": arm,
            "R250A_REGION": "A",
        }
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
            f"R250A-VRAM-SAMPLE phase={phase} sample={sample} pre_stop_free={pre_stop_free} free_bytes={free} target_occupants={json.dumps(snapshot.get('target_occupants', []), sort_keys=True)}"
        )
        equal_samples = equal_samples + 1 if previous == free else 0
        previous = free
        if sample >= 10 and equal_samples >= 5:
            break
        if sample < 50:
            time.sleep(0.2)
    settled = sample >= 10 and equal_samples >= 5
    r.log(
        f"R250A-VRAM-SETTLED phase={phase} samples={sample} pre_stop_free={pre_stop_free} free_bytes={snapshot.get('free_bytes') if snapshot else None} settled={int(settled)}"
    )
    if not settled:
        raise RuntimeError(f"VRAM_NOT_SETTLED:{phase}")
    return snapshot


r.poll_settled = poll_settled


def dry_run():
    commands = {
        "P1": r.reference_command(),
        "P2": r.our_command("P2"),
        "P3": r.our_command("P3"),
        "P4": r.reference_command(),
    }
    snapshot = r.device_snapshot()
    for phase, command in commands.items():
        r.log(
            f"R250A-DRY-RUN phase={phase} command={json.dumps(command)} reference_server_md5={r.REFERENCE_SERVER_MD5} gguf_md5={r.GGUF_MD5} control_wheel_md5={r.CONTROL_WHEEL} candidate_wheel_md5={CANDIDATE_WHEEL} window_a_driver={r.PROBE} window_a_driver_md5={WINDOW_A_DRIVER_MD5}"
        )
    r.log(f"R250A-DRY-RUN-DEVICE {json.dumps(snapshot, sort_keys=True)}")
    free = snapshot.get("free_bytes")
    status, error = "PASS", None
    if not isinstance(free, int) or free < r.MEMORY_FLOOR_BYTES:
        status = "STOP_DEVICE_FLOOR"
        error = f"DEVICE_FLOOR:{free}"
    elif snapshot.get("target_occupants"):
        status = "STOP_FOREIGN_OCCUPANT"
        error = f"TARGET_OCCUPANTS:{json.dumps(snapshot['target_occupants'], sort_keys=True)}"
    return {
        "status": status,
        "error": error,
        "commands": commands,
        "reference_server_md5": r.REFERENCE_SERVER_MD5,
        "gguf_md5": r.GGUF_MD5,
        "control_wheel_md5": r.CONTROL_WHEEL,
        "candidate_wheel_md5": CANDIDATE_WHEEL,
        "window_a_driver": str(r.PROBE),
        "window_a_driver_md5": WINDOW_A_DRIVER_MD5,
        "resolved_interpreter": str(r.PY),
        "prompt_n": 978,
        "configuration_deviation": "--ctx-size 2048 -cram 512",
        "device_pre_session": snapshot,
    }


def evaluate(phases):
    by_label = {item["label"]: item for item in phases}
    if set(by_label) != {"P1", "P2", "P3", "P4"} or any(
        item.get("status") != "COMPLETE" for item in phases
    ):
        return {"status": "NOT_EVALUATED"}
    values = {label: by_label[label].get("median_ms") for label in by_label}
    if not all(isinstance(value, (int, float)) for value in values.values()):
        return {"status": "NOT_EVALUATED"}
    p1, p2, p3, p4 = (values[label] for label in ("P1", "P2", "P3", "P4"))
    bracket_delta = abs(p4 - p1) / p1 if p1 else None
    steady = bracket_delta is not None and bracket_delta <= 0.01
    in_band = 131.9404 <= p2 <= 138.8661
    grade_met = p3 <= 127.2232
    paired_gain = p2 - p3
    gain_close = abs(paired_gain - 10.99) <= 2.0
    spreads = [by_label[label].get("spread_ms") for label in by_label]
    numeric_spreads = [value for value in spreads if isinstance(value, (int, float))]
    scatter = max(numeric_spreads) if numeric_spreads else None
    margin = abs(p3 - 127.2232)
    unresolved = scatter is not None and margin < scatter
    reads = {
        "a": {
            "condition_met": steady,
            "outcome": "YARDSTICK_BRACKET_STABLE" if steady else "MILLISECONDS_ONLY",
        },
        "b": {
            "condition_met": in_band,
            "outcome": "P3_GRADEABLE" if in_band else "OFF_BAND_MILLISECONDS_ONLY",
        },
        "c": {
            "condition_met": grade_met,
            "outcome": "GATE_MET" if grade_met else "MILLISECOND_SHORTFALL",
        },
        "d": {
            "condition_met": unresolved,
            "outcome": "UNRESOLVED" if unresolved else "SCATTER_DISCLOSED",
        },
        "e": {"condition_met": False, "outcome": "NOT_EVALUATED"},
        "f": {"condition_met": False, "outcome": "NOT_MET"},
    }
    return {
        "status": "EVALUATED",
        "reads": reads,
        "P1_median_ms": p1,
        "P2_median_ms": p2,
        "P3_median_ms": p3,
        "P4_median_ms": p4,
        "yardstick_delta_fraction": bracket_delta,
        "control_in_bank_state": in_band,
        "gate_gate_met": grade_met,
        "candidate_shortfall_ms": max(0.0, p3 - 127.2232),
        "paired_gain_ms": paired_gain,
        "paired_gain_within_2ms": gain_close,
        "within_arm_scatter_ms": scatter,
        "gate_decision": (
            "UNRESOLVED" if unresolved else ("MET" if grade_met else "NOT_MET")
        ),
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
        "session_label": "R250A",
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

    lines = [f"R250A-OPENING lock_path={LOCK_PATH}"]
    try:
        with LOCK_PATH.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            handle.write("r250a-graded-pair-yardstick\n")
            handle.flush()
        lines.append(f"R250A-LOCK-APPEND status=SUCCEEDED lock_path={LOCK_PATH}")
    except Exception as exc:
        lines.append(
            f"R250A-LOCK-APPEND status=FAILED lock_path={LOCK_PATH} error={type(exc).__name__}: {exc}"
        )
        print("\n".join(lines), flush=True)
        raise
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
                f"R250A-{label} rc={proc.returncode}\n{(proc.stdout + proc.stderr).strip()}"
            )
        except Exception as exc:  # noqa: BLE001
            lines.append(f"R250A-{label} error={type(exc).__name__}: {exc}")
    print("\n".join(lines), flush=True)
    Path(os.environ.get("R250A_OPENING_LOG", "/var/tmp/r250a-opening.log")).write_text(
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
    ids = payload["ids"]
    r.ROOT.mkdir(parents=True)
    r.SESSION_LOG = r.ROOT / "session.log"
    r.log(
        f"R250A-IDENTITY-GATE prompt_n={payload['prompt_tokens']} prompt_sha256={payload['prompt_sha256']}"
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
        r.log(
            f"R250A-RESULT {json.dumps({'status': dry['status'], 'error': dry.get('error')}, sort_keys=True)}"
        )
        return 1
    if os.environ.get("R250A_DRY_RUN_ONLY") == "1":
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
        r.log("R250A-DRY-RUN-PASS")
        return 0
    r.START_ISO = r.iso_now()
    r.START_MONO = time.monotonic()
    r.EXECUTED_PHASES.clear()
    run_plan = {
        "start_iso": r.START_ISO,
        "cap_s": r.CAP_S,
        "phase_cap_s": r.PHASE_CAP_S,
        "executed_phase_order": ["P1", "P2", "P3", "P4"],
        "reference_server_md5": r.REFERENCE_SERVER_MD5,
        "gguf_md5": r.GGUF_MD5,
        "control_wheel_md5": r.CONTROL_WHEEL,
        "candidate_wheel_md5": CANDIDATE_WHEEL,
        "control_head": r.CONTROL_HEAD,
        "candidate_head": CANDIDATE_HEAD,
        "window_a_driver": str(r.PROBE),
        "window_a_driver_md5": WINDOW_A_DRIVER_MD5,
        "prompt_sha256": payload["prompt_sha256"],
        "prompt_n": 978,
        "reference_warmups_discarded": 3,
        "reference_measured_repetitions": 11,
        "our_warmups_discarded": 1,
        "our_steady_repetitions": 9,
        "configuration_deviation": "--ctx-size 2048 -cram 512",
        "bank_range_ms": [131.9404, 138.8661],
        "grade_line_ms": 127.2232,
        "memory_floor_bytes": r.MEMORY_FLOOR_BYTES,
        "occupant_scope": "TARGET_CARD_ONLY",
        "lock_path": str(LOCK_PATH),
        "cause_line": "CAUSE=UNNAMED",
    }
    (r.ROOT / "run-plan.json").write_text(
        json.dumps(run_plan, indent=2, sort_keys=True) + "\n"
    )
    pre = r.guard("pre-arm")
    r.log(f"R250A-PRE-ARM-OCCUPANTS {json.dumps(pre, sort_keys=True)}")
    r.poll_settled("pre-arm", pre.get("free_bytes"))
    lock = LOCK_PATH.open("a")
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("GPU_LOCK")
        lock.write("r250a-graded-pair-yardstick\n")
        lock.flush()
        r.log(
            f"R250A-SESSION-START iso={r.START_ISO} cap_s={r.CAP_S} phase_cap_s={r.PHASE_CAP_S} executed_phase_order=P1,P2,P3,P4"
        )
        phases = []
        stop_reason = None
        control_repo, control_pyroot, control_wheel, control_head = (
            r.CONTROL_REPO,
            r.CONTROL_PYROOT,
            r.CONTROL_WHEEL,
            r.CONTROL_HEAD,
        )
        for label in ("P1", "P2", "P3", "P4"):
            if r.remaining() <= 0:
                stop_reason = "CARD_HARD_STOP"
                break
            r.EXECUTED_PHASES.append(label)
            if label in ("P1", "P4"):
                result = r.reference_phase(label, ids, 3, 11)
            else:
                if label == "P2":
                    (
                        r.CONTROL_REPO,
                        r.CONTROL_PYROOT,
                        r.CONTROL_WHEEL,
                        r.CONTROL_HEAD,
                    ) = (
                        control_repo,
                        control_pyroot,
                        control_wheel,
                        control_head,
                    )
                    arm = "control"
                else:
                    (
                        r.CONTROL_REPO,
                        r.CONTROL_PYROOT,
                        r.CONTROL_WHEEL,
                        r.CONTROL_HEAD,
                    ) = (
                        CANDIDATE_REPO,
                        CANDIDATE_PYROOT,
                        CANDIDATE_WHEEL,
                        CANDIDATE_HEAD,
                    )
                    arm = "candidate"
                result = r.our_phase(label, arm, 10, 9)
                if (
                    answer.answer_bad(result)
                    and result.get("identity", {}).get("status") == "MATCH"
                ):
                    r.log(
                        f"R250A-ANSWER-IDENTITY-MISMATCH phase={label} evaluator={json.dumps(answer.comparison_lines(result), sort_keys=True)} identity={json.dumps(result.get('identity'), sort_keys=True)}"
                    )
                    stop_reason = f"ANSWER_CHECK_FAIL:{label}"
                    phases.append(result)
                    break
            phases.append(result)
            if result.get("status") != "COMPLETE":
                stop_reason = f"FIRST_FAILED_PHASE:{label}"
                break
        final_settled = None
        if not stop_reason:
            try:
                final_settled = r.poll_settled(
                    "session-teardown",
                    phases[-1].get("device_settled", {}).get("free_bytes"),
                )
            except Exception as exc:  # noqa: BLE001
                stop_reason = f"FINAL_VRAM:{exc}"
        evaluation = evaluate(phases)
        status = (
            "COMPLETE"
            if not stop_reason and evaluation.get("status") == "EVALUATED"
            else "GATE_FAIL"
        )
        done_iso = r.iso_now()
        elapsed = time.monotonic() - r.START_MONO
        r.log(
            f"R250A-SESSION-DONE iso={done_iso} elapsed_s={elapsed:.6f} executed_phase_order={json.dumps(r.EXECUTED_PHASES)}"
        )
        write_analysis(
            status,
            stop_reason,
            phases,
            dry,
            evaluation,
            r.START_ISO,
            done_iso,
            elapsed,
            stop_reason,
            final_settled,
        )
        r.log(
            f"R250A-RESULT {json.dumps({'status': status, 'error': stop_reason, 'elapsed_s': elapsed, 'phases': r.EXECUTED_PHASES}, sort_keys=True)}"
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
        r.log(f"R250A-FIRST-COMMAND-ERROR {error}")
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
