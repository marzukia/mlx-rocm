#!/usr/bin/env python3
"""R246 sequential reference/control/reference yardstick on window A."""

import fcntl
import importlib.util
import json
import os
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "r246_r242_base", SCRIPT_DIR / "r242_driver.py"
)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)

WINDOW_A_DRIVER_MD5 = "827fc065c4d507d7549af16a45b98846"

r.ROOT = Path(os.environ.get("R246_RUN_ROOT", "/var/tmp/r246-runs"))
r.PROBE = Path(os.environ.get("R246_PROBE", str(SCRIPT_DIR / "r115_probe.py")))
r.BANKED_FILE = Path(
    os.environ.get("R246_BANKED_FILE", str(SCRIPT_DIR.parent / "banked-board.json"))
)
r.CAP_S = float(os.environ.get("R246_CAP_S", "240"))
r.PHASE_CAP_S = float(os.environ.get("R246_PHASE_CAP_S", "120"))
r.REFERENCE_FACE_MS = 101.778
r.PORT = int(os.environ.get("R246_PORT", "59999"))

base_control_env = r.control_env


def our_env():
    env = base_control_env()
    env.update(
        {
            "R70_REPO": str(r.CONTROL_REPO),
            "R70_EXPECTED_SO_MD5": r.CONTROL_WHEEL,
            "R70_BINARY_SOURCE": "R246_O",
            "R70_REPS": "22",
            "R70_OUTPUT_GATE": "1",
            "R70_REQUIRE_RESIDENCY": "0",
            "MLX_ROCM_QMM_PATH_TRACE": "1",
            "MLX_ROCM_LAYOUT_FUSED_STAGING": "1",
            "R40R_PROBE_PATH": str(r.PROBE),
            "R115_TIMER_ARM": "1",
            "R89_PYROOT": str(
                r.AHOME / ".venvs/mlx-rocm-p13/lib/python3.14/site-packages"
            ),
            "R246_LABEL": "O",
            "R246_REGION": "A",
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
            f"R246-VRAM-SAMPLE phase={phase} sample={sample} pre_stop_free={pre_stop_free} free_bytes={free} target_occupants={json.dumps(snapshot.get('target_occupants', []), sort_keys=True)}"
        )
        equal_samples = equal_samples + 1 if previous == free else 0
        previous = free
        if sample >= 10 and equal_samples >= 5:
            break
        if sample < 50:
            time.sleep(0.2)
    settled = sample >= 10 and equal_samples >= 5
    r.log(
        f"R246-VRAM-SETTLED phase={phase} samples={sample} pre_stop_free={pre_stop_free} free_bytes={snapshot.get('free_bytes') if snapshot else None} settled={int(settled)}"
    )
    if not settled:
        raise RuntimeError(f"VRAM_NOT_SETTLED:{phase}")
    return snapshot


r.poll_settled = poll_settled


def dry_run():
    commands = {
        "R1": r.reference_command(),
        "O": r.our_command(),
        "R2": r.reference_command(),
    }
    snapshot = r.device_snapshot()
    for phase, command in commands.items():
        r.log(
            f"R246-DRY-RUN phase={phase} command={json.dumps(command)} reference_server_md5={r.REFERENCE_SERVER_MD5} gguf_md5={r.GGUF_MD5} control_wheel_md5={r.CONTROL_WHEEL} window_a_driver={r.PROBE} window_a_driver_md5={WINDOW_A_DRIVER_MD5}"
        )
    r.log(f"R246-DRY-RUN-DEVICE {json.dumps(snapshot, sort_keys=True)}")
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
        "window_a_driver": str(r.PROBE),
        "window_a_driver_md5": WINDOW_A_DRIVER_MD5,
        "resolved_interpreter": str(r.PY),
        "prompt_n": 978,
        "configuration_deviation": "--ctx-size 2048 -cram 512",
        "device_pre_session": snapshot,
    }


def evaluate(phases):
    by_label = {item["label"]: item for item in phases}
    if set(by_label) != {"R1", "O", "R2"} or any(
        item.get("status") != "COMPLETE" for item in phases
    ):
        return {"status": "NOT_EVALUATED"}
    r1 = by_label["R1"].get("median_ms")
    our = by_label["O"].get("median_ms")
    r2 = by_label["R2"].get("median_ms")
    if not all(isinstance(value, (int, float)) for value in (r1, our, r2)):
        return {"status": "NOT_EVALUATED"}
    anchor = r.REFERENCE_FACE_MS
    bank_low = r.BANK_LOW_MS
    bank_high = r.BANK_HIGH_MS
    reference_inside = all(abs(value - anchor) / anchor <= 0.05 for value in (r1, r2))
    reference_above = all(value >= anchor * 1.05 for value in (r1, r2))
    reference_off = not reference_inside
    our_slow = our >= bank_high * 1.05
    our_on_bank = bank_low <= our <= bank_high
    bracket_disagree = abs(r2 - r1) / r1 > 0.03
    conditions = {
        "a": reference_inside and our_slow,
        "b": reference_above and our_slow,
        "c": reference_off and our_on_bank,
        "d": bracket_disagree,
    }
    reads = {
        "a": {
            "condition_met": conditions["a"],
            "outcome": (
                "SHIFT_INSIDE_OUR_WINDOW_A_PATH" if conditions["a"] else "NOT_MET"
            ),
        },
        "b": {
            "condition_met": conditions["b"],
            "outcome": (
                "SURROUNDING_STATE_MOVES_BOTH_ENGINES" if conditions["b"] else "NOT_MET"
            ),
        },
        "c": {
            "condition_met": conditions["c"],
            "outcome": "VEHICLE_OFF" if conditions["c"] else "NOT_MET",
        },
        "d": {
            "condition_met": conditions["d"],
            "outcome": (
                "REFERENCE_BRACKET_NOT_REPEATABLE" if conditions["d"] else "NOT_MET"
            ),
        },
    }
    return {
        "status": "EVALUATED",
        "reads": reads,
        "defect_verdict": (
            "INSTRUMENT_FINDING_FIRST" if bracket_disagree else "NOT_ASSIGNED"
        ),
        "reference_anchor_ms": anchor,
        "bank_range_ms": [bank_low, bank_high],
        "our_slow_threshold_ms": bank_high * 1.05,
        "R1_median_ms": r1,
        "O_median_ms": our,
        "R2_median_ms": r2,
        "reference_bracket_delta_ms": abs(r2 - r1),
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
        "session_label": "R246",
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


def main():
    r.preflight()
    if r.md5_file(r.PROBE) != WINDOW_A_DRIVER_MD5:
        raise RuntimeError("WINDOW_A_DRIVER_MD5_MISMATCH")
    r.BANKED = json.loads(r.BANKED_FILE.read_text())
    payload = r.prompt_ids()
    ids = payload["ids"]
    r.ROOT.mkdir(parents=True)
    r.SESSION_LOG = r.ROOT / "session.log"
    r.log(
        f"R246-IDENTITY-GATE prompt_n={payload['prompt_tokens']} prompt_sha256={payload['prompt_sha256']}"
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
            f"R246-RESULT {json.dumps({'status': dry['status'], 'error': dry.get('error')}, sort_keys=True)}"
        )
        return 1
    if os.environ.get("R246_DRY_RUN_ONLY") == "1":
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
        r.log("R246-DRY-RUN-PASS")
        return 0
    r.START_ISO = r.iso_now()
    r.START_MONO = time.monotonic()
    r.EXECUTED_PHASES.clear()
    run_plan = {
        "start_iso": r.START_ISO,
        "cap_s": r.CAP_S,
        "phase_cap_s": r.PHASE_CAP_S,
        "executed_phase_order": ["R1", "O", "R2"],
        "reference_server_md5": r.REFERENCE_SERVER_MD5,
        "gguf_md5": r.GGUF_MD5,
        "control_wheel_md5": r.CONTROL_WHEEL,
        "control_head": r.CONTROL_HEAD,
        "window_a_driver": str(r.PROBE),
        "window_a_driver_md5": WINDOW_A_DRIVER_MD5,
        "prompt_sha256": payload["prompt_sha256"],
        "prompt_n": 978,
        "reference_warmups_discarded": 3,
        "reference_measured_repetitions": 11,
        "our_warmups_discarded": 1,
        "our_steady_repetitions": 21,
        "configuration_deviation": "--ctx-size 2048 -cram 512",
        "reference_face_ms": r.REFERENCE_FACE_MS,
        "bank_range_ms": [r.BANK_LOW_MS, r.BANK_HIGH_MS],
        "memory_floor_bytes": r.MEMORY_FLOOR_BYTES,
        "occupant_scope": "TARGET_CARD_ONLY",
        "cause_line": "CAUSE=UNNAMED",
    }
    (r.ROOT / "run-plan.json").write_text(
        json.dumps(run_plan, indent=2, sort_keys=True) + "\n"
    )
    lock = (r.AHOME / "gpu.lock.1").open("a")
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("GPU_LOCK")
        lock.write("r246-yardstick\n")
        lock.flush()
        r.log(
            f"R246-SESSION-START iso={r.START_ISO} cap_s={r.CAP_S} phase_cap_s={r.PHASE_CAP_S} executed_phase_order=R1,O,R2"
        )
        phases = []
        stop_reason = None
        for label in ("R1", "O", "R2"):
            if r.remaining() <= 0:
                stop_reason = "CARD_HARD_STOP"
                break
            r.EXECUTED_PHASES.append(label)
            if label == "O":
                result = r.our_phase()
            else:
                result = r.reference_phase(label, ids, 3, 11)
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
            f"R246-SESSION-DONE iso={done_iso} elapsed_s={elapsed:.6f} executed_phase_order={json.dumps(r.EXECUTED_PHASES)}"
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
            f"R246-RESULT {json.dumps({'status': status, 'error': stop_reason, 'elapsed_s': elapsed, 'phases': r.EXECUTED_PHASES}, sort_keys=True)}"
        )
        return 0 if status == "COMPLETE" else 1
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
