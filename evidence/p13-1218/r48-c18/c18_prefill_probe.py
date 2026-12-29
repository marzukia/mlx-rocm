#!/usr/bin/env python3
"""R45: pre-guard true-arithmetic 978 witness with output and state gates."""

import hashlib
import json
import os
import signal
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, "<HOME>/r47-onewheel-worktree/evidence/p13-1218")

from r29a2_probe import (
    COUNTER_OFFSETS,
    B,
    md5_file,
    prompt_sha,
    sha_stream,
    snapshot,
    so_path,
    weight_file_bytes,
)

REPO = Path("<HOME>/r47-onewheel-worktree")
os.chdir(REPO)
sys.path.insert(0, str(REPO / "harness"))
sys.path.insert(0, str(REPO / "evidence/p13-1218"))

import f32_logits
import mlx.core as mx
import numpy as np
import run as R
from mlx_lm.generate import generate_step

HIDDEN_RECORDS = []


def arm_timeout(_signum, _frame):
    raise TimeoutError("R46 per-rep bound 30 s")


def run_rep(
    model, tok, ids, arm, rep_index, discarded=False, capture_dir=None, max_tokens=8
):
    capture_output = not discarded
    captured_logits = {}
    HIDDEN_RECORDS.clear()

    def capture_logits(_tokens, logits):
        if capture_output and "logits_sha256" not in captured_logits:
            array = np.array(logits)
            captured_logits["logits_sha256"] = hashlib.sha256(
                array.tobytes()
            ).hexdigest()
            captured_logits["last_logits_shape"] = list(array.shape)
            if capture_dir is not None and rep_index == 0:
                np.save(capture_dir / (f"logits_arm{arm}.npy"), array)
        return logits

    before = snapshot()
    active_before = mx.get_active_memory()
    start_ns = time.monotonic_ns()
    error = None
    tokens = []
    saved_fd = os.dup(2)
    with tempfile.TemporaryFile() as capture:
        os.dup2(capture.fileno(), 2)
        signal.signal(signal.SIGALRM, arm_timeout)
        signal.setitimer(signal.ITIMER_REAL, 30)
        try:
            prompt = mx.array(list(ids), dtype=mx.int32)
            for token, _logprobs in generate_step(
                prompt,
                model,
                max_tokens=max_tokens,
                logits_processors=[capture_logits] if capture_output else [],
            ):
                tokens.append(int(token))
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {str(exc)[:300]}"
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            os.dup2(saved_fd, 2)
            os.close(saved_fd)
            capture.seek(0)
            captured = capture.read().decode(errors="replace")
    if not HIDDEN_RECORDS:
        raise RuntimeError("no hidden-state calls captured")
    target_offset = len(ids) - 1
    candidates = [
        record
        for record in HIDDEN_RECORDS
        if record["input_shape"][1] == 1
        and record["cache_offsets"]
        and all(offset == target_offset for offset in record["cache_offsets"])
    ]
    if not candidates:
        raise RuntimeError("first decode hidden state not captured")
    selected = candidates[0]
    hidden = selected["hidden"]
    if capture_dir is not None and rep_index == 0:
        np.save(capture_dir / (f"hidden_arm{arm}.npy"), hidden)
        capture_metadata = {
            "selected_input_shape": selected["input_shape"],
            "selected_cache_offsets": selected["cache_offsets"],
            "hidden_shape": list(hidden.shape),
            "calls": len(HIDDEN_RECORDS),
            "records": [
                {key: value for key, value in record.items() if key != "hidden"}
                for record in HIDDEN_RECORDS
            ],
        }
        (capture_dir / (f"hidden_arm{arm}_capture.json")).write_text(
            json.dumps(capture_metadata, indent=2) + "\n"
        )
    after = snapshot()
    path_counts = {}
    for line in captured.splitlines():
        if "[gemm-decide]" in line and "path=" in line:
            path = line.split("path=", 1)[1].split()[0]
            key = "gemm:" + path
            path_counts[key] = path_counts.get(key, 0) + 1
        if "[qmm-path]" in line:
            parts = line.split("[qmm-path]", 1)[1].strip().split()
            if parts:
                key = "qmm:" + parts[0]
                path_counts[key] = path_counts.get(key, 0) + 1
    record = {
        "arm": arm,
        "N": len(ids),
        "rep": rep_index,
        "discarded": discarded,
        "prompt_n": len(ids),
        "prompt_sha256": prompt_sha(ids),
        "wall_ms": (time.monotonic_ns() - start_ns) / 1e6,
        "start_ns": start_ns,
        "end_ns": time.monotonic_ns(),
        "hits": after["hits"] - before["hits"],
        "inserts": after["inserts"] - before["inserts"],
        "evictions": after["evictions"] - before["evictions"],
        "cache_peak": after["cache_peak"],
        "cap": after["cap"],
        "effective_cap": after["effective_cap"],
        "active_before_bytes": active_before,
        "active_after_bytes": mx.get_active_memory(),
        "peak_after_bytes": mx.get_peak_memory(),
        "cache_after_bytes": mx.get_cache_memory(),
        "decide_lines": captured.count("[gemm-decide]"),
        "qmm_path_lines": captured.count("[qmm-path]"),
        "path_counts": path_counts,
        "generated_token_ids": tokens,
        "token_count": len(tokens),
        "stream_sha": sha_stream(tokens),
        "logits_sha256": captured_logits.get("logits_sha256"),
        "last_logits_shape": captured_logits.get("last_logits_shape"),
        "error": error,
    }
    B("R41-REP" if not discarded else "R41-WARMUP", json.dumps(record, sort_keys=True))
    return record


def load_reference(path):
    data = json.loads(Path(path).read_text())
    if "reps" in data:
        return data["reps"][0]
    if "arm" in data:
        return data["arm"]
    if "records" in data:
        return data["records"][0]
    raise RuntimeError("unsupported output reference shape")


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r41_probe.py MODEL_SRC OUT_DIR")
    model_src, out_dir = sys.argv[1:]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    expected_md5 = os.environ.get("R41_EXPECTED_SO_MD5")
    if not expected_md5:
        raise RuntimeError("R41_EXPECTED_SO_MD5 is required")
    arms = [int(x) for x in os.environ.get("R41_ARMS", "420").split(",") if x]
    reps = int(os.environ.get("R41_REPS", "10"))
    warmups = int(os.environ.get("R41_WARMUPS", "3"))
    rounds = int(os.environ.get("R41_ROUNDS", "1"))
    session_bound = float(os.environ.get("R41_SESSION_BOUND", "900"))
    max_tokens = int(os.environ.get("R41_MAX_TOKENS", "8"))
    stop_on_output_gate = os.environ.get("R41_STOP_ON_OUTPUT_GATE", "0") == "1"
    save_logits = os.environ.get("R41_SAVE_LOGITS", "0") == "1"
    reference_path = os.environ.get("R41_OUTPUT_REFERENCE")
    if (
        not arms
        or any(n < 1 or n > 978 for n in arms)
        or reps < 1
        or warmups < 0
        or rounds < 1
        or max_tokens < 0
    ):
        raise RuntimeError("invalid R41 arm/repetition configuration")
    for name in (
        "MLX_ROCM_LAST_POS_LOGITS",
        "MLX_ROCM_LAST_POS_DEBUG",
        "MLX_ROCM_QMM_DEQUANT_M_THRESHOLD",
        "MLX_ROCM_QMM_DEQUANT_GEMM",
    ):
        os.environ.pop(name, None)
    if os.environ.get("R47_CACHE_ZERO") != "1":
        os.environ.pop("MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES", None)
    if os.environ.get("R47_WMMA_KNOB") is None:
        os.environ.pop("MLX_ROCM_WMMA_QMM", None)
    # Production selector defaults: no dequant or WMMA override.
    os.environ.pop("MLX_ROCM_QMM_DEQUANT_GEMM", None)
    os.environ["MLX_ROCM_QMM_PATH_TRACE"] = "1"
    if os.environ.get("MLX_ROCM_DEQUANT_F32_PIN", "default") != "default":
        raise RuntimeError("R41 requires the default pin")
    wheel_md5 = md5_file(so_path())
    if wheel_md5 != expected_md5:
        raise RuntimeError(f"wheel md5 mismatch: {wheel_md5} != {expected_md5}")
    model, tok, model_dir = R.load_engine(model_src)
    if len(model.layers) != 32 or model.model.num_hidden_layers != 32:
        raise RuntimeError("full 32-layer depth required")
    states = [
        state
        for state in f32_logits._state.values()
        if state.get("ref") is not None and state["ref"]() is not None
    ]
    if len(states) != 1:
        raise RuntimeError("expected one f32-logits state, got %d" % len(states))  # noqa: UP031
    inner = states[0]["inner"]
    original_inner_call = inner.__class__.__call__

    def capture_hidden(self, inputs, cache=None, **kwargs):
        offsets = [getattr(item, "offset", None) for item in (cache or [])]
        output = original_inner_call(self, inputs, cache=cache, **kwargs)
        mx.eval(output)
        HIDDEN_RECORDS.append(
            {
                "input_shape": list(inputs.shape),
                "cache_offsets": offsets,
                "hidden": np.array(output),
            }
        )
        return output

    inner.__class__.__call__ = capture_hidden
    text = (REPO / "harness/battery/identity_prompt.txt").read_text()
    full_ids = R.encode(tok, text, chat=True)
    if len(full_ids) < 978:
        raise RuntimeError("full prompt is shorter than 978 tokens")
    reference = load_reference(reference_path) if reference_path else None
    payload = {
        "mode": "C18_PREFILL_ONLY_ACCURACY",
        "witness_label": "C18_PREFILL_ONLY_ACCURACY",
        "model_src": model_src,
        "resolved_model": str(model_dir),
        "wheel_so_md5": wheel_md5,
        "weight_file_bytes": weight_file_bytes(model_dir),
        "full_prompt_sha256": prompt_sha(full_ids),
        "full_prompt_tokens": len(full_ids),
        "prompt_source": "harness/battery/identity_prompt.txt",
        "pin_env": "default",
        "path_trace": "MLX_ROCM_QMM_PATH_TRACE=1",
        "counter_offsets": COUNTER_OFFSETS,
        "arms": arms,
        "reps_per_arm_per_round": reps,
        "rounds": rounds,
        "warmups_per_arm": warmups,
        "session_bound_s": session_bound,
        "max_tokens": max_tokens,
        "stop_on_output_gate": stop_on_output_gate,
        "save_logits": save_logits,
        "harness_revision": "non_aborting_output_gate_v1",
        "output_reference": (
            os.environ.get("R41_OUTPUT_REFERENCE_LABEL", "r38ca2/cold.json")
            if reference
            else None
        ),
        "warmup": [],
        "round_records": [],
        "output_gate": None,
        "path_gate": "PENDING",
        "expected_path": os.environ.get("R46_EXPECT_PATH", "WMMA"),
        "job_form": "PREFILL_ONLY_NO_GENERATED_TOKENS",
        "complete": False,
        "session_stopped": False,
    }
    started = time.monotonic()
    warmed_arms = set()
    stop_reason = None
    for round_index in range(1, rounds + 1):
        shift = (round_index - 1) % len(arms)
        order = arms[shift:] + arms[:shift]
        entry = {"round": round_index, "order": order, "arms": []}
        for arm in order:
            ids = full_ids[:arm]
            if arm not in warmed_arms:
                for warm_index in range(warmups):
                    rec = run_rep(model, tok, ids, str(arm), warm_index, discarded=True)
                    payload["warmup"].append(rec)
                warmed_arms.add(arm)
            for rep_index in range(reps):
                if time.monotonic() - started >= session_bound:
                    stop_reason = "SESSION_BOUND"
                    payload["session_stopped"] = True
                    break
                rec = run_rep(
                    model,
                    tok,
                    ids,
                    str(arm),
                    rep_index,
                    capture_dir=out if save_logits else None,
                    max_tokens=max_tokens,
                )
                entry["arms"].append(rec)
                (
                    out / ("arm%d_round%d_rep%d.json" % (arm, round_index, rep_index))  # noqa: UP031
                ).write_text(json.dumps(rec, indent=2) + "\n")
                expected_path = os.environ.get("R46_EXPECT_PATH", "WMMA")
                expected_count = rec.get("path_counts", {}).get(
                    "qmm:WMMA" if expected_path == "WMMA" else "gemm:pipe", 0
                )
                forbidden_count = rec.get("path_counts", {}).get(
                    "gemm:pipe" if expected_path == "WMMA" else "qmm:WMMA", 0
                )
                if expected_count <= 0 or forbidden_count != 0:
                    payload["path_gate"] = "FAIL"
                    stop_reason = "PATH_GATE"
                    B(
                        "R47-PATH-GATE",
                        json.dumps(
                            {
                                "status": "FAIL",
                                "rep": rep_index,
                                "expected_count": expected_count,
                                "forbidden_count": forbidden_count,
                                "path_counts": rec.get("path_counts", {}),
                            },
                            sort_keys=True,
                        ),
                    )
                    break
                payload["path_gate"] = "PASS"
                if reference is not None and round_index == 1 and rep_index == 0:
                    token_match = rec["generated_token_ids"] == reference.get(
                        "generated_token_ids"
                    )
                    logits_match = rec["logits_sha256"] == reference.get(
                        "logits_sha256"
                    )
                    gate = {
                        "status": (
                            "PASS"
                            if token_match
                            and logits_match
                            and rec["token_count"] == max_tokens
                            else "FAIL"
                        ),
                        "token_stream_match": token_match,
                        "logits_checksum_match": logits_match,
                        "routed_stream_sha": rec["stream_sha"],
                        "reference_stream_sha": reference.get("stream_sha"),
                        "routed_logits_sha256": rec["logits_sha256"],
                        "reference_logits_sha256": reference.get("logits_sha256"),
                        "routed_token_ids": rec["generated_token_ids"],
                        "reference_token_ids": reference.get("generated_token_ids"),
                    }
                    payload["output_gate"] = gate
                    (out / "output_gate.json").write_text(
                        json.dumps(gate, indent=2) + "\n"
                    )
                    B("R41-OUTPUT-GATE", json.dumps(gate, sort_keys=True))
                    if gate["status"] != "PASS":
                        B(
                            "R41-LOGITS-DIFF",
                            "WARNING " + json.dumps(gate, sort_keys=True),
                        )
                        if stop_on_output_gate:
                            stop_reason = "OUTPUT_GATE"
                            break
                        stop_reason = "LOGITS_DIFF"
            if stop_reason in {"OUTPUT_GATE", "SESSION_BOUND", "PATH_GATE"}:
                break
        payload["round_records"].append(entry)
        (out / ("round%d.json" % round_index)).write_text(  # noqa: UP031
            json.dumps(entry, indent=2) + "\n"
        )
        if stop_reason in {"OUTPUT_GATE", "SESSION_BOUND", "PATH_GATE"}:
            break
    expected_records = len(arms) * reps * rounds
    actual_records = sum(len(entry["arms"]) for entry in payload["round_records"])
    valid_records = all(
        rec.get("error") is None
        and rec.get("token_count") == max_tokens
        and rec.get("logits_sha256")
        for entry in payload["round_records"]
        for rec in entry["arms"]
    )
    payload["output_gate_passed"] = (
        payload["output_gate"] is None or payload["output_gate"]["status"] == "PASS"
    )
    payload["measurement_complete"] = (
        actual_records == expected_records and valid_records
    )
    payload["complete"] = (
        (stop_reason is None or stop_reason == "LOGITS_DIFF")
        and payload["measurement_complete"]
        and (payload["output_gate_passed"] or not stop_on_output_gate)
    )
    payload["stop_reason"] = stop_reason
    payload["expected_records"] = expected_records
    payload["actual_records"] = actual_records
    (out / "probe.json").write_text(json.dumps(payload, indent=2) + "\n")
    B(
        "R41-DONE",
        "complete=%s stop_reason=%s actual=%d expected=%d"  # noqa: UP031
        % (payload["complete"], stop_reason, actual_records, expected_records),
    )
    return 0 if payload["complete"] else (3 if stop_reason == "OUTPUT_GATE" else 2)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        B(
            "R41-ERROR",
            "{}: {}".format(type(exc).__name__, str(exc).replace("\n", " ")[:500]),
        )
        out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(".")
        out.mkdir(parents=True, exist_ok=True)
        (out / "probe-error.json").write_text(
            json.dumps(
                {"status": "ERROR", "error": str(exc).replace("\n", " ")[:500]},
                indent=2,
            )
            + "\n"
        )
        sys.exit(1)
