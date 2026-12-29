#!/usr/bin/env python3
"""ROUND 33/37: one warm process with registered path and knob arms."""

import json
import os
import signal
import sys
import tempfile
import time
from pathlib import Path

from r29a2_probe import (
    B,
    md5_file,
    prompt_sha,
    sha_stream,
    snapshot,
    so_path,
    weight_file_bytes,
)

REPO = Path(__file__).resolve().parents[2]
os.chdir(REPO)
sys.path.insert(0, str(REPO / "harness"))

import mlx.core as mx
import numpy as np
import run as R

EXPECTED_SO_MD5 = "7f741814096164ab1883328c11882965"
KNOB = "MLX_ROCM_QMM_DEQUANT_M_THRESHOLD"


def arm_timeout(_signum, _frame):
    raise TimeoutError("per-arm bound 60 s")


def set_knob(state):
    if state == "off":
        os.environ.pop(KNOB, None)
    elif state == "on":
        os.environ[KNOB] = "2048"
    else:
        raise RuntimeError(f"unknown knob state {state}")


def run_rep(model, tok, ids, arm, round_index, rep_index, discarded=False):
    set_knob(arm["state"])
    before = snapshot()
    active_before = mx.get_active_memory()
    start_ns = time.monotonic_ns()
    record = {
        "arm": arm["name"],
        "N": arm["N"],
        "state": arm["state"],
        "round": round_index,
        "rep": rep_index,
        "discarded": discarded,
        "prompt_sha256": prompt_sha(ids),
        "active_before_bytes": active_before,
        "start_ns": start_ns,
        "knob_value": os.environ.get(KNOB, "unset"),
    }
    error = None
    tokens = None
    saved_fd = os.dup(2)
    with tempfile.TemporaryFile() as capture:
        os.dup2(capture.fileno(), 2)
        signal.signal(signal.SIGALRM, arm_timeout)
        signal.setitimer(signal.ITIMER_REAL, 60)
        try:
            tokens = R.identity_run(model, tok, ids, 1)
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {str(exc)[:300]}"
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            os.dup2(saved_fd, 2)
            os.close(saved_fd)
            capture.seek(0)
            captured = capture.read().decode(errors="replace")
    after = snapshot()
    record.update(
        wall_ms=(time.monotonic_ns() - start_ns) / 1e6,
        end_ns=time.monotonic_ns(),
        hits=after["hits"] - before["hits"],
        inserts=after["inserts"] - before["inserts"],
        evictions=after["evictions"] - before["evictions"],
        cache_peak=after["cache_peak"],
        cap=after["cap"],
        effective_cap=after["effective_cap"],
        active_after_bytes=mx.get_active_memory(),
        peak_after_bytes=mx.get_peak_memory(),
        cache_after_bytes=mx.get_cache_memory(),
        generated_token_ids=tokens,
        stream_sha=sha_stream(tokens) if tokens is not None else None,
        decide_lines=captured.count("[gemm-decide]"),
        path_counts={
            path: captured.count("path=" + path)
            for path in sorted(
                {
                    line.split("path=", 1)[1].split()[0]
                    for line in captured.splitlines()
                    if "[gemm-decide]" in line and "path=" in line
                }
            )
        },
    )
    if error:
        record["error"] = error
    B(
        "R33R37-REP",
        "arm=%s N=%d state=%s round=%d rep=%d discarded=%s wall_ms=%.6f hits=%d inserts=%d evictions=%d decide_lines=%d path_counts=%s stream_sha=%s error=%s"  # noqa: UP031
        % (
            arm["name"],
            arm["N"],
            arm["state"],
            round_index,
            rep_index,
            discarded,
            record["wall_ms"],
            record["hits"],
            record["inserts"],
            record["evictions"],
            record["decide_lines"],
            json.dumps(record["path_counts"], sort_keys=True),
            record["stream_sha"],
            error or "none",
        ),
    )
    return record


def output_gate(model, tok, ids, arm):
    set_knob(arm["state"])
    os.environ.pop("MLX_ROCM_LAST_POS_LOGITS", None)
    try:
        tokens = R.identity_run(model, tok, ids, 8)
        os.environ["MLX_ROCM_LAST_POS_LOGITS"] = "1"
        logits = model(mx.array([ids], dtype=mx.int32))
        last = logits[:, -1, :]
        mx.eval(last)
        arr = np.array(last)
        result = {
            "generated_token_ids": tokens,
            "count": len(tokens),
            "stream_sha": sha_stream(tokens),
            "logits_sha256": __import__("hashlib").sha256(arr.tobytes()).hexdigest(),
            "last_logits_shape": list(last.shape),
        }
        B(
            "R33R37-OUTPUT",
            "arm={} generated_ids={} stream_sha={} logits_sha256={} shape={}".format(
                arm["name"],
                tokens,
                result["stream_sha"],
                result["logits_sha256"],
                result["last_logits_shape"],
            ),
        )
        return result
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    finally:
        os.environ.pop("MLX_ROCM_LAST_POS_LOGITS", None)


def main():
    if len(sys.argv) != 4 or sys.argv[1] not in {"r33", "r37"}:
        raise SystemExit("usage: r33_r37_probe.py r33|r37 MODEL_SRC OUT_DIR")
    mode, model_src, out_dir = sys.argv[1:]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in (
        "MLX_ROCM_LAST_POS_LOGITS",
        "MLX_ROCM_LAST_POS_DEBUG",
        "MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES",
        KNOB,
    ):
        os.environ.pop(name, None)
    if os.environ.get("MLX_ROCM_DEQUANT_F32_PIN", "default") != "default":
        raise RuntimeError("default pin required")
    wheel_md5 = md5_file(so_path())
    if wheel_md5 != EXPECTED_SO_MD5:
        raise RuntimeError(f"wheel md5 mismatch: {wheel_md5}")
    model, tok, model_dir = R.load_engine(model_src)
    if len(model.layers) != 32 or model.model.num_hidden_layers != 32:
        raise RuntimeError("full 32-layer depth required")
    text = (REPO / "harness/battery/identity_prompt.txt").read_text()
    full_ids = R.encode(tok, text, chat=True)
    if len(full_ids) != 978:
        raise RuntimeError("full prompt length is not 978")
    if mode == "r33":
        arms = [{"name": str(n), "N": n, "state": "off"} for n in (978, 610, 420, 366)]
        rounds_count, reps_per_round = 3, 2
    else:
        arms = [
            {"name": "%d-%s" % (n, state), "N": n, "state": state}  # noqa: UP031
            for n in (420, 489, 610, 978)
            for state in ("off", "on")
        ]
        rounds_count, reps_per_round = 4, 1
    arm_prompts = [
        {
            "arm": a["name"],
            "N": a["N"],
            "state": a["state"],
            "prompt_sha256": prompt_sha(full_ids[: a["N"]]),
        }
        for a in arms
    ]
    B(
        "R33R37-ENV",
        "mode=%s model=%s resolved_model=%s wheel_so_md5=%s weight_file_bytes=%d full_prompt_sha256=%s pin_env=default knob_on=2048 arms=%d rounds=%d reps_per_arm=%d"  # noqa: UP031
        % (
            mode,
            model_src,
            model_dir,
            wheel_md5,
            weight_file_bytes(model_dir),
            prompt_sha(full_ids),
            len(arms),
            rounds_count,
            rounds_count * reps_per_round,
        ),
    )
    for prompt in arm_prompts:
        B("R33R37-ARM-PROMPT", json.dumps(prompt, sort_keys=True))
    start = time.monotonic()
    warmup_arm = {"name": "warmup-978-off", "N": 978, "state": "off"}
    warmup = [
        run_rep(model, tok, full_ids, warmup_arm, 0, rep, discarded=True)
        for rep in range(3)
    ]
    (out / "warmup.json").write_text(json.dumps(warmup, indent=2) + "\n")
    rounds = []
    stopped = False
    session_bound = 180 if mode == "r33" else 90
    for round_index in range(1, rounds_count + 1):
        shift = round_index - 1
        order = list(range(len(arms)))[shift:] + list(range(len(arms)))[:shift]
        entry = {"round": round_index, "order": order, "arms": []}
        for arm_index in order:
            arm = arms[arm_index]
            for rep_in_round in range(reps_per_round):
                if time.monotonic() - start >= session_bound - 10:
                    stopped = True
                    B(
                        "R33R37-SESSION-STOP",
                        "arm=%s round=%d reason=session_bound"  # noqa: UP031
                        % (arm["name"], round_index),
                    )
                    break
                record = run_rep(
                    model, tok, full_ids[: arm["N"]], arm, round_index, rep_in_round
                )
                entry["arms"].append(record)
                (
                    out
                    / (
                        "arm%d_round%d_rep%d.json"  # noqa: UP031
                        % (arm_index, round_index, rep_in_round)
                    )
                ).write_text(json.dumps(record, indent=2) + "\n")
            if stopped:
                break
        rounds.append(entry)
        (out / ("round%d.json" % round_index)).write_text(  # noqa: UP031
            json.dumps(entry, indent=2) + "\n"
        )
        if stopped:
            break
    output_gates = {}
    if mode == "r33":
        try:
            tokens = R.identity_run(model, tok, full_ids, 8)
            pin = json.loads((REPO / "harness/pins/phi4-mini.idfull.json").read_text())
            expected = pin["tokens"][: len(tokens)]
            output_gates["pin"] = {
                "generated_token_ids": tokens,
                "stream_sha": sha_stream(tokens),
                "match": tokens == expected,
            }
        except Exception as exc:  # noqa: BLE001
            output_gates["pin"] = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    else:
        for arm in arms:
            output_gates[arm["name"]] = output_gate(
                model, tok, full_ids[: arm["N"]], arm
            )
    complete = (
        not stopped
        and len(rounds) == rounds_count
        and all(len(entry["arms"]) == len(arms) * reps_per_round for entry in rounds)
        and not any("error" in rec for entry in rounds for rec in entry["arms"])
        and not any("error" in gate for gate in output_gates.values())
    )
    payload = {
        "mode": mode,
        "model_src": model_src,
        "resolved_model": str(model_dir),
        "wheel_so_md5": wheel_md5,
        "weight_file_bytes": weight_file_bytes(model_dir),
        "full_prompt_sha256": prompt_sha(full_ids),
        "pin_env": "default",
        "knob_on": "2048" if mode == "r37" else None,
        "arm_prompts": arm_prompts,
        "warmup": warmup,
        "rounds": rounds,
        "output_gates": output_gates,
        "complete": complete,
        "session_stopped": stopped,
    }
    (out / "probe.json").write_text(json.dumps(payload, indent=2) + "\n")
    B(
        "R33R37-DONE",
        f"mode={mode} complete={complete} session_stopped={stopped}",
    )
    return 0 if complete else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        B(
            "R33R37-ERROR",
            "{}: {}".format(type(exc).__name__, str(exc).replace("\n", " ")[:500]),
        )
        out = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(".")
        out.mkdir(parents=True, exist_ok=True)
        (out / "probe-error.json").write_text(
            json.dumps({"status": "ERROR", "error": str(exc)}, indent=2) + "\n"
        )
        sys.exit(1)
