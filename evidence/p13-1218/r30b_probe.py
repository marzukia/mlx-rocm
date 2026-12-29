#!/usr/bin/env python3
"""ROUND 30b: one warm process, nine prompt arms, three rotated rounds."""

import json
import os
import random
import signal
import sys
import time
from pathlib import Path

from r29a2_probe import (
    PER_ARM_BOUND,
    SESSION_BOUND,
    B,
    md5_file,
    prompt_sha,
    sha_stream,
    snapshot,
    so_path,
    weight_file_bytes,
)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "harness"))

import mlx.core as mx
import run as R

EXPECTED_SO_MD5 = "7f741814096164ab1883328c11882965"
ARMS = (
    {"name": "489-cut", "N": 489, "form": "cut"},
    {"name": "489-reversed", "N": 489, "form": "reversed"},
    {"name": "489-shuffled", "N": 489, "form": "shuffled", "seed": 12345},
    {"name": "488", "N": 488, "form": "cut"},
    {"name": "490", "N": 490, "form": "cut"},
    {"name": "366", "N": 366, "form": "cut"},
    {"name": "610", "N": 610, "form": "cut"},
    {"name": "732", "N": 732, "form": "cut"},
    {"name": "977", "N": 977, "form": "cut"},
)


def arm_timeout(_signum, _frame):
    raise TimeoutError("per-arm bound 60 s")


def ids_for_arm(full_ids, arm):
    ids = list(full_ids[: arm["N"]])
    if arm["form"] == "reversed":
        ids.reverse()
    elif arm["form"] == "shuffled":
        random.Random(arm["seed"]).shuffle(ids)
    elif arm["form"] != "cut":
        raise RuntimeError("unknown prompt form {}".format(arm["form"]))
    return ids


def run_rep(model, tok, ids, arm, arm_index, round_index, rep_index, discarded=False):
    before = snapshot()
    active_before = mx.get_active_memory()
    record = {
        "arm": arm["name"],
        "arm_index": arm_index,
        "N": arm["N"],
        "form": arm["form"],
        "prompt_sha256": prompt_sha(ids),
        "round": round_index,
        "rep": rep_index,
        "discarded": discarded,
        "active_before_bytes": active_before,
    }
    t0 = time.perf_counter()
    signal.signal(signal.SIGALRM, arm_timeout)
    signal.setitimer(signal.ITIMER_REAL, PER_ARM_BOUND)
    try:
        tokens = R.identity_run(model, tok, ids, 1)
        after = snapshot()
        record.update(
            wall_ms=(time.perf_counter() - t0) * 1000,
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
            stream_sha=sha_stream(tokens),
        )
    except Exception as exc:  # noqa: BLE001
        after = snapshot()
        record.update(
            wall_ms=(time.perf_counter() - t0) * 1000,
            evictions=after["evictions"] - before["evictions"],
            active_after_bytes=mx.get_active_memory(),
            peak_after_bytes=mx.get_peak_memory(),
            cache_after_bytes=mx.get_cache_memory(),
            error=f"{type(exc).__name__}: {str(exc)[:300]}",
        )
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    B(
        "R30B-REP",
        "arm=%s arm_index=%d N=%d round=%d rep=%d discarded=%s prompt_sha256=%s wall_ms=%.6f evictions=%s active_before_bytes=%s active_after_bytes=%s peak_after_bytes=%s cache_after_bytes=%s stream_sha=%s error=%s"  # noqa: UP031
        % (
            arm["name"],
            arm_index,
            arm["N"],
            round_index,
            rep_index,
            discarded,
            record["prompt_sha256"],
            record.get("wall_ms"),
            record.get("evictions", 0),
            active_before,
            record.get("active_after_bytes"),
            record.get("peak_after_bytes"),
            record.get("cache_after_bytes"),
            record.get("stream_sha"),
            record.get("error", "none"),
        ),
    )
    return record


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r30b_probe.py MODEL_SRC OUT_DIR")
    model_src, out_dir = sys.argv[1:]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in (
        "MLX_ROCM_LAST_POS_LOGITS",
        "MLX_ROCM_LAST_POS_DEBUG",
        "MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES",
    ):
        os.environ.pop(name, None)
    pin_env = os.environ.get("MLX_ROCM_DEQUANT_F32_PIN", "default")
    if pin_env != "default":
        raise RuntimeError("round 30b requires default pin")
    wheel_md5 = md5_file(so_path())
    if wheel_md5 != EXPECTED_SO_MD5:
        raise RuntimeError(f"wheel md5 mismatch: {wheel_md5}")
    model, tok, model_dir = R.load_engine(model_src)
    if len(model.layers) != 32 or model.model.num_hidden_layers != 32:
        raise RuntimeError("round 30b requires full 32-layer depth")
    text = (REPO / "harness/battery/identity_prompt.txt").read_text()
    full_ids = R.encode(tok, text, chat=True)
    if len(full_ids) != 978:
        raise RuntimeError("full prompt length is not 978")
    arm_prompts = []
    for index, arm in enumerate(ARMS):
        ids = ids_for_arm(full_ids, arm)
        arm_prompts.append(
            {
                "arm_index": index,
                "name": arm["name"],
                "N": arm["N"],
                "form": arm["form"],
                "prompt_sha256": prompt_sha(ids),
            }
        )
    B(
        "R30B-ENV",
        "model=%s resolved_model=%s wheel_so_md5=%s weight_file_bytes=%d prompt_tokens=978 pin_env=%s warmup=3-discarded arms=9 reps_per_arm_per_round=2 rounds=3 per_arm_bound=%d session_bound=%d state_label=cache-warm"  # noqa: UP031
        % (
            model_src,
            model_dir,
            wheel_md5,
            weight_file_bytes(model_dir),
            pin_env,
            PER_ARM_BOUND,
            SESSION_BOUND,
        ),
    )
    for arm in arm_prompts:
        B(
            "R30B-ARM-PROMPT",
            "arm=%s N=%d form=%s prompt_sha256=%s"  # noqa: UP031
            % (arm["name"], arm["N"], arm["form"], arm["prompt_sha256"]),
        )
    start = time.monotonic()
    warmup_arm = {"name": "warmup-978", "N": 978, "form": "cut"}
    warmup = [
        run_rep(model, tok, full_ids, warmup_arm, -1, 0, rep, discarded=True)
        for rep in range(3)
    ]
    (out / "warmup.json").write_text(json.dumps(warmup, indent=2) + "\n")
    rounds = []
    stopped = False
    for round_index in (1, 2, 3):
        shift = (round_index - 1) * 3
        order = list(range(len(ARMS)))[shift:] + list(range(len(ARMS)))[:shift]
        entry = {"round": round_index, "order": order, "arms": []}
        for arm_index in order:
            arm = ARMS[arm_index]
            ids = ids_for_arm(full_ids, arm)
            for rep_in_round in range(2):
                if time.monotonic() - start >= SESSION_BOUND - 20:
                    B(
                        "R30B-SESSION-STOP",
                        "arm=%s round=%d reason=session_bound"  # noqa: UP031
                        % (arm["name"], round_index),
                    )
                    stopped = True
                    break
                counters = snapshot()
                B(
                    "R30B-ARM-START",
                    "arm=%s arm_index=%d N=%d round=%d rep_in_round=%d active_bytes=%d peak_bytes=%d cache_bytes=%d cap=%d effective_cap=%d"  # noqa: UP031
                    % (
                        arm["name"],
                        arm_index,
                        arm["N"],
                        round_index,
                        rep_in_round,
                        mx.get_active_memory(),
                        mx.get_peak_memory(),
                        mx.get_cache_memory(),
                        counters["cap"],
                        counters["effective_cap"],
                    ),
                )
                record = run_rep(
                    model, tok, ids, arm, arm_index, round_index, rep_in_round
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
    output_gate = {}
    if time.monotonic() - start < SESSION_BOUND - 10:
        try:
            gate_tokens = R.identity_run(model, tok, full_ids, 8)
            pin = json.loads((REPO / "harness/pins/phi4-mini.idfull.json").read_text())
            expected = pin["tokens"][: len(gate_tokens)]
            output_gate = {
                "generated_token_ids": gate_tokens,
                "count": len(gate_tokens),
                "stream_sha": sha_stream(gate_tokens),
                "match": gate_tokens == expected,
            }
            B(
                "R30B-OUTPUT-GATE",
                "generated_ids={} pin_ids={} match={}".format(
                    gate_tokens, expected, output_gate["match"]
                ),
            )
        except Exception as exc:  # noqa: BLE001
            output_gate = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    else:
        output_gate = {"skipped": "session bound"}
    complete = (
        not stopped
        and len(rounds) == 3
        and all(len(entry["arms"]) == 18 for entry in rounds)
        and not any("error" in rec for entry in rounds for rec in entry["arms"])
    )
    payload = {
        "model_src": model_src,
        "resolved_model": str(model_dir),
        "wheel_so_md5": wheel_md5,
        "weight_file_bytes": weight_file_bytes(model_dir),
        "full_prompt_sha256": prompt_sha(full_ids),
        "pin_env": pin_env,
        "state_label": "cache-warm",
        "arm_prompts": arm_prompts,
        "warmup": warmup,
        "rounds": rounds,
        "output_gate": output_gate,
        "complete": complete,
        "session_stopped": stopped,
    }
    (out / "probe.json").write_text(json.dumps(payload, indent=2) + "\n")
    B("R30B-DONE", f"complete={complete} session_stopped={stopped}")
    return 0 if complete else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        B(
            "R30B-ERROR",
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
