#!/usr/bin/env python3
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

CASES = [
    {
        "name": "heads_single",
        "case_index": 9,
        "rows": 128,
        "query_heads": 1,
        "kv_heads": 1,
        "head_dim": 128,
    },
    {
        "name": "rows64",
        "case_index": 5,
        "rows": 64,
        "query_heads": 24,
        "kv_heads": 8,
        "head_dim": 128,
    },
    {
        "name": "rows128",
        "case_index": 6,
        "rows": 128,
        "query_heads": 24,
        "kv_heads": 8,
        "head_dim": 128,
    },
]
ROOTS = {
    "r127": Path("<HOME>/r127-repeat-attempt2"),
    "r129": Path("<HOME>/r129-sweep"),
    "r131": Path("<HOME>/r131-sweep"),
}


def bf16_roundtrip(a):
    u = a.view(np.uint32)
    rounded = (
        u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    ) & np.uint32(0xFFFF0000)
    return ((rounded >> np.uint32(16)).astype(np.uint32) << np.uint32(16)).view(
        np.float32
    )


def array_path(root, flag, name):
    if root.name == "r127-repeat-attempt2":
        return root / f"flag{flag}" / f"{name}.rep0.npy"
    return root / f"flag{flag}" / f"{name}.npy"


def load_array(path):
    if not path.is_file():
        raise FileNotFoundError(f"missing array: {path}")
    return np.load(path)


def make_inputs(case):
    rng = np.random.default_rng(9100 + case["case_index"])
    shape_q = (1, case["query_heads"], case["rows"], case["head_dim"])
    shape_kv = (1, case["kv_heads"], case["rows"], case["head_dim"])
    q = rng.normal(0.0, 0.1, size=shape_q).astype(np.float32)
    k = rng.normal(0.0, 0.1, size=shape_kv).astype(np.float32)
    v = rng.normal(0.0, 1.0, size=shape_kv).astype(np.float32)
    return bf16_roundtrip(q), bf16_roundtrip(k), bf16_roundtrip(v)


def mask_for_key_end(key_end, rows):
    keys = np.arange(rows, dtype=np.int64)[None, :]
    return (keys <= np.asarray(key_end, dtype=np.int64)[:, None])[None, None, :, :]


def masked_softmax_output(scores, mask, v):
    masked = np.where(mask, scores, np.float32(-np.inf))
    maximum = np.max(masked, axis=-1, keepdims=True)
    safe_maximum = np.where(np.isfinite(maximum), maximum, np.float32(0))
    with np.errstate(over="ignore", invalid="ignore"):
        weights = np.exp(masked - safe_maximum)
    weights = np.where(np.isfinite(masked), weights, np.float32(0))
    denominator = np.sum(weights, axis=-1, keepdims=True)
    probabilities = np.divide(
        weights, denominator, out=np.zeros_like(weights), where=denominator != 0
    )
    return bf16_roundtrip(np.matmul(probabilities, v))


def online_global_output(scores, v, rescale_o, rescale_l, normalization):
    rows = v.shape[2]
    m = np.full(v.shape[:3] + (1,), -np.inf, dtype=np.float32)
    l = np.zeros(v.shape[:3] + (1,), dtype=np.float32)
    o = np.zeros(v.shape, dtype=np.float32)
    previous_l = l.copy()
    global_mask = np.tril(np.ones((rows, rows), dtype=bool))[None, None, :, :]
    for start in range(0, rows, 32):
        end = min(start + 32, rows)
        previous_l = l.copy()
        block_scores = scores[..., start:end]
        block_mask = global_mask[..., start:end]
        masked = np.where(block_mask, block_scores, np.float32(-np.inf))
        block_max = np.max(masked, axis=-1, keepdims=True)
        new_m = np.maximum(m, block_max)
        safe_new_m = np.where(np.isfinite(new_m), new_m, np.float32(0))
        with np.errstate(over="ignore", invalid="ignore"):
            scale = np.exp(m - safe_new_m)
            weights = np.exp(masked - safe_new_m)
        scale = np.where(np.isfinite(m), scale, np.float32(0))
        weights = np.where(np.isfinite(masked), weights, np.float32(0))
        block_sum = np.sum(weights, axis=-1, keepdims=True)
        block_o = np.matmul(weights, v[..., start:end, :])
        o = o * scale + block_o if rescale_o else o + block_o
        l = l * scale + block_sum if rescale_l else l + block_sum
        m = new_m
    if normalization == "omitted":
        out = o
    else:
        denominator = previous_l if normalization == "stale" else l
        denominator = np.where(denominator > 0, denominator, np.float32(1))
        out = o / denominator
    return bf16_roundtrip(out)


def metrics(candidate, hypothesis):
    delta = np.abs(candidate - hypothesis)
    row_delta = np.max(delta, axis=-1)
    return {
        "residual_max_abs": float(delta.max()),
        "rows_reproduced_1e-6": int(np.count_nonzero(row_delta <= 1e-6)),
        "rows_bitwise": int(np.count_nonzero(row_delta == 0)),
        "total_rows": int(row_delta.size),
    }


def main():
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    start_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    start_epoch = int(time.time())
    failed = 0
    rc = 0
    try:
        for case in CASES:
            name = case["name"]
            q, k, v = make_inputs(case)
            input_sha = hashlib.sha256(
                q.tobytes() + k.tobytes() + v.tobytes()
            ).hexdigest()
            meta_path = ROOTS["r131"] / "flag0" / f"{name}.json"
            if not meta_path.is_file():
                raise FileNotFoundError(f"missing metadata: {meta_path}")
            meta = json.loads(meta_path.read_text())
            if input_sha != meta["input_sha256"]:
                raise RuntimeError(
                    f"input digest mismatch for {name}: {input_sha} != {meta['input_sha256']}"
                )
            arrays = {}
            for label, root in ROOTS.items():
                for flag in (0, 1):
                    path = array_path(root, flag, name)
                    arrays[f"{label}_flag{flag}"] = load_array(path)
            candidate = arrays["r131_flag1"]
            control = arrays["r131_flag0"]
            if candidate.shape != control.shape:
                raise RuntimeError(f"shape mismatch for {name}")
            cross_root = {}
            for flag in (0, 1):
                reference = arrays[f"r131_flag{flag}"]
                cross_root[f"flag{flag}"] = {
                    label: bool(
                        np.array_equal(reference, arrays[f"{label}_flag{flag}"])
                    )
                    for label in ROOTS
                }
            group = case["query_heads"] // case["kv_heads"]
            k_exp = np.repeat(k, group, axis=1)
            v_exp = np.repeat(v, group, axis=1)
            scores = np.matmul(q, np.swapaxes(k_exp, -1, -2)) * np.float32(
                case["head_dim"] ** -0.5
            )
            rows = case["rows"]
            global_rows = np.arange(rows, dtype=np.int64)
            hypotheses = {}
            hypotheses["H1_global_row"] = masked_softmax_output(
                scores, mask_for_key_end(global_rows, rows), v_exp
            )
            hypotheses["H2_block_local_row"] = masked_softmax_output(
                scores, mask_for_key_end(global_rows % 32, rows), v_exp
            )
            for shift in (-32, 0, 32):
                hypotheses[f"H4_wrong_k_block_shift_{shift}"] = masked_softmax_output(
                    scores, mask_for_key_end(global_rows + shift, rows), v_exp
                )
            for label, rescale_o, rescale_l, normalization in [
                ("H3_OMIT_O_RESCALE", False, True, "current"),
                ("H3_OMIT_L_RESCALE", True, False, "current"),
                ("H3_OMIT_BOTH_RESCALE", False, False, "current"),
                ("H3_OMIT_NORMALIZATION", True, True, "omitted"),
                ("H3_STALE_L", True, True, "stale"),
            ]:
                hypotheses[label] = online_global_output(
                    scores, v_exp, rescale_o, rescale_l, normalization
                )
            fits = []
            for label, output in hypotheses.items():
                fit = {"hypothesis": label, **metrics(candidate, output)}
                fits.append(fit)
                print(
                    "R133-FIT " + json.dumps({"case": name, **fit}, sort_keys=True),
                    flush=True,
                )
            fits.sort(
                key=lambda item: (
                    -item["rows_reproduced_1e-6"],
                    item["residual_max_abs"],
                    item["hypothesis"],
                )
            )
            result = {
                "case": name,
                "shape": list(candidate.shape),
                "input_sha256": input_sha,
                "input_digest_match": True,
                "array_cross_root_equal": cross_root,
                "control_h1": metrics(control, hypotheses["H1_global_row"]),
                "candidate_h1": metrics(candidate, hypotheses["H1_global_row"]),
                "fits": fits,
                "best": fits[0],
            }
            (out_dir / f"{name}.json").write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n"
            )
            print(
                "R133-CASE "
                + json.dumps(
                    {"case": name, "best": fits[0], "control_h1": result["control_h1"]},
                    sort_keys=True,
                ),
                flush=True,
            )
        rc = 0
    except Exception as error:
        failed = 1
        rc = 1
        print(
            f"R133-ABORT {type(error).__name__}: {error}", file=sys.stderr, flush=True
        )
        raise
    finally:
        done_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        done_epoch = int(time.time())
        (out_dir / "session.env").write_text(
            f"start_iso={start_iso}\nstart_epoch={start_epoch}\ndone_iso={done_iso}\ndone_epoch={done_epoch}\n"
            f"elapsed_s={done_epoch - start_epoch}\nfailed={failed}\nrc={rc}\ngpu_used=false\n"
        )
    print(f"R133-SESSION-DONE failed={failed} rc={rc}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
