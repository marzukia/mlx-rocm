#!/usr/bin/env python3
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, "<HOME>")
import r133_fit as f


def online_refined(
    scores,
    v,
    max_mode="running",
    rescale_o=True,
    rescale_l=True,
    normalization="current",
    own_row_sum=None,
):
    rows = v.shape[2]
    m = np.full(v.shape[:3] + (1,), -np.inf, dtype=np.float32)
    l = np.zeros(v.shape[:3] + (1,), dtype=np.float32)
    o = np.zeros(v.shape, dtype=np.float32)
    previous_l = l.copy()
    global_mask = np.tril(np.ones((rows, rows), dtype=bool))[None, None, :, :]
    for start in range(0, rows, 32):
        end = min(start + 32, rows)
        previous_l = l.copy()
        masked = np.where(
            global_mask[..., start:end], scores[..., start:end], np.float32(-np.inf)
        )
        block_max = np.max(masked, axis=-1, keepdims=True)
        if max_mode == "block":
            new_m = block_max
            weight_m = block_max
        elif max_mode == "previous":
            new_m = np.maximum(m, block_max)
            weight_m = np.where(np.isfinite(m), m, block_max)
        else:
            new_m = np.maximum(m, block_max)
            weight_m = new_m
        safe_new_m = np.where(np.isfinite(new_m), new_m, np.float32(0))
        safe_weight_m = np.where(np.isfinite(weight_m), weight_m, np.float32(0))
        with np.errstate(over="ignore", invalid="ignore"):
            scale = np.exp(m - safe_new_m)
            weights = np.exp(masked - safe_weight_m)
        scale = np.where(np.isfinite(m), scale, np.float32(0))
        weights = np.where(np.isfinite(masked), weights, np.float32(0))
        block_sum = np.sum(weights, axis=-1, keepdims=True)
        if own_row_sum == "weights":
            normalized = np.divide(
                weights, block_sum, out=np.zeros_like(weights), where=block_sum != 0
            )
            block_o = np.matmul(normalized, v[..., start:end, :])
            l = block_sum
        else:
            block_o = np.matmul(weights, v[..., start:end, :])
            if own_row_sum == "denominator":
                l = block_sum
            else:
                l = l * scale + block_sum if rescale_l else l + block_sum
        o = o * scale + block_o if rescale_o else o + block_o
        m = new_m
    if normalization == "omitted":
        out = o
    else:
        denominator = previous_l if normalization == "stale" else l
        denominator = np.where(denominator > 0, denominator, np.float32(1))
        out = o / denominator
    return f.bf16_roundtrip(out)


def row_metrics(candidate, hypothesis):
    delta = np.abs(candidate - hypothesis)
    row_delta = np.max(delta, axis=-1)
    per_row = np.max(row_delta, axis=(0, 1))
    return {
        "residual_max_abs": float(delta.max()),
        "rows_reproduced_1e-6": int(np.count_nonzero(row_delta <= 1e-6)),
        "rows_bitwise": int(np.count_nonzero(row_delta == 0)),
        "total_rows": int(row_delta.size),
        "row_residual_max_abs": [float(x) for x in per_row],
        "row_reproduced_1e-6": [bool(x) for x in per_row <= 1e-6],
    }


def main():
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    start_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    start_epoch = int(time.time())
    failed = 0
    rc = 0
    row_records = []
    try:
        for case in f.CASES:
            name = case["name"]
            q, k, v = f.make_inputs(case)
            input_sha = hashlib.sha256(
                q.tobytes() + k.tobytes() + v.tobytes()
            ).hexdigest()
            meta_path = f.ROOTS["r131"] / "flag0" / f"{name}.json"
            if not meta_path.is_file():
                raise FileNotFoundError(f"missing metadata: {meta_path}")
            meta = json.loads(meta_path.read_text())
            if input_sha != meta["input_sha256"]:
                raise RuntimeError(f"input digest mismatch for {name}")
            arrays = {}
            for label, root in f.ROOTS.items():
                for flag in (0, 1):
                    arrays[f"{label}_flag{flag}"] = f.load_array(
                        f.array_path(root, flag, name)
                    )
            candidate = arrays["r131_flag1"]
            control = arrays["r131_flag0"]
            cross_root = {}
            for flag in (0, 1):
                cross_root[f"flag{flag}"] = {
                    label: bool(
                        np.array_equal(
                            arrays["r131_flag" + str(flag)],
                            arrays[f"{label}_flag{flag}"],
                        )
                    )
                    for label in f.ROOTS
                }
            group = case["query_heads"] // case["kv_heads"]
            k_exp = np.repeat(k, group, axis=1)
            v_exp = np.repeat(v, group, axis=1)
            scores = np.matmul(q, np.swapaxes(k_exp, -1, -2)) * np.float32(
                case["head_dim"] ** -0.5
            )
            rows = case["rows"]
            global_rows = np.arange(rows, dtype=np.int64)
            hypotheses = {
                "H1_global_row": f.masked_softmax_output(
                    scores, f.mask_for_key_end(global_rows, rows), v_exp
                ),
                "H2_block_local_row": f.masked_softmax_output(
                    scores, f.mask_for_key_end(global_rows % 32, rows), v_exp
                ),
            }
            for shift in (-32, 0, 32):
                hypotheses[f"H4_wrong_k_block_shift_{shift}"] = f.masked_softmax_output(
                    scores, f.mask_for_key_end(global_rows + shift, rows), v_exp
                )
            for label, rescale_o, rescale_l, normalization in [
                ("H3_OMIT_O_RESCALE", False, True, "current"),
                ("H3_OMIT_L_RESCALE", True, False, "current"),
                ("H3_OMIT_BOTH_RESCALE", False, False, "current"),
                ("H3_OMIT_NORMALIZATION", True, True, "omitted"),
                ("H3_STALE_L", True, True, "stale"),
            ]:
                hypotheses[label] = f.online_global_output(
                    scores, v_exp, rescale_o, rescale_l, normalization
                )
            for label, kwargs in [
                ("H3_OWN_ROW_SUM_WEIGHTS", {"own_row_sum": "weights"}),
                ("H3_OWN_ROW_SUM_DENOMINATOR", {"own_row_sum": "denominator"}),
                (
                    "H3_OWN_ROW_SUM_NO_O_RESCALE",
                    {"own_row_sum": "weights", "rescale_o": False},
                ),
                ("H3B_BLOCK_MAX", {"max_mode": "block"}),
                ("H3B_PREVIOUS_MAX", {"max_mode": "previous"}),
                ("H3B_BLOCK_MAX_OMIT_O", {"max_mode": "block", "rescale_o": False}),
            ]:
                hypotheses[label] = online_refined(scores, v_exp, **kwargs)
            fits = []
            for label, output in hypotheses.items():
                fit = {"hypothesis": label, **row_metrics(candidate, output)}
                fits.append(fit)
                for row, residual in enumerate(fit["row_residual_max_abs"]):
                    record = {
                        "case": name,
                        "hypothesis": label,
                        "row": row,
                        "residual_max_abs": residual,
                        "reproduced_1e-6": bool(residual <= 1e-6),
                    }
                    row_records.append(record)
                    print("R133-ROW " + json.dumps(record, sort_keys=True), flush=True)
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
                "control_h1": row_metrics(control, hypotheses["H1_global_row"]),
                "candidate_h1": row_metrics(candidate, hypotheses["H1_global_row"]),
                "fits": fits,
                "best": fits[0],
            }
            (out_dir / f"{name}.json").write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n"
            )
            print(
                "R133-CASE "
                + json.dumps(
                    {
                        "case": name,
                        "best": {
                            k: fits[0][k]
                            for k in (
                                "hypothesis",
                                "residual_max_abs",
                                "rows_reproduced_1e-6",
                                "rows_bitwise",
                            )
                        },
                        "control_h1": {
                            k: result["control_h1"][k]
                            for k in (
                                "residual_max_abs",
                                "rows_reproduced_1e-6",
                                "rows_bitwise",
                            )
                        },
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        (out_dir / "rows.jsonl").write_text(
            "".join(json.dumps(record, sort_keys=True) + "\n" for record in row_records)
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
            f"start_iso={start_iso}\nstart_epoch={start_epoch}\ndone_iso={done_iso}\ndone_epoch={done_epoch}\nelapsed_s={done_epoch - start_epoch}\nfailed={failed}\nrc={rc}\ngpu_used=false\n"
        )
    print(f"R133-SESSION-DONE failed={failed} rc={rc}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
