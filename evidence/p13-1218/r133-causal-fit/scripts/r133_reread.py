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
import r133_refined as r


def make_hypotheses(case, q, k, v):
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
        ("H3_OWN_ROW_SUM_NO_O_RESCALE", {"own_row_sum": "weights", "rescale_o": False}),
        ("H3B_BLOCK_MAX", {"max_mode": "block"}),
        ("H3B_PREVIOUS_MAX", {"max_mode": "previous"}),
        ("H3B_BLOCK_MAX_OMIT_O", {"max_mode": "block", "rescale_o": False}),
    ]:
        hypotheses[label] = r.online_refined(scores, v_exp, **kwargs)
    return hypotheses


def row_max(delta):
    return np.max(delta, axis=-1).max(axis=(0, 1))


def main():
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    start_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    start_epoch = int(time.time())
    failed = 0
    rc = 0
    all_rows = []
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
            candidate = f.load_array(f.array_path(f.ROOTS["r131"], 1, name))
            control = f.load_array(f.array_path(f.ROOTS["r131"], 0, name))
            hypotheses = make_hypotheses(case, q, k, v)
            floor = row_max(np.abs(control - hypotheses["H1_global_row"]))
            candidate_residuals = {
                label: row_max(np.abs(candidate - output))
                for label, output in hypotheses.items()
            }
            shipped_residuals = {
                label: row_max(np.abs(control - output))
                for label, output in hypotheses.items()
            }
            labels = sorted(hypotheses)
            global_order = sorted(
                labels,
                key=lambda label: (float(np.mean(candidate_residuals[label])), label),
            )
            winner = global_order[0]
            runner_up = global_order[1]
            per_row = []
            fit_count = 0
            for row in range(case["rows"]):
                ordered = sorted(
                    labels,
                    key=lambda label: (float(candidate_residuals[label][row]), label),
                )
                row_winner, row_runner = ordered[0], ordered[1]
                winner_residual = float(candidate_residuals[row_winner][row])
                runner_residual = float(candidate_residuals[row_runner][row])
                floor_value = float(floor[row])
                fit = (
                    winner_residual <= floor_value
                    and runner_residual > winner_residual
                    and runner_residual >= 10 * max(winner_residual, 1e-12)
                )
                fit_count += int(fit)
                record = {
                    "case": name,
                    "row": row,
                    "winner": row_winner,
                    "runner_up": row_runner,
                    "winner_residual_max_abs": winner_residual,
                    "runner_up_residual_max_abs": runner_residual,
                    "shipped_reference_floor_max_abs": floor_value,
                    "fit": fit,
                    "winner_shipped_residual_max_abs": float(
                        shipped_residuals[row_winner][row]
                    ),
                    "runner_up_shipped_residual_max_abs": float(
                        shipped_residuals[row_runner][row]
                    ),
                }
                per_row.append(record)
                all_rows.append(record)
            result = {
                "case": name,
                "input_sha256": input_sha,
                "input_digest_match": True,
                "ranking_basis": "candidate minus hypothesis; floor is shipped control minus H1 reference",
                "winner": winner,
                "runner_up": runner_up,
                "winner_residual_max_abs": float(np.max(candidate_residuals[winner])),
                "runner_up_residual_max_abs": float(
                    np.max(candidate_residuals[runner_up])
                ),
                "winner_residual_mean_abs": float(np.mean(candidate_residuals[winner])),
                "runner_up_residual_mean_abs": float(
                    np.mean(candidate_residuals[runner_up])
                ),
                "shipped_reference_floor_max_abs": float(np.max(floor)),
                "rows_reproduced": fit_count,
                "total_rows": case["rows"],
                "status": "FIT_" + winner if fit_count else "R133_REAL_NEGATIVE",
                "per_row": per_row,
            }
            (out_dir / f"{name}.json").write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n"
            )
            print(
                "R133-REREAD-CASE "
                + json.dumps(
                    {
                        k: result[k]
                        for k in (
                            "case",
                            "status",
                            "winner",
                            "runner_up",
                            "winner_residual_max_abs",
                            "runner_up_residual_max_abs",
                            "shipped_reference_floor_max_abs",
                            "rows_reproduced",
                            "total_rows",
                        )
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        (out_dir / "rows.jsonl").write_text(
            "".join(json.dumps(record, sort_keys=True) + "\n" for record in all_rows)
        )
        rc = 0
    except Exception as error:
        failed = 1
        rc = 1
        print(
            f"R133-REREAD-ABORT {type(error).__name__}: {error}",
            file=sys.stderr,
            flush=True,
        )
        raise
    finally:
        done_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        done_epoch = int(time.time())
        (out_dir / "session.env").write_text(
            f"start_iso={start_iso}\nstart_epoch={start_epoch}\ndone_iso={done_iso}\ndone_epoch={done_epoch}\nelapsed_s={done_epoch - start_epoch}\nfailed={failed}\nrc={rc}\ngpu_used=false\n"
        )
    print(f"R133-REREAD-SESSION-DONE failed={failed} rc={rc}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
