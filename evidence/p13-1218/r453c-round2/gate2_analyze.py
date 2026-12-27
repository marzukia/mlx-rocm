"""R453c round-2 GATE 2 analyzer: both bases, paired difference, acceptance."""
import json
import statistics
import sys
from pathlib import Path

# anchors (harness/pins/llama-anchors-9070xt-1209.json): gen basis
ANCHORS = {
    "phi4-mini": {"gen_n": 512, "eval_ms": 4584.753, "anchor_tok_s": 1000 * 512 / 4584.753},
    "mistral-7b": {"gen_n": 300, "eval_ms": 2751.725, "anchor_tok_s": 1000 * 300 / 2751.725},
}
L80 = {"phi4-mini": 0.8 * 111.7, "mistral-7b": 0.8 * 109.0}
F32_COST = {"phi4-mini": 2.855750, "mistral-7b": None}  # phi4 measured on-off delta


def load(out, face, pair, arm):
    p = Path(out) / face / f"pair{pair}-{arm}" / f"{face}-unprofiled.json"
    return json.loads(p.read_text())


def arm_stats(runs):
    med = [r["steady"]["median_decode_ms"] for r in runs]
    return {
        "n": len(runs),
        "median_decode_ms_mean": statistics.mean(med),
        "median_decode_ms_sd": statistics.stdev(med) if len(med) > 1 else 0.0,
        "median_decode_ms_sem": statistics.stdev(med) / (len(med) ** 0.5) if len(med) > 1 else 0.0,
        "three_se": 3 * (statistics.stdev(med) / (len(med) ** 0.5)) if len(med) > 1 else 0.0,
        "per_run": med,
    }


def main():
    out = sys.argv[1]
    summary = {}
    for face in ("phi4-mini", "mistral-7b"):
        gen = ANCHORS[face]["gen_n"]
        anchor = ANCHORS[face]["anchor_tok_s"]
        board_runs = [load(out, face, p, "board") for p in range(3)]
        cand_runs = [load(out, face, p, "candidate") for p in range(3)]
        b = arm_stats(board_runs)
        c = arm_stats(cand_runs)
        b_tok_s_lane = [1000 * (gen - 1) / m for m in b["per_run"]]
        b_tok_s_gen = [1000 * gen / m for m in b["per_run"]]
        c_tok_s_lane = [1000 * (gen - 1) / m for m in c["per_run"]]
        c_tok_s_gen = [1000 * gen / m for m in c["per_run"]]
        paired = [
            cand_runs[i]["steady"]["median_decode_ms"] - board_runs[i]["steady"]["median_decode_ms"]
            for i in range(3)
        ]
        p_mean = statistics.mean(paired)
        p_sd = statistics.stdev(paired) if len(paired) > 1 else 0.0
        p_sem = p_sd / (len(paired) ** 0.5) if len(paired) > 1 else 0.0

        def cache_peaks(runs):
            return [
                max(r["reps"][i]["cache_peak"] for i in range(1, len(r["reps"]))) for r in runs
            ]

        model_bytes = {
            "board": board_runs[0]["packed_model_file_bytes"],
            "candidate": cand_runs[0]["packed_model_file_bytes"],
        }
        rec = None
        if F32_COST[face] is not None:
            rec = (F32_COST[face] - p_mean) / F32_COST[face]
        summary[face] = {
            "gen_n": gen,
            "anchor_tok_s_gen_basis": anchor,
            "anchor_prints": f"{anchor:.1f}",
            "board": {
                **b,
                "tok_s_lane_mean": statistics.mean(b_tok_s_lane),
                "tok_s_gen_mean": statistics.mean(b_tok_s_gen),
                "pct_of_anchor_lane_basis": 100 * statistics.mean(b_tok_s_lane) / anchor,
                "pct_of_anchor_gen_basis": 100 * statistics.mean(b_tok_s_gen) / anchor,
                "cache_peak_steady_max": max(cache_peaks(board_runs)),
                "streams": [r["output_gate"].get("stream_sha") for r in board_runs],
                "valid_flags": [r.get("valid") for r in board_runs],
                "wheel_md5": board_runs[0]["wheel_so_md5"],
                "repo_head": board_runs[0]["repo_head"],
            },
            "candidate": {
                **c,
                "tok_s_lane_mean": statistics.mean(c_tok_s_lane),
                "tok_s_gen_mean": statistics.mean(c_tok_s_gen),
                "pct_of_anchor_lane_basis": 100 * statistics.mean(c_tok_s_lane) / anchor,
                "pct_of_anchor_gen_basis": 100 * statistics.mean(c_tok_s_gen) / anchor,
                "cache_peak_steady_max": max(cache_peaks(cand_runs)),
                "streams": [r["output_gate"].get("stream_sha") for r in cand_runs],
                "valid_flags": [r.get("valid") for r in cand_runs],
                "wheel_md5": cand_runs[0]["wheel_so_md5"],
                "repo_head": cand_runs[0]["repo_head"],
            },
            "paired_diff_ms_per_token": {
                "per_pair": paired,
                "mean": p_mean,
                "sd": p_sd,
                "sem": p_sem,
                "three_se": 3 * p_sem,
            },
            "l80_line": L80[face],
            "candidate_lane_ok": statistics.mean(c_tok_s_lane) >= L80[face],
            "f32_cost_recovery_fraction": rec,
            "model_file_bytes": model_bytes,
            "model_file_bytes_identical": model_bytes["board"] == model_bytes["candidate"],
        }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
