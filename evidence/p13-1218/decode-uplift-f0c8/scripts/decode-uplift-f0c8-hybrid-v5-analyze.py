import json
import statistics
from pathlib import Path

BASE = Path("/var/tmp/decode-uplift-f0c8/hybrid-final")
OUT = BASE.parent
FACES = ["phi4-mini", "gemma-4-e4b"]
ANCHORS = {"phi4-mini": 111.7, "gemma-4-e4b": 107.8}
HEAD = "6f7510fadf42fd6c2185566c7f0c732fc07bf274"
WHEEL = "23c5d178d906c00925044208dc6e97d0"


def load(face, arm, rep):
    path = BASE / face / arm / f"rep{rep}" / f"{face}-{arm}.json"
    data = json.loads(path.read_text())
    checks = {
        "valid": data.get("valid") is True,
        "complete": data.get("complete") is True,
        "stream_stable": data.get("stream_stable") is True,
        "repo_head": data.get("repo_head") == HEAD,
        "wheel": data.get("wheel_so_md5") == WHEEL,
    }
    return data, checks


def full_streams(data):
    return [
        r["generated_token_ids"]
        for r in data.get("reps", [])
        if not r.get("cold") and "generated_token_ids" in r
    ]


report = {"processes_per_arm": 5, "all_arms_valid": True, "faces": {}}
for face in FACES:
    arms = {}
    for arm in ("hybrid", "full-off"):
        runs = []
        for rep in range(5):
            data, checks = load(face, arm, rep)
            report["all_arms_valid"] = report["all_arms_valid"] and all(checks.values())
            runs.append({"rep": rep, "checks": checks, "data": data})
        rates = [r["data"]["decode_tok_s_lane"] for r in runs]
        walls = [r["data"]["steady"]["median_decode_ms"] for r in runs]
        arms[arm] = {
            "runs": runs,
            "decode_tok_s_median": statistics.median(rates),
            "decode_tok_s_spread": max(rates) - min(rates),
            "decode_tok_s_mean": statistics.mean(rates),
            "decode_ms_median": statistics.median(walls),
            "decode_ms_spread": max(walls) - min(walls),
            "pct_anchor_median": 100 * statistics.median(rates) / ANCHORS[face],
        }
    hybrid = arms["hybrid"]
    full_off = arms["full-off"]
    paired = [
        full_off["runs"][i]["data"]["steady"]["median_decode_ms"]
        - hybrid["runs"][i]["data"]["steady"]["median_decode_ms"]
        for i in range(5)
    ]
    full_equal = all(
        full_streams(hybrid["runs"][i]["data"])
        == full_streams(full_off["runs"][i]["data"])
        for i in range(5)
    )
    logits = [
        r["data"].get("output_gate", {}).get("logits_sha256")
        for arm in arms.values()
        for r in arm["runs"]
    ]
    report["faces"][face] = {
        "arms": arms,
        "paired_full_off_minus_hybrid_ms": {
            "median": statistics.median(paired),
            "spread": max(paired) - min(paired),
            "mean": statistics.mean(paired),
            "values": paired,
        },
        "full_streams_match": full_equal,
        "logits_match": len(set(logits)) == 1
        and all(value is not None for value in logits),
        "output_gate_logits": sorted(set(logits)),
    }
    print(
        f'{face}\thybrid_median={hybrid["decode_tok_s_median"]:.6f}\tfull_off_median={full_off["decode_tok_s_median"]:.6f}\thybrid_pct={hybrid["pct_anchor_median"]:.6f}\thybrid_spread={hybrid["decode_tok_s_spread"]:.6f}\tfull_streams_match={full_equal}\tlogits_match={report["faces"][face]["logits_match"]}'
    )
    for arm in arms.values():
        for run in arm["runs"]:
            run.pop("data", None)
report["scope"] = {
    "exactness_gate_changed": False,
    "anchor_changed": False,
    "answer_key_changed": False,
    "board_row_changed": False,
    "merge_claimed": False,
    "deploy_claimed": False,
    "vllm_changed": False,
}
(OUT / "analysis-hybrid-v5.json").write_text(
    json.dumps(report, indent=2, sort_keys=True) + "\n"
)
lines = [
    "# Five-process hybrid decode evidence",
    "",
    f'All arm validity checks: {report["all_arms_valid"]}. Each arm has five OS processes; values are medians and spreads across per-process steady medians.',
    "",
    "Speeds use the frozen printed anchors. Full-stream and logits comparisons are diagnostic; the exactness gate is unchanged.",
    "",
]
for face in FACES:
    item = report["faces"][face]
    hybrid = item["arms"]["hybrid"]
    full_off = item["arms"]["full-off"]
    lines.append(
        f'- {face}: hybrid median {hybrid["decode_tok_s_median"]:.6f} tok/s ({hybrid["pct_anchor_median"]:.6f}%), spread {hybrid["decode_tok_s_spread"]:.6f}; full-off median {full_off["decode_tok_s_median"]:.6f} tok/s ({full_off["pct_anchor_median"]:.6f}%), spread {full_off["decode_tok_s_spread"]:.6f}; paired full-off-hybrid median {item["paired_full_off_minus_hybrid_ms"]["median"]:.6f} ms; full_streams_match={item["full_streams_match"]}; logits_match={item["logits_match"]}.'
    )
lines += [
    "",
    f"Head: {HEAD}; wheel MD5 {WHEEL}.",
    "No gate, anchor, answer-key, board-row, merge, deploy, or vLLM change is claimed.",
]
(OUT / "REPORT-hybrid-v5.md").write_text("\n".join(lines) + "\n")
if not report["all_arms_valid"]:
    raise SystemExit(5)
