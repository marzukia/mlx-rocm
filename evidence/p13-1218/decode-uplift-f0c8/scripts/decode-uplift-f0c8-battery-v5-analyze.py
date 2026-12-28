import json
import statistics
from pathlib import Path

BASE = Path("/var/tmp/decode-uplift-f0c8")
OUT = BASE
FACES = [
    "gemma-4-e4b",
    "llama31-8b",
    "nemotron-e4b",
    "qwen35-4b",
    "llama32-3b",
    "mistral-7b",
    "phi4-mini",
]
ANCHORS = {
    "gemma-4-e4b": 107.8,
    "llama31-8b": 103.9,
    "nemotron-e4b": 95.5,
    "qwen35-4b": 133.2,
    "llama32-3b": 190.5,
    "mistral-7b": 109.0,
    "phi4-mini": 111.7,
}
EXPECTED = {
    "current": {
        "head": "39a50e7d70a6e6586a6f3645ed914e8bd9369250",
        "wheel": "b86f30ec5071bd42b29398f738d87a84",
        "base": BASE / "battery",
        "suffix": "current",
    },
    "final": {
        "head": "6f7510fadf42fd6c2185566c7f0c732fc07bf274",
        "wheel": "23c5d178d906c00925044208dc6e97d0",
        "base": BASE / "battery-final",
        "suffix": "final",
    },
}


def load(face, pair, arm):
    spec = EXPECTED[arm]
    path = (
        spec["base"] / face / f'pair{pair}-{spec["suffix"]}' / f"{face}-unprofiled.json"
    )
    data = json.loads(path.read_text())
    checks = {
        "valid": data.get("valid") is True,
        "complete": data.get("complete") is True,
        "stream_stable": data.get("stream_stable") is True,
        "counter_layout_valid": data.get("counter_layout_valid") is True,
        "repo_head": data.get("repo_head") == spec["head"],
        "wheel": data.get("wheel_so_md5") == spec["wheel"],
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
    for arm in ("current", "final"):
        runs = []
        for pair in range(5):
            data, checks = load(face, pair, arm)
            report["all_arms_valid"] = report["all_arms_valid"] and all(checks.values())
            runs.append({"pair": pair, "checks": checks, "data": data})
        rates = [r["data"]["steady"]["decode_tok_s"] for r in runs]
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
    current = arms["current"]
    final = arms["final"]
    paired = [
        final["runs"][i]["data"]["steady"]["median_decode_ms"]
        - current["runs"][i]["data"]["steady"]["median_decode_ms"]
        for i in range(5)
    ]
    full_equal = all(
        full_streams(final["runs"][i]["data"])
        == full_streams(current["runs"][i]["data"])
        for i in range(5)
    )
    logits = [
        r["data"].get("output_gate", {}).get("logits_sha256")
        for arm in arms.values()
        for r in arm["runs"]
    ]
    report["faces"][face] = {
        "arms": arms,
        "paired_final_minus_current_ms": {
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
        f'{face}\tcurrent_median={current["decode_tok_s_median"]:.6f}\tfinal_median={final["decode_tok_s_median"]:.6f}\tfinal_pct={final["pct_anchor_median"]:.6f}\tfinal_spread={final["decode_tok_s_spread"]:.6f}\tfull_streams_match={full_equal}\tlogits_match={report["faces"][face]["logits_match"]}'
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
(OUT / "analysis-v5.json").write_text(
    json.dumps(report, indent=2, sort_keys=True) + "\n"
)
lines = [
    "# Five-process decode uplift battery",
    "",
    f'All arm validity checks: {report["all_arms_valid"]}. Each arm has five OS processes; values are medians and spreads across per-process steady medians.',
    "",
    "Speeds use the frozen printed anchors. Full-stream and logits comparisons are diagnostic; the exactness gate is unchanged.",
    "",
]
for face in FACES:
    item = report["faces"][face]
    current = item["arms"]["current"]
    final = item["arms"]["final"]
    lines.append(
        f'- {face}: current median {current["decode_tok_s_median"]:.6f} tok/s ({current["pct_anchor_median"]:.6f}%); final median {final["decode_tok_s_median"]:.6f} tok/s ({final["pct_anchor_median"]:.6f}%), spread {final["decode_tok_s_spread"]:.6f} tok/s; paired final-current median {item["paired_final_minus_current_ms"]["median"]:.6f} ms; full_streams_match={item["full_streams_match"]}; logits_match={item["logits_match"]}.'
    )
lines += [
    "",
    "Current head: 39a50e7d70a6e6586a6f3645ed914e8bd9369250; wheel MD5 b86f30ec5071bd42b29398f738d87a84.",
    "Final head: 6f7510fadf42fd6c2185566c7f0c732fc07bf274; wheel MD5 23c5d178d906c00925044208dc6e97d0.",
    "No gate, anchor, answer-key, board-row, merge, deploy, or vLLM change is claimed.",
]
(OUT / "REPORT-v5.md").write_text("\n".join(lines) + "\n")
if not report["all_arms_valid"]:
    raise SystemExit(5)
