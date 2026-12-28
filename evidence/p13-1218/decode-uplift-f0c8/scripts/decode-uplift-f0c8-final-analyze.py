import json
import math
import statistics
from pathlib import Path

CURRENT_BASE = Path("/var/tmp/decode-uplift-f0c8/battery")
FINAL_BASE = Path("/var/tmp/decode-uplift-f0c8/battery-final")
OUT = Path("/var/tmp/decode-uplift-f0c8")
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
        "repo_head": "39a50e7d70a6e6586a6f3645ed914e8bd9369250",
        "wheel": "b86f30ec5071bd42b29398f738d87a84",
    },
    "final": {
        "repo_head": "6f7510fadf42fd6c2185566c7f0c732fc07bf274",
        "wheel": "23c5d178d906c00925044208dc6e97d0",
    },
}


def load(base, face, pair, arm):
    path = base / face / f"pair{pair}-{arm}" / f"{face}-unprofiled.json"
    data = json.loads(path.read_text())
    checks = {
        "valid": data.get("valid") is True,
        "complete": data.get("complete") is True,
        "stream_stable": data.get("stream_stable") is True,
        "counter_layout_valid": data.get("counter_layout_valid") is True,
        "repo_head": data.get("repo_head") == EXPECTED[arm]["repo_head"],
        "wheel": data.get("wheel_so_md5") == EXPECTED[arm]["wheel"],
    }
    return data, checks


report = {"all_arms_valid": True, "faces": {}}
for face in FACES:
    arms = {}
    for arm, base in (("current", CURRENT_BASE), ("final", FINAL_BASE)):
        runs = []
        for pair in range(3):
            data, checks = load(base, face, pair, arm)
            report["all_arms_valid"] = report["all_arms_valid"] and all(checks.values())
            runs.append(
                {
                    "pair": pair,
                    "checks": checks,
                    "median_decode_ms": data["steady"]["median_decode_ms"],
                    "decode_tok_s": data["steady"]["decode_tok_s"],
                    "output_gate": data.get("output_gate", {}),
                }
            )
        values = [run["decode_tok_s"] for run in runs]
        mean = statistics.mean(values)
        arms[arm] = {
            "runs": runs,
            "tok_s_mean": mean,
            "tok_s_median": statistics.median(values),
            "pct_anchor_mean": 100 * mean / ANCHORS[face],
            "margin_80_tok_s": mean - 0.8 * ANCHORS[face],
        }
    deltas = [
        arms["final"]["runs"][pair]["median_decode_ms"]
        - arms["current"]["runs"][pair]["median_decode_ms"]
        for pair in range(3)
    ]
    three_se = (
        3 * statistics.stdev(deltas) / math.sqrt(len(deltas))
        if len(deltas) > 1
        else 0.0
    )
    token_streams = [
        json.dumps(run["output_gate"].get("generated_token_ids"))
        for arm in arms.values()
        for run in arm["runs"]
    ]
    logits = [
        run["output_gate"].get("logits_sha256")
        for arm in arms.values()
        for run in arm["runs"]
    ]
    report["faces"][face] = {
        "arms": arms,
        "paired_final_minus_current_ms": {
            "mean": statistics.mean(deltas),
            "three_se": three_se,
            "values": deltas,
        },
        "tokens_match": len(set(token_streams)) == 1,
        "logits_match": len(set(logits)) == 1
        and all(value is not None for value in logits),
    }
    current = arms["current"]
    final = arms["final"]
    print(
        f"{face}\tcurrent={current['tok_s_mean']:.3f} ({current['pct_anchor_mean']:.2f}%)"
        f"\tfinal={final['tok_s_mean']:.3f} ({final['pct_anchor_mean']:.2f}%)"
        f"\tmargin80={final['margin_80_tok_s']:.3f}"
        f"\tpaired_ms={report['faces'][face]['paired_final_minus_current_ms']['mean']:.3f}"
        f"\ttokens_match={report['faces'][face]['tokens_match']}"
        f"\tlogits_match={report['faces'][face]['logits_match']}"
    )

report["scope"] = {
    "exactness_gate_changed": False,
    "anchor_changed": False,
    "answer_key_changed": False,
    "board_row_changed": False,
    "merge_claimed": False,
    "deploy_claimed": False,
    "vllm_changed": False,
}
(OUT / "analysis-final.json").write_text(
    json.dumps(report, indent=2, sort_keys=True) + "\n"
)
lines = [
    "# Final decode uplift battery — current PR head versus final head",
    "",
    f"All arms valid: {report['all_arms_valid']}. Protocol: seven faces, three rotated pairs, six repetitions per arm, cold excluded.",
    "",
    "Speeds are means of per-arm decode tok/s. Percentages use the frozen printed anchors. Exactness comparisons are diagnostic only; the exactness gate is unchanged.",
    "",
]
for face in FACES:
    item = report["faces"][face]
    current = item["arms"]["current"]
    final = item["arms"]["final"]
    lines.append(
        f"- {face}: current {current['tok_s_mean']:.3f} tok/s ({current['pct_anchor_mean']:.2f}%); "
        f"final {final['tok_s_mean']:.3f} tok/s ({final['pct_anchor_mean']:.2f}%); "
        f"final margin to 80% {final['margin_80_tok_s']:.3f} tok/s; "
        f"paired final-current {item['paired_final_minus_current_ms']['mean']:.3f} ms; "
        f"tokens_match={item['tokens_match']}; logits_match={item['logits_match']}."
    )
lines += [
    "",
    f"Current head: {EXPECTED['current']['repo_head']}; wheel MD5 {EXPECTED['current']['wheel']}.",
    f"Final head: {EXPECTED['final']['repo_head']}; wheel MD5 {EXPECTED['final']['wheel']}.",
    "No gate, anchor, answer-key, board-row, merge, deploy, or vLLM change is claimed.",
]
(OUT / "REPORT-final.md").write_text("\n".join(lines) + "\n")
if not report["all_arms_valid"]:
    raise SystemExit(5)
