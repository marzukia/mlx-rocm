#!/usr/bin/env python3
"""ROUND 35B/38 offline gate analyzer."""

import json
import sys
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text())


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r38_analyze.py RAW_DIR OUT_DIR")
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    problems = []
    try:
        r35 = load(raw / "r35b.json")
        cold = load(raw / "cold.json")["arm"]
        warm = load(raw / "warm.json")["arm"]
    except Exception as exc:  # noqa: BLE001
        result = {"status": "GATE_FAIL", "problems": [str(exc)]}
        (out / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
        (out / "terminal.md").write_text(
            f"# ROUND 35B/38 terminal\n\nSTATUS: GATE_FAIL.\nERRORS: {exc}.\n"
        )
        return 2
    if r35.get("status") != "PASS" or r35.get("prompt_n") != 420 or r35.get("rc") != 0:
        problems.append("R35B exact 420-token gate failed")
    for label, arm, expected in (
        ("cold", cold, "PATH_COLD"),
        ("warm", warm, "PATH_WARM"),
    ):
        if arm.get("prompt_n") != 978:
            problems.append(label + " prompt token count mismatch")
        if arm.get("error") is not None or arm.get("token_count") != 8:
            problems.append(label + " output gate failed")
        if not arm.get("logits_sha256"):
            problems.append(label + " logits checksum missing")
        if arm.get("path_label") != expected:
            problems.append(label + " path gate failed")
    token_match = cold.get("generated_token_ids") == warm.get("generated_token_ids")
    logits_match = cold.get("logits_sha256") == warm.get("logits_sha256")
    read = (
        "FAST_PATH_SAME_ARITHMETIC_STRUCTURAL_FIX_CANDIDATE"
        if token_match and logits_match
        else "PRECISION_PATH_C13_BOUGHT_BY_SUBSTITUTION"
    )
    result = {
        "status": "PASS" if not problems else "GATE_FAIL",
        "problems": problems,
        "r35b": r35,
        "cold": cold,
        "warm": warm,
        "comparison": {
            "token_stream_match": token_match,
            "logits_checksum_match": logits_match,
            "cold_stream_sha": cold.get("stream_sha"),
            "warm_stream_sha": warm.get("stream_sha"),
            "cold_logits_sha256": cold.get("logits_sha256"),
            "warm_logits_sha256": warm.get("logits_sha256"),
        },
        "read": read,
    }
    (out / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# ROUND 35B/38 terminal",
        "",
        "STATUS: {}.".format(result["status"]),
        "R35B: rc={} requested_n={} prompt_n={} wall_ms={} tok_s={} path_label={} counters={} logits_sha256={}.".format(
            r35.get("rc"),
            r35.get("requested_n"),
            r35.get("prompt_n"),
            r35.get("wall_ms"),
            r35.get("tok_s"),
            r35.get("path_label"),
            r35.get("counters"),
            r35.get("logits_sha256"),
        ),
    ]
    for label, arm in (("COLD", cold), ("WARM", warm)):
        lines.append(
            "R38 {}: N={} prompt_n={} hits={} inserts={} evictions={} decide_lines={} path_counts={} path_label={} token_count={} stream_sha={} logits_sha256={} error={}.".format(
                label,
                arm.get("N"),
                arm.get("prompt_n"),
                arm.get("hits"),
                arm.get("inserts"),
                arm.get("evictions"),
                arm.get("decide_lines"),
                json.dumps(arm.get("path_counts", {}), sort_keys=True),
                arm.get("path_label"),
                arm.get("token_count"),
                arm.get("stream_sha"),
                arm.get("logits_sha256"),
                arm.get("error"),
            )
        )
        lines.append(
            "R38 {} TOKENS: {}.".format(
                label, json.dumps(arm.get("generated_token_ids"))
            )
        )
    lines.append(
        "COMPARISON: {}.".format(json.dumps(result["comparison"], sort_keys=True))
    )
    lines.append(f"READ: {read}.")
    if problems:
        lines.append("ERRORS: {}.".format("; ".join(problems)))
    lines.append(
        "No percentages, PR, anchor change, or engine change; actual elapsed time remains in session.log."
    )
    (out / "terminal.md").write_text("\n".join(lines) + "\n")
    return 0 if not problems else 2


if __name__ == "__main__":
    sys.exit(main())
