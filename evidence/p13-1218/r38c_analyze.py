#!/usr/bin/env python3
"""ROUND 38C strict offline gate analyzer."""

import json
import sys
from pathlib import Path


def label(rec):
    if rec.get("hits", 0) == 0:
        return "PATH_COLD"
    if rec.get("inserts", 0) != 0 or rec.get("evictions", 0) != 0:
        return "PATH_CHURNED"
    if rec.get("path_counts", {}).get("pin_first", 0) <= 0:
        return "PATH_CHURNED"
    return "PATH_WARM"


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r38c_analyze.py RAW_DIR OUT_DIR")
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    try:
        cold = json.loads((raw / "cold.json").read_text())
        warm = json.loads((raw / "warm.json").read_text())
    except Exception as exc:  # noqa: BLE001
        (out / "analysis.json").write_text(
            json.dumps({"status": "GATE_FAIL", "problems": [str(exc)]}, indent=2) + "\n"
        )
        (out / "terminal.md").write_text(
            f"# ROUND 38C terminal\n\nSTATUS: GATE_FAIL.\nERRORS: {exc}.\n"
        )
        return 2
    problems = []
    for mode, payload, expected in (
        ("cold", cold, "PATH_COLD"),
        ("warm", warm, "PATH_WARM"),
    ):
        if not payload.get("complete") or len(payload.get("reps", [])) != 4:
            problems.append(mode + " incomplete reps")
        if mode == "warm" and not any(
            rec.get("hits", 0) > 0 and rec.get("inserts", 0) == 0
            for rec in payload.get("warmups", [])
        ):
            problems.append("warm cache was not genuinely armed")
        for rec in payload.get("reps", []):
            rec["path_label"] = label(rec)
            if (
                rec.get("prompt_n") != 420
                or rec.get("error") is not None
                or rec.get("token_count") != 8
                or not rec.get("logits_sha256")
            ):
                problems.append(
                    mode + " rep {} output gate failed".format(rec.get("rep"))
                )
            if rec["path_label"] != expected:
                problems.append(
                    mode + " rep {} strict path gate failed".format(rec.get("rep"))
                )
    cold_reps = cold.get("reps", [])
    warm_reps = warm.get("reps", [])
    token_match = len(cold_reps) == len(warm_reps) == 4 and all(
        a.get("generated_token_ids") == b.get("generated_token_ids")
        for a, b in zip(cold_reps, warm_reps)
    )
    logits_match = len(cold_reps) == len(warm_reps) == 4 and all(
        a.get("logits_sha256") == b.get("logits_sha256")
        for a, b in zip(cold_reps, warm_reps)
    )
    read = (
        "TWO_KERNELS_SAME_ARITHMETIC_STRUCTURAL_FIX_CANDIDATE"
        if token_match and logits_match
        else "DENSE_PATH_PRECISION_SUBSTITUTE_C13"
    )
    result = {
        "status": "PASS" if not problems else "GATE_FAIL",
        "problems": problems,
        "cold": cold,
        "warm": warm,
        "comparison": {
            "token_stream_match": token_match,
            "logits_checksum_match": logits_match,
        },
        "read": read,
    }
    (out / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = ["# ROUND 38C terminal", "", "STATUS: {}.".format(result["status"])]
    for mode, payload in (("COLD", cold), ("WARM", warm)):
        lines.append(
            "ARM {} N={} threshold_env={} wmma_env={} prompt_sha256={}.".format(
                mode,
                payload.get("N"),
                payload.get("threshold_env"),
                payload.get("wmma_env", "unset"),
                payload.get("prompt_sha256"),
            )
        )
        for rec in payload.get("reps", []):
            lines.append(
                "REP {} rep={} hits={} inserts={} evictions={} decide_lines={} path_counts={} path_label={} token_count={} stream_sha={} logits_sha256={} error={}.".format(
                    mode,
                    rec.get("rep"),
                    rec.get("hits"),
                    rec.get("inserts"),
                    rec.get("evictions"),
                    rec.get("decide_lines"),
                    json.dumps(rec.get("path_counts", {}), sort_keys=True),
                    rec.get("path_label"),
                    rec.get("token_count"),
                    rec.get("stream_sha"),
                    rec.get("logits_sha256"),
                    rec.get("error"),
                )
            )
            lines.append(
                "REP {} rep={} TOKENS: {}.".format(
                    mode, rec.get("rep"), json.dumps(rec.get("generated_token_ids"))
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
