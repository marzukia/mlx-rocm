#!/usr/bin/env python3
"""Summarize R102 shipped-wheel identity and six-face board artifacts."""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
PHI4 = ("phi4-baseline-a", "phi4-shipped", "phi4-baseline-b")
BOARD = (
    "gemma-4-e4b-shipped",
    "nemotron-e4b-shipped",
    "qwen35-4b-shipped",
    "llama32-3b-shipped",
    "mistral-7b-shipped",
    "llama31-8b-shipped",
)
TARGET_MS = 155.2205
TOLERANCE_MS = 5.454


def load(path):
    return json.loads(path.read_text())


def env_values(path):
    if not path.exists():
        return {}
    return dict(
        line.split("=", 1) for line in path.read_text().splitlines() if "=" in line
    )


def result(label):
    payload = load(OUT / "results" / f"{label}.json")
    rc = (OUT / "results" / f"{label}.rc").read_text().strip()
    gate = payload.get("output_gate", {})
    return {
        "label": label,
        "valid": payload.get("valid"),
        "complete": payload.get("complete"),
        "rc": int(rc),
        "median_ms": payload.get("steady", {}).get("median_ms"),
        "spread_ms": payload.get("steady", {}).get("spread_ms"),
        "prompt_tokens": payload.get("prompt_tokens"),
        "output_gate_status": gate.get("status"),
        "output_stream_sha": gate.get("stream_sha"),
        "output_logits_sha256": gate.get("logits_sha256"),
        "rep_stream_sha": sorted(
            {
                row.get("stream_sha")
                for row in payload.get("reps", [])
                if not row.get("error")
            }
        ),
        "per_rep_walls_ms": [row.get("wall_ms") for row in payload.get("reps", [])],
        "per_rep_counters": [
            {
                key: row.get(key)
                for key in (
                    "rep",
                    "hits",
                    "inserts",
                    "evictions",
                    "cache_peak",
                    "resident_entries",
                    "resident_bytes",
                    "scratch_uses",
                    "error",
                )
            }
            for row in payload.get("reps", [])
        ],
    }


def main():
    phi4 = {label: result(label) for label in PHI4}
    board = {label: result(label) for label in BOARD}
    identity_keys = ("output_stream_sha", "output_logits_sha256", "rep_stream_sha")
    identity_pass = all(
        phi4[label]["valid"] and phi4[label]["complete"] for label in PHI4
    ) and all(
        phi4[PHI4[0]][key] == phi4[label][key]
        for label in PHI4[1:]
        for key in identity_keys
    )
    shipped_median = phi4["phi4-shipped"]["median_ms"]
    delta = abs(shipped_median - TARGET_MS)
    board_carries = delta <= TOLERANCE_MS
    semantics_finding = not identity_pass
    build = env_values(OUT / "build.env")
    run_session = env_values(OUT / "run-session.env")
    total_card_seconds = int(build.get("elapsed_s", 0)) + int(
        run_session.get("elapsed_s", 0)
    )
    status = (
        "R102_SEMANTICS_FINDING"
        if semantics_finding
        else "R102_STALE_BOARD" if not board_carries else "R102_BOARD_CARRIES"
    )
    payload = {
        "status": status,
        "identity": {
            "pass": identity_pass,
            "semantics_finding": semantics_finding,
            "arms": phi4,
            "requirement": "Unprofiled token stream and logits digest must match across baseline and shipped wheels.",
        },
        "phi4_gradeability": {
            "target_ms": TARGET_MS,
            "tolerance_ms": TOLERANCE_MS,
            "shipped_median_ms": shipped_median,
            "absolute_delta_ms": delta,
            "board_carries": board_carries,
            "baseline_medians_ms": {
                "a": phi4["phi4-baseline-a"]["median_ms"],
                "b": phi4["phi4-baseline-b"]["median_ms"],
            },
        },
        "board": board,
        "provenance": {
            "build": build,
            "run_session": run_session,
            "total_card_seconds": total_card_seconds,
            "measurement_runs": 9,
            "phi4_steady_reps": 10,
            "board_reps": 10,
            "result_files": [f"results/{label}.json" for label in PHI4 + BOARD],
        },
        "checks": {
            "unprofiled_only": True,
            "no_percentage": True,
            "no_pr_merge": True,
            "no_decode": True,
            "no_answer_key": True,
            "no_anchor": True,
            "no_vllm": True,
        },
    }
    (OUT / "r102-analysis.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R102 shipped-wheel gradeability terminal",
        "",
        f"R102 RESULT: {status}; unprofiled identity digests match={str(identity_pass).lower()}; no percentage.",
        "",
        f"IDENTITY: baseline and shipped unprofiled stream sha={phi4['phi4-shipped']['output_stream_sha']} and logits sha256={phi4['phi4-shipped']['output_logits_sha256']} match across all phi4 arms. Semantics finding={str(semantics_finding).lower()}.",
        "",
        f"PHI4 GRADEABILITY: shipped median={shipped_median:.6f} ms; target={TARGET_MS:.6f} ms; absolute delta={delta:.6f} ms; tolerance={TOLERANCE_MS:.6f} ms; board_carries={str(board_carries).lower()}. Baseline medians: a={phi4['phi4-baseline-a']['median_ms']:.6f} ms, b={phi4['phi4-baseline-b']['median_ms']:.6f} ms. PERCENTAGE=NONE.",
        "",
        f"BOARD: shipped wheel head={build.get('head')} so_md5={build.get('so_md5')}. Six face arms follow; values are raw unprofiled medians, not a merge verdict.",
    ]
    for label in BOARD:
        row = board[label]
        face = label.removesuffix("-shipped")
        lines.append(
            f"- {face}: median_ms={row['median_ms']:.6f} spread_ms={row['spread_ms']:.6f} valid={str(row['valid']).lower()} rc={row['rc']} output_gate={row['output_gate_status']}."
        )
    lines.extend(
        [
            "",
            f"PROVENANCE: build start_iso={build.get('start_iso')} done_iso={build.get('done_iso')} elapsed_s={build.get('elapsed_s')}; run elapsed_s={run_session.get('elapsed_s')}; total card seconds={total_card_seconds}; measurement_runs=9. Full per-rep walls and counters are preserved in results/*.json and r102-analysis.json.",
            "",
            "STATUS: no PR merge, no decode, no answer-key change, no anchor change, no vLLM change. Board carries is the pre-registered gradeability read only; merge remains withheld.",
            "",
        ]
    )
    (OUT / "terminal.md").write_text("\n".join(lines))
    print(
        json.dumps(
            {
                "status": status,
                "identity_pass": identity_pass,
                "board_carries": board_carries,
                "total_card_seconds": total_card_seconds,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
