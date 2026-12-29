#!/usr/bin/env python3
"""Build R244 derived arm logs and the two-region terminal from banked artifacts."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ATTEMPT = ROOT / "attempt1"
OUT = ROOT / "arm-logs"
DATA = json.loads((ATTEMPT / "analysis.json").read_text())
RUNS = DATA["runs"]
FACES = [
    "phi4-mini",
    "gemma-4-e4b",
    "nemotron-e4b",
    "qwen35-4b",
    "llama32-3b",
    "mistral-7b",
    "llama31-8b",
]


def run_for(face, arm, window, phase="paired"):
    return next(
        item
        for item in RUNS
        if item["face"] == face
        and item["arm"] == arm
        and item["window"] == window
        and item["phase"] == phase
    )


def make_arm_log(record):
    label = record["label"]
    window = record["window"]
    raw_path = ATTEMPT / f"{label}.log"
    raw_lines = raw_path.read_text(errors="replace").splitlines()
    annotated = []
    for line in raw_lines:
        if "wall_ms" in line and "region=" not in line:
            rep_class = ""
            if line.startswith(("R70-REP ", "R115-REP ")):
                try:
                    payload = json.loads(line.split(" ", 1)[1])
                    rep_class = "cold_excluded" if payload.get("rep") == 0 else "steady"
                except (json.JSONDecodeError, IndexError):
                    pass
            line += f" region={window} window={window}"
            if rep_class:
                line += f" rep_class={rep_class}"
        annotated.append(line)
    memory = record.get("memory", {})
    reps = memory.get("per_rep", [])
    cache = reps[-1] if reps else {}
    header = [
        f"R244-ARM-START label={label} face={record['face']} arm={record['arm']} phase={record['phase']} region={window} window={window} start_iso={record['start_iso']} wheel_md5={record['wheel_md5']} driver_md5={record['driver_md5']} reps={record['memory']['expected_reps']} steady_required={record['steady_n']}",
        f"R244-ARM-STEADY steady_n={record['steady_n']} cold_excluded=1 outlier_count={record['outlier_count']} logits_sha256={record['logits_sha256']} stream_sha={record['stream_sha']}",
        f"R244-CACHE-SUMMARY cache_peak={cache.get('cache_peak')} allocator_cache_after_bytes={cache.get('allocator_cache_after_bytes')} evictions={cache.get('evictions')} resident_entries={cache.get('resident_entries')}",
    ]
    footer = [
        f"R244-ARM-DONE label={label} end_iso={record['end_iso']} rc={record['rc']} region={window} window={window} wheel_md5={record['wheel_md5']} driver_md5={record['driver_md5']} median_ms={record['median_ms']} spread_ms={record['spread_ms']} steady_n={record['steady_n']} outlier_count={record['outlier_count']} logits_sha256={record['logits_sha256']} stream_sha={record['stream_sha']}",
    ]
    (OUT / f"{label}.log").write_text("\n".join(header + annotated + footer) + "\n")


def make_terminal():
    pairs = {(item["face"], item["window"]): item for item in DATA["face_pairs"]}
    lines = [
        "# R244 terminal",
        "",
        f"Session=COMPLETE arms={DATA['actual_arms']}/{DATA['expected_arms']} elapsed_s={DATA['session']['elapsed_s']:.6f} start={DATA['session']['start_iso']} done={DATA['session']['done_iso']}",
        "CAUSE=UNNAMED",
        "",
        "## Paired terminal",
        "",
        "| face | window | control rc | control median ms | candidate rc | candidate median ms | delta ms | control identity | candidate identity | outliers control/candidate | wall quote |",
        "|---|---|---:|---:|---:|---:|---:|---|---|---|---|",
    ]
    for face in FACES:
        for window in ("A", "B"):
            pair = pairs[(face, window)]
            control = run_for(face, "control", window)
            candidate = run_for(face, "candidate", window)
            lines.append(
                f"| {face} | {window} | {control['rc']} | {pair['control_median_ms']:.6f} | {candidate['rc']} | {pair['candidate_median_ms']:.6f} | {pair['candidate_minus_control_delta_ms']:.6f} | {pair['control_identity']} | {pair['candidate_identity']} | {pair['control_outlier_count']}/{pair['candidate_outlier_count']} | {pair['wall_quote_status']} |"
            )
    lines += [
        "",
        "## Arm result index",
        "",
        "| order | arm | face | window | rc | result | median ms | steady n | outliers |",
        "|---:|---|---|---|---:|---|---:|---:|---:|",
    ]
    for record in RUNS:
        lines.append(
            f"| {record['order_index']} | {record['label']} | {record['face']} | {record['window']} | {record['rc']} | attempt1/results/{record['label']}.json | {record['median_ms']:.6f} | {record['steady_n']} | {record['outlier_count']} |"
        )
    lines += [
        "",
        "## Cross-window readings",
        "",
        "| face | window A candidate ms | window B candidate ms | delta ms | verdict |",
        "|---|---:|---:|---:|---|",
    ]
    for item in DATA["session_gate"]["cross_window_readings"]:
        lines.append(
            f"| {item['face']} | {item['window_A_candidate_ms']:.6f} | {item['window_B_candidate_ms']:.6f} | {item['delta_ms']:.6f} | {item['verdict']} |"
        )
    lines += [
        "",
        "Raw probe logs and enriched results are under attempt1/. Derived arm logs are under arm-logs/.",
        "",
    ]
    (ROOT / "TERMINAL.md").write_text("\n".join(lines))


OUT.mkdir(exist_ok=True)
for record in RUNS:
    make_arm_log(record)
make_terminal()
print(
    json.dumps(
        {"arm_logs": len(RUNS), "terminal": str(ROOT / "TERMINAL.md")}, sort_keys=True
    )
)
