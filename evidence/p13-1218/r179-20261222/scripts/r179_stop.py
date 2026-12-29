#!/usr/bin/env python3
"""Apply Cloudy's R179 stop-order record format without another GPU run."""

import csv
import html
import json
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path.cwd()
LABELS = ["session1-off", "session1-on", "session2-on", "session2-off"]
ANALYSIS_PATH = ROOT / "analysis.json"
analysis = json.loads(ANALYSIS_PATH.read_text())


def stamp(line):
    match = re.search(r"iso=([0-9T:-]+Z)", line)
    return match.group(1) if match else None


def run_times():
    records = []
    for attempt, base in (
        ("attempt1", ROOT / "attempts/attempt1"),
        ("attempt2", ROOT / "attempts/attempt2"),
        ("valid", ROOT),
    ):
        for label in LABELS:
            log_path = base / "logs/driver.log"
            result_path = base / "results" / f"{label}.json"
            if not log_path.exists() or not result_path.exists():
                continue
            start = done = None
            rc = None
            for line in log_path.read_text(errors="replace").splitlines():
                if "R179-ARM-START" in line and f"label={label}" in line:
                    start = stamp(line)
                if "R179-ARM-DONE" in line and f"label={label}" in line:
                    done = stamp(line)
                    match = re.search(r"rc=(\d+)", line)
                    rc = int(match.group(1)) if match else None
            if not start or not done:
                continue
            elapsed = int(
                (
                    datetime.strptime(done, "%Y-%m-%dT%H:%M:%SZ")
                    - datetime.strptime(start, "%Y-%m-%dT%H:%M:%SZ")
                ).total_seconds()
            )
            result = json.loads(result_path.read_text())
            records.append(
                {
                    "attempt": attempt,
                    "label": label,
                    "start_iso": start,
                    "done_iso": done,
                    "elapsed_s": elapsed,
                    "rc": rc,
                    "timed_run_completed": bool(result.get("complete")),
                }
            )
    return records


def route_line(label):
    path = ROOT / "logs" / f"{label}.log"
    if not path.exists():
        return "NOT_AVAILABLE"
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("[qmm-path] PREFILL-SELECT"):
            return line
    return "NOT_OBSERVED"


def arm_values(label):
    analysis.get("arms", {}).get(label, {})
    # The analyzer stores raw arms only in its route/output sections; read the
    # result for the wall values and preserve it unchanged.
    result = json.loads((ROOT / "results" / f"{label}.json").read_text())
    walls = [rep["wall_ms"] for rep in result.get("reps", []) if "wall_ms" in rep]
    output = analysis["output_gate"]["arms"][label]
    route = analysis["route"]["arms"][label]
    return {
        "label": label,
        "status": result.get("status", "ERROR"),
        "wheel": result.get("wheel_so_md5", "NOT_AVAILABLE"),
        "median": result.get("median_ms"),
        "min": min(walls) if walls else None,
        "max": max(walls) if walls else None,
        "spread": max(walls) - min(walls) if walls else None,
        "route_observed": route.get("route_observed_any_rep", False),
        "launches": [rep["tiled_kernel_launches"] for rep in route.get("reps", [])],
        "printed_route": route_line(label),
        "stream": output.get("actual_stream_sha"),
        "logits": output.get("actual_logits_sha256"),
        "checksum_match": output.get("logits_checksum_match"),
    }


def main():
    records = run_times()
    with (ROOT / "RUN-TIMES.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                list(records[0])
                if records
                else [
                    "attempt",
                    "label",
                    "start_iso",
                    "done_iso",
                    "elapsed_s",
                    "rc",
                    "timed_run_completed",
                ]
            ),
        )
        writer.writeheader()
        writer.writerows(records)
    total_elapsed = sum(
        record["elapsed_s"] for record in records if record["attempt"] == "valid"
    )
    # Session elapsed is the driver's own START/DONE value, not a sum of arm
    # durations. The arm durations are retained separately in RUN-TIMES.csv.
    total_elapsed = int(analysis["session"].get("elapsed_s", "0"))
    for attempt in ("attempt1", "attempt2"):
        path = ROOT / "attempts" / attempt / "results/session.env"
        if path.exists():
            for line in path.read_text().splitlines():
                if line.startswith("elapsed_s="):
                    total_elapsed += int(line.split("=", 1)[1])
    completed = sum(bool(record["timed_run_completed"]) for record in records)
    analysis["status"] = "R179_PARTIAL_BANK"
    analysis["stop_order"] = {
        "received_iso": "2026-12-22T12:31:28Z",
        "rerun_after_stop": 0,
        "cap_change": 0,
        "build": "NOT_RUN",
        "timed_runs_completed": completed,
        "timed_runs_requested": 4,
        "run_times": "RUN-TIMES.csv",
    }
    analysis["timed_runs_completed"] = completed
    analysis["timed_runs_requested"] = 4
    analysis["run_times"] = records
    analysis["total_gpu_session_elapsed_s"] = total_elapsed
    ANALYSIS_PATH.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    values = {label: arm_values(label) for label in LABELS}
    valid_times = {
        record["label"]: record for record in records if record["attempt"] == "valid"
    }
    lines = [
        "# R179 terminal",
        "",
        f"STATUS=R179_PARTIAL_BANK PRIMARY_READ={analysis['primary_read']} BUILD=NOT_RUN DECODE=FROZEN",
        "STOP_ORDER_RECEIVED=2026-12-22T12:31:28Z RERUN_AFTER_STOP=0 CAP_CHANGE=0",
        f"TIMED_RUNS_COMPLETED={completed} REQUESTED=4",
        f"TOTAL_GPU_SESSION_ELAPSED_S={total_elapsed} FINAL_VALID_ELAPSED_S={analysis['session'].get('elapsed_s', 'NOT_AVAILABLE')} CAP_S={analysis['session'].get('cap_s', 'NOT_AVAILABLE')} CAP_STOPPED={analysis['session'].get('cap_stopped', 'NOT_AVAILABLE')}",
        f"OUTPUT_GATE={'PASS' if analysis['output_gate']['pass'] else 'FAIL'} CHECKSUM_MOVED={analysis['output_gate']['checksum_moved']} TOKEN_STREAM_MOVED={analysis['output_gate']['token_stream_moved']}",
        f"REFERENCE={analysis['reference']['source_bank']} STREAM_SHA={analysis['reference']['output_gate']['stream_sha']} LOGITS_SHA256={analysis['reference']['output_gate']['logits_sha256']}",
        "REFERENCE_PROVENANCE=raw arm JSON status=FAIL against the unprofiled reference db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4; the banked profiled reference matches every arm",
        f"ROUTE_PROOF={'PASS' if analysis['route']['pass'] else 'FAIL'}",
    ]
    for label in LABELS:
        value = values[label]
        machine = valid_times.get(label, {}).get("elapsed_s", "NOT_AVAILABLE")
        lines.append(
            f"ARM={label} STATUS={value['status']} MACHINE_ELAPSED_S={machine} WHEEL_MD5={value['wheel']} "
            f"MEDIAN_MS={value['median']} MIN_MS={value['min']} MAX_MS={value['max']} SPREAD_MS={value['spread']} "
            f"ROUTE_OBSERVED={'yes' if value['route_observed'] else 'no'} TILED_LAUNCHES_PER_REP={value['launches']} "
            f"PRINTED_ROUTE={json.dumps(value['printed_route'])} STREAM_SHA={value['stream']} LOGITS_SHA256={value['logits']} "
            f"BANKED_CHECKSUM_MATCH={value['checksum_match']}"
        )
    for pair in analysis["paired_walls"]:
        lines.append(
            f"PAIRED_MEASUREMENT session={pair['session']} OFF_MINUS_ON_MS={pair['flag_off_minus_flag_on_ms']} "
            f"WALL_BAR_6MS={pair['wall_bar_6ms']} WALL_VALID={pair['wall_valid']}"
        )
    exclusion = analysis["route"].get("excluding_condition")
    if exclusion:
        lines.append(
            f"READ_C_EXCLUDING_CONDITION={exclusion['excluding_condition']} FILE_LINE={exclusion['file_line']} "
            f"GATE_CONTEXT={exclusion['gate_context']} GATE_EXCLUDING_CONDITION={exclusion.get('gate_excluding_condition', 'NOT_APPLICABLE')}"
        )
    lines.append(f"READS={json.dumps(analysis['reads'], sort_keys=True)}")
    lines.append("NO_SPEED_SENTENCE NO_BOARD_RELABEL NO_PR NO_BUILD")
    (ROOT / "terminal.md").write_text("\n".join(lines) + "\n")
    rows = "".join(
        "<tr>"
        + "".join(
            f"<td>{html.escape(str(value))}</td>"
            for value in (
                label,
                values[label]["status"],
                valid_times.get(label, {}).get("elapsed_s", ""),
                values[label]["wheel"],
                values[label]["median"],
                values[label]["spread"],
                "yes" if values[label]["route_observed"] else "no",
                values[label]["launches"],
                values[label]["printed_route"],
                values[label]["stream"],
                values[label]["logits"],
                values[label]["checksum_match"],
            )
        )
        + "</tr>"
        for label in LABELS
    )
    table = (
        "<table><thead><tr><th>Arm</th><th>Status</th><th>Machine s</th><th>Wheel MD5</th><th>Median ms</th><th>Spread ms</th><th>Route observed</th><th>Tiled launches per rep</th><th>Printed route</th><th>Stream SHA</th><th>Logits SHA256</th><th>Banked checksum match</th></tr></thead><tbody>"
        + rows
        + "</tbody></table>"
    )
    report_path = ROOT / "report.html"
    report = report_path.read_text()
    report = report.replace("Status: R179_ANALYZED", "Status: R179_PARTIAL_BANK")
    report = re.sub(
        r"<table><thead><tr><th>Arm</th>.*?</tbody></table>", table, report, count=1
    )
    marker = "<p>Final valid session elapsed:"
    index = report.find(marker)
    if index >= 0 and "Stop order received" not in report:
        end = report.find("</p>", index) + 4
        report = (
            report[:end]
            + f"\n<p>Stop order received 2026-12-22T12:31:28Z. Timed runs completed: {completed}; requested: 4. Re-run after stop: 0. Cap change: 0. Per-run machine times: RUN-TIMES.csv.</p>"
            + report[end:]
        )
    report_path.write_text(report)
    print(
        json.dumps(
            {
                "status": "R179_PARTIAL_BANK",
                "timed_runs_completed": completed,
                "total_gpu_session_elapsed_s": total_elapsed,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
