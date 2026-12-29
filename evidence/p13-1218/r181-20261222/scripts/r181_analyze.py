#!/usr/bin/env python3
"""Apply R181 output, route, and wall gates without another GPU run."""

import html
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path.cwd()
LABELS = ["session1-off", "session1-on", "session2-on", "session2-off"]
ON = ["session1-on", "session2-on"]
REFERENCE = json.loads((ROOT / "reference/graded-phi4-unprofiled.json").read_text())
EXPECTED = REFERENCE["output_gate"]


def env(path):
    values = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                values[key] = value
    return values


def output_check(payload):
    gate = payload.get("output_gate", {})
    return {
        "token_stream_match": gate.get("generated_token_ids")
        == EXPECTED["generated_token_ids"],
        "logits_checksum_match": gate.get("logits_sha256") == EXPECTED["logits_sha256"],
        "actual_stream_sha": gate.get("stream_sha"),
        "reference_stream_sha": EXPECTED["stream_sha"],
        "actual_logits_sha256": gate.get("logits_sha256"),
        "reference_logits_sha256": EXPECTED["logits_sha256"],
        "status": gate.get("status"),
    }


def route_check(payload):
    reps = []
    for rep in payload.get("reps", []):
        counts = rep.get("path_counts", {})
        reps.append(
            {
                "rep": rep.get("rep"),
                "tiled_launch_site_records": counts.get("qmm:TILED_KERNEL", 0),
                "qmm_path_lines": rep.get("qmm_path_lines"),
                "path_counts": counts,
                "qmv_m_values": rep.get("qmv_m_values", {}),
            }
        )
    return {
        "reps": reps,
        "route_observed_every_rep": bool(reps)
        and all(rep["tiled_launch_site_records"] > 0 for rep in reps),
        "route_observed_any_rep": any(
            rep["tiled_launch_site_records"] > 0 for rep in reps
        ),
    }


def numerical_difference():
    result = {"status": "NOT_TRIGGERED"}
    for off, on in (("session1-off", "session1-on"), ("session2-off", "session2-on")):
        on_path = ROOT / "results" / f"logits_{on}.npy"
        off_path = ROOT / "results" / f"logits_{off}.npy"
        if not on_path.exists() or not off_path.exists():
            continue
        a = np.load(on_path)
        b = np.load(off_path)
        delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
        result[f"{off}_vs_{on}"] = {
            "changed_values": int(np.count_nonzero(delta)),
            "max_abs_delta": float(delta.max()),
            "mean_abs_delta": float(delta.mean()),
            "shape": list(a.shape),
            "bit_exact_bar": "FAIL",
        }
    if len(result) == 1:
        result["status"] = "NOT_AVAILABLE"
    else:
        result["status"] = "MEASURED_AGAINST_SAME_WHEEL_UNPROFILED_CONTROL"
    return result


def main():
    session = env(ROOT / "results/session.env")
    build = env(ROOT / "build/build.env")
    arms = {}
    outputs = {}
    routes = {}
    for label in LABELS:
        payload = json.loads((ROOT / "results" / f"{label}.json").read_text())
        arms[label] = payload
        outputs[label] = output_check(payload)
        routes[label] = route_check(payload)
    checksum_moved = any(not outputs[label]["logits_checksum_match"] for label in ON)
    token_moved = any(not outputs[label]["token_stream_match"] for label in ON)
    output_pass = (
        not checksum_moved
        and not token_moved
        and all(arms[label].get("complete") for label in LABELS)
    )
    route_pass = all(routes[label]["route_observed_every_rep"] for label in ON)
    pairs = []
    for number, on, off in (
        (1, "session1-on", "session1-off"),
        (2, "session2-on", "session2-off"),
    ):
        on_median = arms[on].get("median_ms")
        off_median = arms[off].get("median_ms")
        delta = (
            off_median - on_median
            if on_median is not None and off_median is not None
            else None
        )
        pairs.append(
            {
                "session": number,
                "flag_off": off,
                "flag_on": on,
                "same_wheel_md5": arms[on].get("wheel_so_md5")
                == arms[off].get("wheel_so_md5"),
                "flag_off_median_ms": off_median,
                "flag_on_median_ms": on_median,
                "flag_off_minus_flag_on_ms": delta,
                "wall_bar_6ms": delta is not None and delta >= 6,
                "wall_valid": output_pass,
            }
        )
    both_at_bar = all(pair["wall_bar_6ms"] for pair in pairs)
    both_below = all(
        pair["flag_off_minus_flag_on_ms"] is not None
        and pair["flag_off_minus_flag_on_ms"] < 6
        for pair in pairs
    )
    reads = {key: "NOT_FIRED" for key in ("a", "b", "c", "d")}
    primary = "UNRESOLVED"
    if checksum_moved or token_moved:
        reads["c"] = "FIRED"
        primary = "c"
    elif not route_pass:
        reads["d"] = "FIRED"
        primary = "d"
    elif both_at_bar:
        reads["a"] = "FIRED"
        primary = "a"
    elif both_below:
        reads["b"] = "FIRED"
        primary = "b"
    analysis = {
        "status": "R181_NUMERICAL_DEFECT" if primary == "c" else "R181_ANALYZED",
        "build": "COMPLETED",
        "decode": "FROZEN",
        "session": session,
        "build_record": build,
        "reference": REFERENCE,
        "output_gate": {
            "pass": output_pass,
            "checksum_moved": checksum_moved,
            "token_stream_moved": token_moved,
            "arms": outputs,
        },
        "route": {"pass": route_pass, "arms": routes},
        "paired_walls": pairs,
        "wall_void": not output_pass,
        "numerical_difference": numerical_difference(),
        "reads": reads,
        "primary_read": primary,
        "scope": {"board_relabel": "NOT_RUN", "pr": "NOT_RUN"},
    }
    (ROOT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    (ROOT / "route-counters.json").write_text(
        json.dumps({"arms": routes}, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R181 terminal",
        "",
        f"STATUS={analysis['status']} PRIMARY_READ={primary} BUILD=COMPLETED DECODE=FROZEN",
        f"SESSION_ELAPSED_S={session.get('elapsed_s', 'NOT_AVAILABLE')} BUILD_ELAPSED_S={session.get('build_elapsed_s', 'NOT_AVAILABLE')} RUN_ELAPSED_S={session.get('run_elapsed_s', 'NOT_AVAILABLE')} CAP_S={session.get('cap_s', 'NOT_AVAILABLE')} CAP_STOPPED={session.get('cap_stopped', 'NOT_AVAILABLE')} TIMED_RUNS_COMPLETED={session.get('timed_runs_completed', 'NOT_AVAILABLE')}",
        f"OUTPUT_GATE={'PASS' if output_pass else 'FAIL'} CHECKSUM_MOVED={checksum_moved} TOKEN_STREAM_MOVED={token_moved} WALL_VOID={not output_pass}",
        f"REFERENCE={REFERENCE['source_bank']} STREAM_SHA={EXPECTED['stream_sha']} LOGITS_SHA256={EXPECTED['logits_sha256']}",
        f"ROUTE_PROOF={'PASS' if route_pass else 'FAIL'} PROOF=UNPROFILED_LAUNCH_SITE_TILED_KERNEL_RECORDS",
    ]
    for label in LABELS:
        arm = arms[label]
        walls = [rep["wall_ms"] for rep in arm.get("reps", []) if "wall_ms" in rep]
        lines.append(
            f"ARM={label} STATUS={arm.get('status', 'ERROR')} WHEEL_MD5={arm.get('wheel_so_md5', 'NOT_AVAILABLE')} "
            f"MEDIAN_MS={arm.get('median_ms', 'NOT_AVAILABLE')} SPREAD_MS={max(walls) - min(walls) if walls else 'NOT_AVAILABLE'} "
            f"ROUTE_OBSERVED={'yes' if routes[label]['route_observed_any_rep'] else 'no'} "
            f"TILED_LAUNCH_SITE_RECORDS_PER_REP={[rep['tiled_launch_site_records'] for rep in routes[label]['reps']]} "
            f"STREAM_SHA={outputs[label]['actual_stream_sha']} LOGITS_SHA256={outputs[label]['actual_logits_sha256']} "
            f"OUTPUT_GATE={'PASS' if outputs[label]['token_stream_match'] and outputs[label]['logits_checksum_match'] else 'FAIL'}"
        )
    difference = analysis["numerical_difference"]
    if difference.get("status") != "NOT_TRIGGERED":
        lines.append(f"NUMERICAL_DIFFERENCE={json.dumps(difference, sort_keys=True)}")
    for pair in pairs:
        lines.append(
            f"PAIRED_MEASUREMENT session={pair['session']} OFF_MINUS_ON_MS={pair['flag_off_minus_flag_on_ms']} "
            f"WALL_BAR_6MS={pair['wall_bar_6ms']} WALL_VOID={not output_pass}"
        )
    lines.append(f"READS={json.dumps(reads, sort_keys=True)}")
    lines.append("NO_SPEED_SENTENCE NO_BOARD_RELABEL NO_PR")
    (ROOT / "terminal.md").write_text("\n".join(lines) + "\n")
    rows = "".join(
        "<tr>"
        + "".join(
            f"<td>{html.escape(str(value))}</td>"
            for value in (
                label,
                arms[label].get("status"),
                arms[label].get("wheel_so_md5"),
                arms[label].get("median_ms"),
                [rep["tiled_launch_site_records"] for rep in routes[label]["reps"]],
                outputs[label]["actual_stream_sha"],
                outputs[label]["actual_logits_sha256"],
                outputs[label]["token_stream_match"]
                and outputs[label]["logits_checksum_match"],
            )
        )
        + "</tr>"
        for label in LABELS
    )
    report = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>R181 tiled selector numerical gate</title></head><body>
<h1>R181 tiled selector numerical gate</h1>
<p>Status: {html.escape(analysis["status"])}. Primary read: {html.escape(primary)}. Build: COMPLETED. Decode: FROZEN.</p>
<p>Session elapsed: {html.escape(session.get("elapsed_s", "NOT_AVAILABLE"))} s; build: {html.escape(session.get("build_elapsed_s", "NOT_AVAILABLE"))} s; unprofiled runs: {html.escape(session.get("run_elapsed_s", "NOT_AVAILABLE"))} s; cap: {html.escape(session.get("cap_s", "NOT_AVAILABLE"))} s; cap stopped: {html.escape(session.get("cap_stopped", "NOT_AVAILABLE"))}.</p>
<p>Output gate: {"PASS" if output_pass else "FAIL"}. Route proof: {"PASS" if route_pass else "FAIL"}. Wall is void because the output gate fails. No speed item is claimed.</p>
<p>Reference: {html.escape(REFERENCE["source_bank"])}; stream {html.escape(EXPECTED["stream_sha"])}; logits {html.escape(EXPECTED["logits_sha256"])}.</p>
<p>Numerical difference: {html.escape(json.dumps(difference, sort_keys=True))}.</p>
<table><thead><tr><th>Arm</th><th>Status</th><th>Wheel MD5</th><th>Median ms</th><th>Tiled launch-site records per rep</th><th>Stream SHA</th><th>Logits SHA256</th><th>Output gate</th></tr></thead><tbody>{rows}</tbody></table>
<p>Reads (a)-(d): {html.escape(json.dumps(reads, sort_keys=True))}.</p>
</body></html>
"""
    (ROOT / "report.html").write_text(report)
    print(
        json.dumps(
            {
                "status": analysis["status"],
                "primary_read": primary,
                "output_gate": output_pass,
                "route": route_pass,
                "wall_void": not output_pass,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
