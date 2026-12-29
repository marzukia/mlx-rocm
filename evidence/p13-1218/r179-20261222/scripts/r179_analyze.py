#!/usr/bin/env python3
"""Apply the R179 output, route, and wall gates to one session bank."""

import csv
import html
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path.cwd()
OUT = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else ROOT
REFERENCE = json.loads((ROOT / "reference/graded-phi4.json").read_text())
EXPECTED = REFERENCE["output_gate"]
UNPROFILED_REFERENCE_PATH = ROOT / "reference/graded-phi4-unprofiled.json"
UNPROFILED_REFERENCE = (
    json.loads(UNPROFILED_REFERENCE_PATH.read_text())
    if UNPROFILED_REFERENCE_PATH.exists()
    else None
)
REFERENCE_SELECTION = {
    "selected_arm": REFERENCE.get("source_arm", "profiled"),
    "selected_source": REFERENCE["source_bank"],
    "selected_logits_sha256": EXPECTED["logits_sha256"],
    "reason": "the final arms use rocprofv3; the matching banked profiled reference is the output gate",
    "unprofiled_reference_retained": UNPROFILED_REFERENCE is not None,
}
LABELS = ["session1-off", "session1-on", "session2-on", "session2-off"]


def load_session():
    path = ROOT / "results/session.env"
    values = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                values[key] = value
    return values


def trace_rows(label):
    rows = []
    files = []
    for path in sorted((ROOT / "traces" / label).rglob("*_kernel_trace.csv")):
        files.append(str(path.relative_to(ROOT)))
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if "qmv_tiled_kernel" in (row.get("Kernel_Name") or ""):
                    rows.append(row)
    return files, rows


def route_for(label, payload):
    files, rows = trace_rows(label)
    reps = []
    for rep in payload.get("reps", []):
        start = rep.get("start_ns")
        end = rep.get("end_ns")
        launches = []
        if start is not None and end is not None:
            for row in rows:
                try:
                    row_start = int(row["Start_Timestamp"])
                    row_end = int(row["End_Timestamp"])
                except (KeyError, ValueError):
                    continue
                if row_start <= end and row_end >= start:
                    launches.append(row)
        reps.append(
            {
                "rep": rep.get("rep"),
                "start_ns": start,
                "end_ns": end,
                "tiled_kernel_launches": len(launches),
                "qmm_path_lines": rep.get("qmm_path_lines"),
                "path_counts": rep.get("path_counts", {}),
                "qmv_m_values": rep.get("qmv_m_values", {}),
                "grid_sizes": sorted(
                    {
                        (row.get("Grid_Size_X"), row.get("Grid_Size_Y"))
                        for row in launches
                    }
                ),
            }
        )
    return {
        "trace_files": files,
        "tiled_kernel_rows_total": len(rows),
        "reps": reps,
        "route_observed_every_rep": bool(reps)
        and all(item["tiled_kernel_launches"] > 0 for item in reps),
        "route_observed_any_rep": any(
            item["tiled_kernel_launches"] > 0 for item in reps
        ),
    }


def output_check(payload):
    gate = payload.get("output_gate", {})
    actual_tokens = gate.get("generated_token_ids")
    actual_logits = gate.get("logits_sha256")
    return {
        "token_stream_match": actual_tokens == EXPECTED["generated_token_ids"],
        "logits_checksum_match": actual_logits == EXPECTED["logits_sha256"],
        "actual_stream_sha": gate.get("stream_sha"),
        "reference_stream_sha": EXPECTED["stream_sha"],
        "actual_logits_sha256": actual_logits,
        "reference_logits_sha256": EXPECTED["logits_sha256"],
        "actual_token_ids": actual_tokens,
        "reference_token_ids": EXPECTED["generated_token_ids"],
        "raw_status": gate.get("status"),
        "reference_source": REFERENCE["source_bank"],
    }


def numerical_difference(arms):
    on = arms.get("session1-on") or arms.get("session2-on")
    off = arms.get("session1-off") or arms.get("session2-off")
    if not on or not off:
        return {"status": "NOT_AVAILABLE"}
    on_path = ROOT / "results" / f"logits_{on['label']}.npy"
    off_path = ROOT / "results" / f"logits_{off['label']}.npy"
    if not on_path.exists() or not off_path.exists():
        return {"status": "CHECKSUM_MISMATCH", "array_comparison": "NOT_AVAILABLE"}
    a = np.load(on_path)
    b = np.load(off_path)
    if a.shape != b.shape:
        return {
            "status": "SHAPE_MISMATCH",
            "on_shape": list(a.shape),
            "off_shape": list(b.shape),
        }
    delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return {
        "status": "MEASURED_AGAINST_SAME_WHEEL_CONTROL",
        "changed_values": int(np.count_nonzero(delta)),
        "max_abs_delta": float(delta.max()),
        "mean_abs_delta": float(delta.mean()),
        "shape": list(a.shape),
        "note": "flag-on versus flag-off array; banked reference checksum remains the output gate",
    }


def exclusion(route, payloads):
    counts = {}
    qmv_m = {}
    for payload in payloads:
        for rep in payload.get("reps", []):
            for key, value in rep.get("path_counts", {}).items():
                counts[key] = counts.get(key, 0) + value
            for key, value in rep.get("qmv_m_values", {}).items():
                qmv_m[key] = qmv_m.get(key, 0) + value
    early = counts.get("qmm:DEQUANT", 0) + counts.get("qmm:DEQUANT-EMM", 0)
    graded_dequant_only = early and set(qmv_m) <= {"1"}
    if graded_dequant_only:
        return {
            "excluding_condition": "force_dequant_gemm || should_prefer_dequant",
            "file_line": "mlx/backend/rocm/quantized/qmm.hip:4326",
            "wheel_source_file_line": "mlx/backend/rocm/quantized/qmm.hip:4266",
            "gate_context": "mlx/backend/rocm/quantized/qmm.hip:4884",
            "gate_file_line": "mlx/backend/rocm/quantized/qmm.hip:4884",
            "gate_reached_for_graded_m_977": False,
            "gate_excluding_condition": "NO_4884_PREDICATE_EVALUATED_FOR_GRADED_M_977",
            "reason": "graded M=977 calls returned through dequant; only M=1 QMV calls reached the later QMV code",
            "observed_path_counts": counts,
            "observed_qmv_m_values": qmv_m,
            "gate_predicates": {
                "use_tiled": "default on unless MLX_ROCM_QMV_NO_TILED at :4727",
                "tiled_bits_supported": "bits 4/8 at :4882",
                "use_fast_qmv": "MLX_ROCM_QMV_USE_WARP=1 at :4654; not reached for graded M=977",
                "not_can_use_batched_qmv": "prompt arm is non-batched",
                "tile_n>=4": "arch tuning; no override set",
                "Affine": "phi4-mini q8full graded face",
            },
        }
    return {
        "excluding_condition": "NO_TILED_LAUNCH_AT_THE_4884_GATE",
        "file_line": "mlx/backend/rocm/quantized/qmm.hip:4884",
        "gate_context": "mlx/backend/rocm/quantized/qmm.hip:4884",
        "gate_reached": True,
        "reason": "no qmv_tiled_kernel launch was observed in the flag-on rep intervals",
        "observed_path_counts": counts,
        "observed_qmv_m_values": qmv_m,
        "predicates": {
            "use_tiled": "default on unless MLX_ROCM_QMV_NO_TILED",
            "tiled_bits_supported": "bits 4/8 at :4882",
            "use_fast_qmv": "MLX_ROCM_QMV_USE_WARP=1 at :4654",
            "not_can_use_batched_qmv": "prompt arm is non-batched",
            "tile_n>=4": "arch tuning; no override set",
            "Affine": "phi4-mini q8full graded face",
        },
    }


def main():
    session = load_session()
    arms = {}
    routes = {}
    outputs = {}
    for label in LABELS:
        path = ROOT / "results" / f"{label}.json"
        if not path.exists():
            arms[label] = {"label": label, "status": "NOT_RUN", "complete": False}
            routes[label] = {"route_observed_every_rep": False, "reps": []}
            outputs[label] = {
                "token_stream_match": False,
                "logits_checksum_match": False,
            }
            continue
        payload = json.loads(path.read_text())
        arms[label] = payload
        routes[label] = route_for(label, payload)
        outputs[label] = output_check(payload)
    on_labels = ["session1-on", "session2-on"]
    checksum_moved = any(
        not outputs[label]["logits_checksum_match"] for label in on_labels
    )
    token_moved = any(not outputs[label]["token_stream_match"] for label in on_labels)
    output_pass = (
        not checksum_moved
        and not token_moved
        and all(arms[label].get("complete", False) for label in on_labels)
    )
    route_pass = all(
        routes[label].get("route_observed_every_rep", False) for label in on_labels
    )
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
                "same_wheel_md5": (
                    arms[on].get("wheel_so_md5") == arms[off].get("wheel_so_md5")
                    if arms[on].get("wheel_so_md5") and arms[off].get("wheel_so_md5")
                    else False
                ),
                "flag_off_median_ms": off_median,
                "flag_on_median_ms": on_median,
                "flag_off_minus_flag_on_ms": delta,
                "wall_bar_6ms": delta is not None and delta >= 6,
                "wall_valid": output_pass and delta is not None,
            }
        )
    both_below = all(
        pair["flag_off_minus_flag_on_ms"] is not None
        and pair["flag_off_minus_flag_on_ms"] < 6
        for pair in pairs
    )
    both_at_bar = all(pair["wall_bar_6ms"] for pair in pairs)
    reads = {key: "NOT_FIRED" for key in ("a", "b", "c", "d")}
    primary = "UNRESOLVED"
    if checksum_moved or token_moved:
        reads["d"] = "FIRED"
        primary = "d"
    elif not route_pass:
        reads["c"] = "FIRED"
        primary = "c"
    elif both_at_bar:
        reads["a"] = "FIRED"
        primary = "a"
    elif both_below:
        reads["b"] = "FIRED"
        primary = "b"
    exclusion_record = None
    if not route_pass:
        exclusion_record = exclusion(routes, [arms[label] for label in on_labels])
    analysis = {
        "status": "R179_ANALYZED",
        "build": "NOT_RUN",
        "decode": "FROZEN",
        "session": session,
        "reference": REFERENCE,
        "output_gate": {
            "pass": output_pass,
            "reference_selection": REFERENCE_SELECTION,
            "checksum_moved": checksum_moved,
            "token_stream_moved": token_moved,
            "arms": outputs,
        },
        "route": {
            "pass": route_pass,
            "arms": routes,
            "excluding_condition": exclusion_record,
        },
        "paired_walls": pairs,
        "numerical_difference": (
            numerical_difference(arms)
            if checksum_moved or token_moved
            else {"status": "NOT_TRIGGERED"}
        ),
        "reads": reads,
        "primary_read": primary,
        "wall_void": not output_pass,
        "scope": {
            "board_relabel": "NOT_RUN",
            "candidate_build": "NOT_RUN",
            "pr": "NOT_RUN",
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    (OUT / "route-counters.json").write_text(
        json.dumps({"arms": routes}, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R179 terminal",
        "",
        f"STATUS=R179_ANALYZED PRIMARY_READ={primary} BUILD=NOT_RUN DECODE=FROZEN",
        f"ELAPSED_S={session.get('elapsed_s', 'NOT_AVAILABLE')} CAP_S={session.get('cap_s', 'NOT_AVAILABLE')} CAP_STOPPED={session.get('cap_stopped', 'NOT_AVAILABLE')}",
        f"OUTPUT_GATE={'PASS' if output_pass else 'FAIL'} CHECKSUM_MOVED={checksum_moved} TOKEN_STREAM_MOVED={token_moved}",
        f"OUTPUT_REFERENCE={REFERENCE['source_bank']} LOGITS_SHA256={EXPECTED['logits_sha256']}",
        f"ROUTE_PROOF={'PASS' if route_pass else 'FAIL'}",
    ]
    for label in LABELS:
        arm = arms[label]
        route = routes[label]
        lines.append(
            f"ARM={label} STATUS={arm.get('status', 'ERROR')} COMPLETE={arm.get('complete', False)} "
            f"WHEEL_MD5={arm.get('wheel_so_md5', 'NOT_AVAILABLE')} MEDIAN_MS={arm.get('median_ms', 'NOT_AVAILABLE')} "
            f"TILED_LAUNCHES_PER_REP={[r['tiled_kernel_launches'] for r in route.get('reps', [])]}"
        )
    for pair in pairs:
        lines.append(
            f"PAIRED session={pair['session']} OFF_MINUS_ON_MS={pair['flag_off_minus_flag_on_ms']} "
            f"WALL_BAR_6MS={pair['wall_bar_6ms']} WALL_VALID={pair['wall_valid']}"
        )
    if exclusion_record:
        lines.append(
            f"READ_C_EXCLUDING_CONDITION={exclusion_record['excluding_condition']} "
            f"FILE_LINE={exclusion_record['file_line']} GATE_CONTEXT={exclusion_record['gate_context']}"
        )
        lines.append(
            f"GATE_EXCLUDING_CONDITION={exclusion_record.get('gate_excluding_condition', 'NOT_APPLICABLE')} "
            f"GATE_FILE_LINE={exclusion_record.get('gate_file_line', exclusion_record['gate_context'])}"
        )
    lines.append("WALL_SCOPE=ROUTE_NOT_OBSERVED_NO_SPEED_ITEM")
    lines.append("READS=" + json.dumps(reads, sort_keys=True))
    lines.append("NO_BOARD_RELABEL NO_PR NO_BUILD")
    (OUT / "terminal.md").write_text("\n".join(lines) + "\n")
    rows = "".join(
        "<tr>"
        + "".join(
            f"<td>{html.escape(str(value))}</td>"
            for value in (
                label,
                arms[label].get("status", "NOT_RUN"),
                arms[label].get("wheel_so_md5", ""),
                arms[label].get("median_ms", ""),
                [r["tiled_kernel_launches"] for r in routes[label].get("reps", [])],
                outputs[label].get("logits_checksum_match"),
            )
        )
        + "</tr>"
        for label in LABELS
    )
    pair_rows = "".join(
        "<tr>"
        + "".join(
            f"<td>{html.escape(str(value))}</td>"
            for value in (
                pair["session"],
                pair["flag_off_median_ms"],
                pair["flag_on_median_ms"],
                pair["flag_off_minus_flag_on_ms"],
                pair["wall_bar_6ms"],
                pair["wall_valid"],
            )
        )
        + "</tr>"
        for pair in pairs
    )
    attempt_elapsed = 0
    for attempt in ("attempt1", "attempt2"):
        path = ROOT / "attempts" / attempt / "results/session.env"
        if path.exists():
            for line in path.read_text().splitlines():
                if line.startswith("elapsed_s="):
                    attempt_elapsed += int(line.split("=", 1)[1])
    total_elapsed = attempt_elapsed + int(session.get("elapsed_s", "0"))
    exclusion_text = ""
    if exclusion_record:
        exclusion_text = (
            f"Read (c) excluding condition: {html.escape(exclusion_record['excluding_condition'])} "
            f"at {html.escape(exclusion_record['file_line'])}; gate context "
            f"{html.escape(exclusion_record['gate_context'])}. "
            f"Gate excluding condition: {html.escape(exclusion_record.get('gate_excluding_condition', 'NOT_APPLICABLE'))}."
        )
    report = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>R179 paired QMV route test</title></head><body>
<h1>R179 paired QMV route test</h1>
<p>Status: R179_ANALYZED. Primary read: {html.escape(primary)}. Build: NOT_RUN. Decode: FROZEN.</p>
<p>Actual session elapsed: {html.escape(session.get("elapsed_s", "NOT_AVAILABLE"))} s; cap: {html.escape(session.get("cap_s", "NOT_AVAILABLE"))} s; cap stopped: {html.escape(session.get("cap_stopped", "NOT_AVAILABLE"))}.</p>
<p>Output gate: {"PASS" if output_pass else "FAIL"}. Route proof: {"PASS" if route_pass else "FAIL"}. Wall numbers are void when the output gate fails.</p>
<p>Final valid session elapsed: {html.escape(session.get("elapsed_s", "NOT_AVAILABLE"))} s. Total GPU session time across the instrument attempts: {total_elapsed} s. See ATTEMPTS.md.</p>
<p>Wall scope: route not observed; no speed item is claimed. {exclusion_text}</p>
<table><thead><tr><th>Arm</th><th>Status</th><th>Wheel MD5</th><th>Median ms</th><th>Tiled launches per rep</th><th>Logits checksum match</th></tr></thead><tbody>{rows}</tbody></table>
<table><thead><tr><th>Session</th><th>Off median ms</th><th>On median ms</th><th>Off minus on ms</th><th>6 ms bar</th><th>Wall valid</th></tr></thead><tbody>{pair_rows}</tbody></table>
<p>Reads (a)-(d): {html.escape(json.dumps(reads, sort_keys=True))}.</p>
<p>Reference: {html.escape(REFERENCE["source_bank"])}; wheel {html.escape(REFERENCE["source_wheel_so_md5"])}; source {html.escape(REFERENCE["source_repo_head"])}.</p>
</body></html>
"""
    (OUT / "report.html").write_text(report)
    print(
        json.dumps(
            {
                "primary_read": primary,
                "reads": reads,
                "output_gate": output_pass,
                "route": route_pass,
                "elapsed_s": session.get("elapsed_s"),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
