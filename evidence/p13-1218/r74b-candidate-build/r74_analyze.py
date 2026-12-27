#!/usr/bin/env python3
import json
import re
import statistics
import sys
from pathlib import Path

FACE = "phi4-mini"
REFERENCE_TOK_S = 9609.1
EXPECTED_ONE_TOKEN = "3cb65cad26f0a517"
ARM_RE = re.compile(r"^phi4-mini-(?P<arm>board|candidate)-process(?P<process>\d+)-raw$")


def output_identity(payload):
    gate = payload.get("output_gate", {})
    identity = gate.get("identity_8token", {})
    one = gate.get("identity_1token", {})
    return {
        "generated_token_ids": gate.get("generated_token_ids")
        or identity.get("generated_token_ids"),
        "stream_sha": gate.get("stream_sha") or identity.get("stream_sha"),
        "logits_sha256": gate.get("logits_sha256") or identity.get("logits_sha256"),
        "one_token_stream_sha": one.get("stream_sha"),
    }


def load_arm(root, arm, process):
    directory = root / f"{FACE}-{arm}-process{process}-raw"
    payloads = list(directory.glob("*.json"))
    if not payloads:
        raise RuntimeError(f"missing raw payload for {arm} process {process}")
    payload = json.loads(payloads[0].read_text())
    rc_path = root / f"{FACE}-{arm}-process{process}-run.rc"
    rc = int(rc_path.read_text().strip()) if rc_path.exists() else None
    log_path = root / f"{FACE}-{arm}-process{process}-run.log"
    log_text = log_path.read_text(errors="replace") if log_path.exists() else ""
    prov = {}
    prov_path = directory / "pair-provenance.env"
    if prov_path.exists():
        for line in prov_path.read_text().splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                prov[key] = value
    reps = payload.get("reps", [])
    errors = [record for record in reps if record.get("error")]
    successful = [record for record in reps if not record.get("error")]
    required = ("hits", "inserts", "evictions", "cache_peak")
    counters_present = bool(successful) and all(
        all(key in record for key in required) for record in successful
    )
    route_line = prov.get("route_decision_line") or (
        "present" if "[gemm-decide]" in log_text else "missing"
    )
    layout_match = re.search(
        r"\[wmma-layout\] dynamic_smem=(\d+) scratch_bytes=(\d+)", log_text
    )
    layout_proof = layout_match.group(0) if layout_match else "missing"
    steady = {}
    for record in reps:
        if (
            not record.get("cold")
            and not record.get("error")
            and isinstance(record.get("wall_ms"), (int, float))
        ):
            steady[record.get("rep")] = record
    return {
        "arm": arm,
        "process": process,
        "rc": rc,
        "payload": payload,
        "steady": steady,
        "error_reps": [record.get("rep") for record in errors],
        "counters_present": counters_present,
        "route_decision_line": route_line,
        "layout_proof": layout_proof,
        "output": output_identity(payload),
        "provenance": prov,
    }


def load_arms(root):
    arms = []
    for directory in sorted(root.iterdir()):
        if not directory.is_dir():
            continue
        match = ARM_RE.match(directory.name)
        if not match:
            continue
        arms.append(load_arm(root, match.group("arm"), int(match.group("process"))))
    return arms


def check_gates(arms):
    by_key = {(item["arm"], item["process"]): item for item in arms}
    first = [by_key.get((arm, 1)) for arm in ("board", "candidate")]
    if any(item is None for item in first):
        return {
            "status": "R74_G0_FAIL_MISSING_ARM",
            "reason": "first paired arms missing",
        }
    board, candidate = first
    for item in first:
        tokens = item["output"]["generated_token_ids"]
        if tokens is not None and (
            all(token == 0 for token in tokens) or len(set(tokens)) == 1
        ):
            return {
                "status": "DEAD_BROKEN_KERNEL",
                "reason": f"degenerate output on {item['arm']} process 1",
                "tokens": tokens,
            }
    fields = (
        "generated_token_ids",
        "stream_sha",
        "logits_sha256",
        "one_token_stream_sha",
    )
    for field in fields:
        if (
            board["output"][field] is None
            or candidate["output"][field] is None
            or board["output"][field] != candidate["output"][field]
        ):
            return {
                "status": "DEAD_ARITHMETIC_REORDER",
                "reason": f"board/candidate mismatch on {field}",
                "board": board["output"],
                "candidate": candidate["output"],
            }
    for item in first:
        if item["output"]["one_token_stream_sha"] != EXPECTED_ONE_TOKEN:
            return {
                "status": "DEAD_ARITHMETIC_REORDER",
                "reason": f"phi4 one-token class mismatch on {item['arm']}",
                "actual": item["output"]["one_token_stream_sha"],
            }
        if item["arm"] == "candidate" and (
            item["layout_proof"] == "missing"
            or "dynamic_smem=32768" not in item["layout_proof"]
            or "scratch_bytes=" not in item["layout_proof"]
        ):
            return {
                "status": "R74_G2_FAIL_LAYOUT_PROOF",
                "reason": f"layout proof missing on {item['arm']}",
                "layout": item["layout_proof"],
            }
        if (
            item["rc"] != 0
            or item["payload"].get("valid") is not True
            or item["payload"].get("complete") is not True
            or not item["counters_present"]
            or item["route_decision_line"] != "present"
        ):
            return {
                "status": "R74_G3_FAIL_ROUTE_COUNTERS",
                "reason": f"route gate failed on {item['arm']}",
                "rc": item["rc"],
                "valid": item["payload"].get("valid"),
                "complete": item["payload"].get("complete"),
                "counters": item["counters_present"],
                "route": item["route_decision_line"],
            }
    for process in (1, 2):
        pair = [by_key.get((arm, process)) for arm in ("board", "candidate")]
        if any(item is None for item in pair):
            return {
                "status": "R74_G0_FAIL_MISSING_ARM",
                "reason": f"paired arms missing at process {process}",
            }
        board_p, candidate_p = pair
        for field in fields:
            if (
                board_p["output"][field] is None
                or candidate_p["output"][field] is None
                or board_p["output"][field] != candidate_p["output"][field]
            ):
                return {
                    "status": "DEAD_ARITHMETIC_REORDER",
                    "reason": f"board/candidate mismatch on {field} at process {process}",
                    "board": board_p["output"],
                    "candidate": candidate_p["output"],
                }
        for item in pair:
            tokens = item["output"]["generated_token_ids"]
            if tokens is not None and (
                all(token == 0 for token in tokens) or len(set(tokens)) == 1
            ):
                return {
                    "status": "DEAD_BROKEN_KERNEL",
                    "reason": f"degenerate output on {item['arm']} process {process}",
                    "tokens": tokens,
                }
            if item["arm"] == "candidate" and (
                item["layout_proof"] == "missing"
                or "dynamic_smem=32768" not in item["layout_proof"]
                or "scratch_bytes=" not in item["layout_proof"]
            ):
                return {
                    "status": "R74_G2_FAIL_LAYOUT_PROOF",
                    "reason": f"layout proof missing on {item['arm']} process {process}",
                    "layout": item["layout_proof"],
                }
            if (
                item["rc"] != 0
                or item["payload"].get("valid") is not True
                or item["payload"].get("complete") is not True
                or not item["counters_present"]
                or item["route_decision_line"] != "present"
            ):
                return {
                    "status": "R74_G3_FAIL_ROUTE_COUNTERS",
                    "reason": f"route gate failed on {item['arm']} process {process}",
                    "rc": item["rc"],
                    "valid": item["payload"].get("valid"),
                    "complete": item["payload"].get("complete"),
                    "counters": item["counters_present"],
                    "route": item["route_decision_line"],
                }
    return {
        "status": "R74_GATES_PASS",
        "reason": "bit-exact output, layout, and route gates passed",
        "board": board["output"],
        "candidate": candidate["output"],
    }


def analyze_arm(arm, process, item):
    by_process = {process: item["steady"]}
    return by_process


def main():
    root = Path(sys.argv[-1]).resolve()
    gates_only = "--gates-only" in sys.argv
    arms = load_arms(root)
    if gates_only:
        result = check_gates(arms)
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result["status"] == "R74_GATES_PASS" else 1)
    by_key = {(item["arm"], item["process"]): item for item in arms}
    rows = {}
    for arm in ("board", "candidate"):
        group = [
            by_key[(arm, process)] for process in (1, 2) if (arm, process) in by_key
        ]
        positions = []
        means = []
        for position in range(1, 10):
            values = [
                item["steady"][position]["wall_ms"]
                for item in group
                if position in item["steady"]
            ]
            if len(values) >= 2:
                positions.append(position)
                means.append(statistics.mean(values))
        median_ms = statistics.median(means) if means else None
        prompt_tokens = group[0]["payload"].get("prompt_tokens") if group else None
        parity_ms = (
            prompt_tokens / REFERENCE_TOK_S * 1000
            if isinstance(prompt_tokens, int) and median_ms is not None
            else None
        )
        minimum_80_ms = parity_ms / 0.8 if parity_ms is not None else None
        rows[arm] = {
            "processes": [item["process"] for item in group],
            "rc_by_process": {str(item["process"]): item["rc"] for item in group},
            "death_arms": sum(bool(item["error_reps"]) for item in group),
            "arms": len(group),
            "error_reps": {str(item["process"]): item["error_reps"] for item in group},
            "gate_pass_arms": sum(
                item["rc"] == 0
                and item["payload"].get("valid") is True
                and item["payload"].get("complete") is True
                and item["counters_present"]
                and item["route_decision_line"] == "present"
                for item in group
            ),
            "counters_present_arms": sum(item["counters_present"] for item in group),
            "route_lines_present_arms": sum(
                item["route_decision_line"] == "present" for item in group
            ),
            "layout_proofs": [item["layout_proof"] for item in group],
            "matched_positions": positions,
            "per_position_means_ms": means,
            "median_over_positions_ms": median_ms,
            "parity_100_percent_ms": parity_ms,
            "minimum_80_percent_ms": minimum_80_ms,
            "gap_to_80_percent_ms": (
                median_ms - minimum_80_ms
                if median_ms is not None and minimum_80_ms is not None
                else None
            ),
            "gap_to_100_percent_ms": (
                median_ms - parity_ms
                if median_ms is not None and parity_ms is not None
                else None
            ),
            "percent_of_reference_pin": (
                parity_ms / median_ms * 100 if median_ms else None
            ),
        }
    delta = (
        rows["candidate"]["median_over_positions_ms"]
        - rows["board"]["median_over_positions_ms"]
        if rows["candidate"]["median_over_positions_ms"] is not None
        and rows["board"]["median_over_positions_ms"] is not None
        else None
    )
    wall_verdict = (
        "UN_GRADED"
        if delta is None
        else (
            "NEUTRAL"
            if abs(delta) <= 5.45
            else ("CANDIDATE_FASTER" if delta < 0 else "CANDIDATE_SLOWER")
        )
    )
    gate_result = check_gates(arms)
    status = (
        "R74_GATES_PASS_" + wall_verdict
        if gate_result["status"] == "R74_GATES_PASS"
        else gate_result["status"]
    )
    result = {
        "status": status,
        "gate": gate_result,
        "wall_verdict": wall_verdict,
        "candidate_minus_board_ms": delta,
        "arms": rows,
        "attention_class_total": "NOT_PRINTED_BY_R74_PROBE",
    }
    (root / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# R74 compact-scratchpad terminal",
        "",
        f"STATUS: {status}.",
        "",
        f"GATE: {gate_result['status']} - {gate_result.get('reason', '')}",
        f"WALL: {wall_verdict}, candidate minus board = {delta} ms",
    ]
    for arm in ("board", "candidate"):
        row = rows[arm]
        lines.append(
            f"ARM {arm} rc_by_process={row['rc_by_process']} death_arms={row['death_arms']} arms={row['arms']} error_reps={row['error_reps']} gate_pass_arms={row['gate_pass_arms']} counters_present_arms={row['counters_present_arms']} route_lines_present_arms={row['route_lines_present_arms']} layout_proofs={row['layout_proofs']}"
        )
        lines.append(
            f"PER_POSITION_MEANS {arm} positions={row['matched_positions']} means_ms={row['per_position_means_ms']} median_over_positions_ms={row['median_over_positions_ms']} gap_to_80_ms={row['gap_to_80_percent_ms']} gap_to_100_ms={row['gap_to_100_percent_ms']} percent_reference={row['percent_of_reference_pin']}"
        )
    lines.extend(
        [
            "",
            "POPULATION: phi4-mini only, two fresh processes per wheel, 10 reps per arm, same-session paired board control, matched positions named above.",
            "ATTENTION_CLASS_TOTAL NOT_PRINTED_BY_R74_PROBE. Added per-tile global scratch traffic must be named in the verdict.",
            "No PR, answer-key change, precision move, anchor change, or vLLM touch.",
        ]
    )
    (root / "terminal.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
