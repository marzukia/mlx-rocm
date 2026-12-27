#!/usr/bin/env python3
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

FACES = ("phi4-mini", "mistral-7b", "llama31-8b", "llama32-3b")
REFERENCE_TOK_S = {
    "phi4-mini": 9609.1,
    "mistral-7b": 4197.9,
    "llama31-8b": 2879.7,
    "llama32-3b": 8448.6,
}
ARM_RE = re.compile(
    r"^(?P<face>.+)-(?P<arm>board|rollback)-process(?P<process>\d+)-raw$"
)


def steady_records(payload):
    result = {}
    for record in payload.get("reps", []):
        if record.get("cold") or record.get("error"):
            continue
        if isinstance(record.get("wall_ms"), (int, float)):
            result[record.get("rep")] = record
    return result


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


def load_arms(root):
    arms = []
    for directory in sorted(root.iterdir()):
        if not directory.is_dir():
            continue
        match = ARM_RE.match(directory.name)
        if not match:
            continue
        payloads = list(directory.glob("*.json"))
        if not payloads:
            continue
        payload = json.loads(payloads[0].read_text())
        face = match.group("face")
        arm = match.group("arm")
        process = int(match.group("process"))
        rc_path = root / f"{face}-{arm}-process{process}-run.rc"
        rc = int(rc_path.read_text().strip()) if rc_path.exists() else None
        prov_path = directory / "pair-provenance.env"
        prov = {}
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
        residency_values = any(
            record.get(key) is not None
            for record in reps
            for key in (
                "resident_entries",
                "resident_bytes",
                "residency_headroom_target",
                "scratch_pool_bytes",
            )
        )
        route_line = prov.get("route_decision_line")
        if route_line is None:
            log_path = root / f"{face}-{arm}-process{process}-run.log"
            route_line = (
                "present"
                if log_path.exists()
                and "[gemm-decide]" in log_path.read_text(errors="replace")
                else "missing"
            )
        gate_pass = (
            rc == 0
            and payload.get("valid") is True
            and payload.get("complete") is True
            and counters_present
            and route_line == "present"
        )
        arms.append(
            {
                "face": face,
                "arm": arm,
                "process": process,
                "rc": rc,
                "payload": payload,
                "steady": steady_records(payload),
                "error_reps": [record.get("rep") for record in errors],
                "rep1_death": any(record.get("rep") == 1 for record in errors),
                "counters_present": counters_present,
                "residency_values_non_null": residency_values,
                "route_decision_line": route_line,
                "gate_pass": gate_pass,
                "output": output_identity(payload),
                "provenance": prov,
            }
        )
    return arms


def analyze_group(face, arm, group):
    group = sorted(group, key=lambda item: item["process"])
    processes = [item["process"] for item in group]
    deaths = sum(bool(item["error_reps"]) for item in group)
    rep1_deaths = sum(item["rep1_death"] for item in group)
    by_process = {item["process"]: item["steady"] for item in group}
    positions = []
    means = []
    for position in range(1, 10):
        values = [
            records[position]["wall_ms"]
            for records in by_process.values()
            if position in records
        ]
        if len(values) >= 2:
            positions.append(position)
            means.append(statistics.mean(values))
    median_ms = statistics.median(means) if means else None
    first = group[0]["payload"]
    prompt_tokens = first.get("prompt_tokens")
    reference = REFERENCE_TOK_S[face]
    parity_ms = (
        prompt_tokens / reference * 1000
        if isinstance(prompt_tokens, int) and median_ms is not None
        else None
    )
    minimum_80_ms = parity_ms / 0.8 if parity_ms is not None else None
    return {
        "arm": arm,
        "processes": processes,
        "arms": len(group),
        "death_arms": deaths,
        "death_rate": deaths / len(group) if group else None,
        "rep1_death_arms": rep1_deaths,
        "rep1_death_rate": rep1_deaths / len(group) if group else None,
        "gate_pass_arms": sum(item["gate_pass"] for item in group),
        "counters_present_arms": sum(item["counters_present"] for item in group),
        "route_lines_present_arms": sum(
            item["route_decision_line"] == "present" for item in group
        ),
        "residency_values_non_null_arms": sum(
            item["residency_values_non_null"] for item in group
        ),
        "rc_by_process": {str(item["process"]): item["rc"] for item in group},
        "error_reps": {str(item["process"]): item["error_reps"] for item in group},
        "matched_positions": positions,
        "per_position_means_ms": means,
        "median_over_positions_ms": median_ms,
        "complete_matched_read": len(positions) == 9 and len(processes) >= 2,
        "prompt_tokens": prompt_tokens,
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
        "percent_of_reference_pin": parity_ms / median_ms * 100 if median_ms else None,
        "output": [item["output"] for item in group],
    }


def session_info(root):
    path = root / "session.log"
    text = path.read_text(errors="replace") if path.exists() else ""
    start = re.search(r"R70-SESSION-START (\S+)", text)
    done = re.search(r"R70-SESSION-DONE (\S+)", text)
    elapsed = re.search(r"elapsed_s=(\d+)", text)
    return {
        "start": start.group(1) if start else None,
        "done": done.group(1) if done else None,
        "elapsed_s": int(elapsed.group(1)) if elapsed else None,
        "cap_stops": len(re.findall(r"R73C-CAP-STOP", text)),
    }


def main():
    root = Path(sys.argv[1]).resolve()
    arms = load_arms(root)
    grouped = defaultdict(list)
    for item in arms:
        grouped[(item["face"], item["arm"])].append(item)
    faces = []
    for face in FACES:
        face_result = {"face": face, "arms": {}}
        for arm in ("board", "rollback"):
            face_result["arms"][arm] = analyze_group(
                face, arm, grouped.get((face, arm), [])
            )
        comparisons = []
        for process in (1, 2):
            board = next(
                (
                    item
                    for item in arms
                    if item["face"] == face
                    and item["arm"] == "board"
                    and item["process"] == process
                ),
                None,
            )
            rollback = next(
                (
                    item
                    for item in arms
                    if item["face"] == face
                    and item["arm"] == "rollback"
                    and item["process"] == process
                ),
                None,
            )
            if board and rollback:
                comparisons.append(
                    {
                        "process": process,
                        "available": all(
                            board["output"].get(key) is not None
                            and rollback["output"].get(key) is not None
                            for key in (
                                "stream_sha",
                                "logits_sha256",
                                "one_token_stream_sha",
                            )
                        ),
                        "stream_equal": board["output"]["stream_sha"] is not None
                        and rollback["output"]["stream_sha"] is not None
                        and board["output"]["stream_sha"]
                        == rollback["output"]["stream_sha"],
                        "logits_equal": board["output"]["logits_sha256"] is not None
                        and rollback["output"]["logits_sha256"] is not None
                        and board["output"]["logits_sha256"]
                        == rollback["output"]["logits_sha256"],
                        "one_token_stream_equal": board["output"][
                            "one_token_stream_sha"
                        ]
                        is not None
                        and rollback["output"]["one_token_stream_sha"] is not None
                        and board["output"]["one_token_stream_sha"]
                        == rollback["output"]["one_token_stream_sha"],
                        "board": board["output"],
                        "rollback": rollback["output"],
                    }
                )
        face_result["output_comparisons"] = comparisons
        board = face_result["arms"]["board"]
        rollback = face_result["arms"]["rollback"]
        if board["death_rate"] == rollback["death_rate"]:
            death_verdict = "DEATHS_WORKING_SET_STATE"
        elif board["death_rate"] == 0 and rollback["death_rate"] > 0:
            death_verdict = "ROLLBACK_ARMS_DIE_BOARD_COMPLETES"
        else:
            death_verdict = "DEATH_RATE_DIFFERS"
        face_result["death_verdict"] = death_verdict
        if (
            board["median_over_positions_ms"] is not None
            and rollback["median_over_positions_ms"] is not None
        ):
            delta = (
                rollback["median_over_positions_ms"] - board["median_over_positions_ms"]
            )
            face_result["rollback_minus_board_ms"] = delta
            face_result["wall_verdict"] = (
                "NEUTRAL"
                if abs(delta) <= 5.45
                else ("ROLLBACK_FASTER" if delta < 0 else "ROLLBACK_SLOWER")
            )
        else:
            face_result["rollback_minus_board_ms"] = None
            face_result["wall_verdict"] = "UN_GRADED"
        faces.append(face_result)
    all_equal = all(
        face["arms"]["board"]["death_rate"] == face["arms"]["rollback"]["death_rate"]
        for face in faces
    )
    any_faster = any(face["wall_verdict"] == "ROLLBACK_FASTER" for face in faces)
    if all_equal and not any_faster:
        status = "R73C_NO_MEASURED_WIN_WORKING_SET_DEATHS"
        verdict = "Paired arms die at the same rate on every face. Death is working-set state; the residency drop stands on other evidence, with no measured win on any gradeable face."
    elif any_faster:
        status = "R73C_ROLLBACK_WIN"
        verdict = (
            "Rollback is faster than the board control on at least one gradeable face."
        )
    else:
        status = "R73C_MIXED"
        verdict = "Paired results are mixed."
    result = {
        "status": status,
        "verdict": verdict,
        "session": session_info(root),
        "wheels": {
            "board": {
                "md5": "7f741814096164ab1883328c11882965",
                "version": "0.32.3.dev20261219+6312ad6c",
            },
            "rollback": {
                "md5": "67799cfa75b0c1f9fa34438880c1a712",
                "version": "0.32.3.dev20261220+bda8aaff",
            },
        },
        "faces": faces,
        "attention_class_total": "NOT_PRINTED_BY_R73C_PROBE",
    }
    (root / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# R73c paired session terminal",
        "",
        f"STATUS: {status}. Session {result['session']}.",
        "",
        f"VERDICT: {verdict}",
        "",
    ]
    for face in faces:
        lines.append(
            f"FACE {face['face']} DEATH_VERDICT {face['death_verdict']} WALL_VERDICT {face['wall_verdict']} ROLLBACK_MINUS_BOARD_MS {face['rollback_minus_board_ms']}"
        )
        for arm in ("board", "rollback"):
            row = face["arms"][arm]
            lines.append(
                f"ARM {face['face']} {arm} death_arms={row['death_arms']} arms={row['arms']} rep1_death_arms={row['rep1_death_arms']} death_rate={row['death_rate']} rep1_death_rate={row['rep1_death_rate']} rc_by_process={row['rc_by_process']} gate_pass_arms={row['gate_pass_arms']} counters_present_arms={row['counters_present_arms']} route_lines_present_arms={row['route_lines_present_arms']} residency_values_non_null_arms={row['residency_values_non_null_arms']} matched_positions={row['matched_positions']} median_over_positions_ms={row['median_over_positions_ms']} gap_to_80_ms={row['gap_to_80_percent_ms']} gap_to_100_ms={row['gap_to_100_percent_ms']} percent_reference={row['percent_of_reference_pin']}"
            )
            lines.append(
                f"PER_POSITION_MEANS {face['face']} {arm} positions={row['matched_positions']} means_ms={row['per_position_means_ms']}"
            )
        for comparison in face["output_comparisons"]:
            lines.append(
                f"OUTPUT {face['face']} process={comparison['process']} available={comparison['available']} stream_equal={comparison['stream_equal']} logits_equal={comparison['logits_equal']} one_token_stream_equal={comparison['one_token_stream_equal']}"
            )
    lines.extend(
        [
            "",
            "ATTENTION_CLASS_TOTAL NOT_PRINTED_BY_R73C_PROBE. R74 must print launch count and ms/step when available and name added per-tile traffic.",
            "No PR, answer-key change, precision move, anchor change, or vLLM touch.",
        ]
    )
    (root / "terminal.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "session": result["session"],
                "faces": [
                    {
                        "face": face["face"],
                        "death_verdict": face["death_verdict"],
                        "wall_verdict": face["wall_verdict"],
                        "board_death_rate": face["arms"]["board"]["death_rate"],
                        "rollback_death_rate": face["arms"]["rollback"]["death_rate"],
                        "board_median_ms": face["arms"]["board"][
                            "median_over_positions_ms"
                        ],
                        "rollback_median_ms": face["arms"]["rollback"][
                            "median_over_positions_ms"
                        ],
                    }
                    for face in faces
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
