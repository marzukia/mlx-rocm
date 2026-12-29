#!/usr/bin/env python3
"""Analyze R70 raw arms with matched positions and both reference bars."""

import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

FACES = (
    "llama32-3b",
    "phi4-mini",
    "mistral-7b",
    "llama31-8b",
    "gemma-4-e4b",
    "qwen35-4b",
    "nemotron-e4b",
)
REFERENCE_TOK_S = {
    "llama32-3b": 8448.6,
    "phi4-mini": 9609.1,
    "mistral-7b": 4197.9,
    "llama31-8b": 2879.7,
    "gemma-4-e4b": 3907.8,
    "qwen35-4b": 3968.2,
    "nemotron-e4b": 4534.2,
}
REFERENCE_PROMPT_N = {
    "llama32-3b": 1021,
    "phi4-mini": 978,
    "mistral-7b": 1077,
    "llama31-8b": 1021,
    "gemma-4-e4b": 982,
    "qwen35-4b": 1005,
    "nemotron-e4b": 982,
}


def load_session(root):
    path = root / "session.log"
    text = path.read_text(errors="replace") if path.exists() else ""
    start = re.search(r"R70-SESSION-START (\S+)", text)
    done = re.search(r"R70-SESSION-DONE (\S+)", text)
    cap = re.findall(r"R70-CAP-STOP[^\n]*", text)
    return {
        "start": start.group(1) if start else None,
        "done": done.group(1) if done else None,
        "cap_stops": cap,
    }


def load_arms(root):
    arms = defaultdict(list)
    for path in sorted(root.glob("*process*-raw/*.json")):
        try:
            payload = json.loads(path.read_text())
        except Exception as exc:  # noqa: BLE001
            arms["UNPARSED"].append({"path": str(path), "error": str(exc)})
            continue
        face = payload.get("face", "UNKNOWN")
        match = re.search(r"process(\d+)-raw", str(path))
        process = int(match.group(1)) if match else -1
        payload["_process"] = process
        payload["_path"] = str(path)
        arms[face].append(payload)
    return arms


def steady_records(payload):
    result = {}
    for record in payload.get("reps", []):
        if (
            record.get("cold")
            or record.get("error")
            or not isinstance(record.get("wall_ms"), (int, float))
        ):
            continue
        result[record.get("rep")] = record
    return result


def analyze_face(face, payloads, session):
    payloads = sorted(payloads, key=lambda item: item.get("_process", -1))
    processes = [item.get("_process", -1) for item in payloads]
    by_process = {item.get("_process", -1): steady_records(item) for item in payloads}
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
    first = payloads[0] if payloads else {}
    prompt_tokens = first.get("prompt_tokens")
    reference = REFERENCE_TOK_S[face]
    parity_ms = (
        prompt_tokens / reference * 1000
        if isinstance(prompt_tokens, int) and median_ms is not None
        else None
    )
    minimum_80_ms = parity_ms / 0.8 if parity_ms is not None else None
    complete = len(positions) == 9 and len(processes) >= 2
    counter_rows = [
        record
        for payload in payloads
        for record in payload.get("reps", [])
        if not record.get("error")
    ]
    if not complete:
        counter_class = "UN_GRADED_ALLOCATION_FAILURE"
    elif counter_rows and all(
        (record.get("hits") or 0) == 0
        and (record.get("inserts") or 0) == 0
        and (record.get("effective_cap") or 0) == 0
        for record in counter_rows
    ):
        counter_class = "INERT_COUNTERS_NOT_CACHE_COUNTER_VERIFIED"
    else:
        counter_class = "CACHE_COUNTER_VERIFIED"
    reference_prompt_n = REFERENCE_PROMPT_N[face]
    denominator_note = (
        f"measured prompt tokens {prompt_tokens} versus anchor prompt tokens {reference_prompt_n}; percentage uses the measured denominator"
        if isinstance(prompt_tokens, int) and prompt_tokens != reference_prompt_n
        else ""
    )
    result = {
        "face": face,
        "status": (
            "MATCHED_POSITION_READ_COMPLETE"
            if complete
            else "PARTIAL_OR_SINGLE_PROCESS"
        ),
        "counter_class": counter_class,
        "denominator_note": denominator_note,
        "population": {
            "processes": processes,
            "attempt_session": session["start"],
            "matched_positions": positions,
            "required_steady_positions": 9,
        },
        "processes_with_raw_payload": len(payloads),
        "prompt_tokens": prompt_tokens,
        "reference_pin_tok_s": reference,
        "per_position_means_ms": means,
        "median_over_positions_ms": median_ms,
        "median_of_process_medians_retired": True,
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
        "percent_of_80_percent_line": (
            minimum_80_ms / median_ms * 100 if median_ms and minimum_80_ms else None
        ),
        "provenance": [
            {
                "process": item.get("_process"),
                "repo_head": item.get("repo_head"),
                "wheel_so_md5": item.get("wheel_so_md5"),
                "path": item.get("_path"),
            }
            for item in payloads
        ],
        "errors": [item.get("error") for item in payloads if item.get("error")],
    }
    return result


def main():
    root = Path(sys.argv[1]).resolve()
    arms = load_arms(root)
    session = load_session(root)
    faces = [analyze_face(face, arms.get(face, []), session) for face in FACES]
    unparsed = arms.get("UNPARSED", [])
    met_80 = [
        face["face"]
        for face in faces
        if face["gap_to_80_percent_ms"] is not None
        and face["gap_to_80_percent_ms"] <= 0
    ]
    below_80 = [
        face["face"]
        for face in faces
        if face["gap_to_80_percent_ms"] is not None and face["gap_to_80_percent_ms"] > 0
    ]
    ungraded = [
        face["face"]
        for face in faces
        if face["status"] != "MATCHED_POSITION_READ_COMPLETE"
    ]
    result = {
        "status": (
            "R70_PARTIAL"
            if any(face["status"] != "MATCHED_POSITION_READ_COMPLETE" for face in faces)
            else "R70_READ_COMPLETE"
        ),
        "session": session,
        "faces": faces,
        "unparsed": unparsed,
        "summary": {
            "faces_meeting_80_percent": met_80,
            "faces_below_80_percent": below_80,
            "faces_ungraded": ungraded,
        },
        "scope": "R70 reading-leg board battery; no PR, answer-key change, precision move, or anchor change",
    }
    (root / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# R70 current-tree board battery terminal",
        "",
        f"STATUS: {result['status']}. Session start={result['session']['start']} done={result['session']['done']}. Cap stops={len(result['session']['cap_stops'])}.",
        "",
        f"SUMMARY faces_meeting_80_percent={met_80} faces_below_80_percent={below_80} faces_ungraded={ungraded}",
        "",
    ]
    for face in faces:
        lines.append(
            f"FACE {face['face']} STATUS {face['status']} COUNTER_CLASS {face['counter_class']} DENOMINATOR_NOTE {face['denominator_note']} processes={face['population']['processes']} matched_positions={face['population']['matched_positions']} median_over_positions_ms={face['median_over_positions_ms']} gap_to_80_ms={face['gap_to_80_percent_ms']} gap_to_100_ms={face['gap_to_100_percent_ms']} percent_reference={face['percent_of_reference_pin']} percent_of_80_line={face['percent_of_80_percent_line']}"
        )
    lines.extend(
        [
            "",
            "MEDIAN-OF-PROCESS-MEDIANS IS RETIRED FROM VERDICT LINES. Each reported wall is the median of per-position means over matched positions; the process and attempt-session population is named above.",
            "No PR, answer-key change, precision move, or anchor change. Raw arms and per-rep route counters remain in the attempt directory.",
        ]
    )
    (root / "terminal.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "faces": [
                    {
                        "face": face["face"],
                        "status": face["status"],
                        "median_ms": face["median_over_positions_ms"],
                    }
                    for face in faces
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
