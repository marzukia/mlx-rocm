#!/usr/bin/env python3
"""R57 fixed three-process mistral wall tie-breaker."""

import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

LINE_MS = 321.2916
EXPECTED_SO = "7f741814096164ab1883328c11882965"


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def session_time(session):
    starts = re.findall(r"R57-START (\S+)", session)
    dones = re.findall(r"R57-DONE (\S+)", session)
    if not starts or not dones:
        return {
            "start": starts[0] if starts else "missing",
            "done": dones[-1] if dones else "missing",
            "seconds": None,
        }

    def parse(value):
        return datetime.fromisoformat(value.replace("Z", "+00:00"))

    try:
        seconds = (parse(dones[-1]) - parse(starts[0])).total_seconds()
    except ValueError:
        seconds = None
    return {"start": starts[0], "done": dones[-1], "seconds": seconds}


def main():
    if len(sys.argv) != 5:
        raise SystemExit("usage: r57_analyze.py ATTEMPT_DIR REPO SO PROMPT")
    attempt = Path(sys.argv[1])
    repo = Path(sys.argv[2])
    so = Path(sys.argv[3])
    prompt = Path(sys.argv[4])
    session_path = attempt / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    result = {
        "status": "INSTRUMENT_FINDING",
        "face": "mistral-7b",
        "processes": [],
        "errors": [],
        "process_failures": [],
        "machine_time": session_time(session),
        "provenance": {
            "repo_head": subprocess.check_output(
                ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
            ).strip(),
            "wheel_so_md5": md5_file(so),
            "prompt_file_md5": md5_file(prompt),
        },
        "rule": {
            "face_figure": "median of three process medians",
            "line_ms": LINE_MS,
            "standard_error": "sample SD of the three process medians / sqrt(3)",
            "verdict_band": "3 standard errors of those three medians",
        },
        "scope": {
            "engine_change": "NONE",
            "answer_key_change": "NONE",
            "pr": "NONE",
            "merge": "NONE",
        },
    }
    if result["provenance"]["wheel_so_md5"] != EXPECTED_SO:
        result["errors"].append("WHEEL_MD5_MISMATCH")
    for index in range(1, 5):
        directory = attempt / f"process-{index}"
        result_path = directory / "raw/mistral-7b-unprofiled.json"
        dry_path = directory / "raw/mistral-7b-unprofiled-dry.json"
        if not result_path.exists() or not dry_path.exists():
            result["process_failures"].append(
                f"PROCESS_{index}:RESULT_OR_DRY_RUN_MISSING"
            )
            continue
        payload = json.loads(result_path.read_text())
        dry = json.loads(dry_path.read_text())
        if (
            not payload.get("complete")
            or not payload.get("valid")
            or not payload.get("stream_stable")
            or not payload.get("counter_layout_valid")
        ):
            result["process_failures"].append(f"PROCESS_{index}:ARM_VALIDITY_FAIL")
        if (
            payload.get("wheel_so_md5") != EXPECTED_SO
            or payload.get("prompt_sha256")
            != "69095c639045b164f4e2e1cc7b82f050c28bf1057d9dc847abfadebeba38378e"
        ):
            result["process_failures"].append(f"PROCESS_{index}:PROVENANCE_MISMATCH")
        if (
            dry.get("status") != "DRY_RUN_OK"
            or dry.get("requested_allocation_bytes") != 117440512
            or dry.get("actual_allocation_nbytes") != 117440512
        ):
            result["process_failures"].append(f"PROCESS_{index}:DRY_RUN_FAIL")
        steady = payload.get("steady", {})
        if steady.get("n") != 9 or steady.get("median_ms") is None:
            result["process_failures"].append(f"PROCESS_{index}:STEADY_MEDIAN_MISSING")
            continue
        if any(
            failure.startswith(f"PROCESS_{index}:")
            for failure in result["process_failures"]
        ):
            continue
        result["processes"].append(
            {
                "process": index,
                "median_ms": steady["median_ms"],
                "spread_ms": steady.get("spread_ms"),
                "walls_ms": steady.get("walls_ms"),
                "hits": [record.get("hits") for record in payload.get("reps", [])],
                "inserts": [
                    record.get("inserts") for record in payload.get("reps", [])
                ],
                "evictions": [
                    record.get("evictions") for record in payload.get("reps", [])
                ],
                "cache_peak": [
                    record.get("cache_peak") for record in payload.get("reps", [])
                ],
                "effective_cap": [
                    record.get("effective_cap") for record in payload.get("reps", [])
                ],
                "churn_state_label": payload.get("churn_state_label"),
                "dry_run": {
                    "status": dry.get("status"),
                    "requested_allocation_bytes": dry.get("requested_allocation_bytes"),
                    "actual_allocation_nbytes": dry.get("actual_allocation_nbytes"),
                    "weight_file_bytes": dry.get("weight_file_bytes"),
                    "active_loaded_bytes": dry.get("active_loaded_bytes"),
                },
            }
        )
    if len(result["processes"]) >= 3 and not result["errors"]:
        result["additional_processes"] = result["processes"][3:]
        result["processes"] = result["processes"][:3]
        medians = [process["median_ms"] for process in result["processes"]]
        face_median = statistics.median(medians)
        sem = statistics.stdev(medians) / math.sqrt(3)
        three_sem = 3 * sem
        delta = abs(LINE_MS - face_median)
        resolved = delta > three_sem
        verdict = (
            ("FAIL" if face_median > LINE_MS else "PASS")
            if resolved
            else "UNRESOLVED_STATE_CONTROLLED_FOLLOW_UP"
        )
        result.update(
            {
                "status": "COMPLETE" if resolved else "UNRESOLVED",
                "face_figure": {
                    "statistic": "median of three process medians",
                    "process_medians_ms": medians,
                    "median_ms": face_median,
                    "standard_error_ms": sem,
                    "three_standard_errors_ms": three_sem,
                    "line_ms": LINE_MS,
                    "absolute_delta_ms": delta,
                    "verdict": verdict,
                    "verdict_stands": resolved,
                    "board_row": (
                        "ELIGIBLE_PENDING_CLOUDY_RULING"
                        if resolved
                        else "NOT_PUBLISHED_UNRESOLVED"
                    ),
                },
                "cross_process_measurement_floor": {
                    "leg": "reading wall",
                    "regime": "cross-session",
                    "churn_state_label": True,
                    "reference_medians_ms": {
                        "r55b_unprofiled": 309.00123715400696,
                        "r52_prefill": 329.7968441620469,
                        "mistral_a1_bank": 328.681010985747,
                    },
                    "ratio_max_over_min": max(
                        309.00123715400696, 329.7968441620469, 328.681010985747
                    )
                    / min(309.00123715400696, 329.7968441620469, 328.681010985747),
                    "percent_max_over_min_minus_100": (
                        max(309.00123715400696, 329.7968441620469, 328.681010985747)
                        / min(309.00123715400696, 329.7968441620469, 328.681010985747)
                        - 1
                    )
                    * 100,
                },
            }
        )
    else:
        result["errors"].extend(result["process_failures"])
        result["face_figure"] = {
            "verdict": "NOT_EVALUABLE",
            "board_row": "NOT_PUBLISHED_INSTRUMENT_FINDING",
        }
    (attempt / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# R57 mistral three-process wall tie-breaker terminal",
        "",
        f"STATUS: {result['status']}; face_figure_verdict={result['face_figure'].get('verdict')}; board_row={result['face_figure'].get('board_row')}.",
        f"MACHINE TIME: {json.dumps(result['machine_time'], sort_keys=True)}.",
        f"PROVENANCE: {json.dumps(result['provenance'], sort_keys=True)}.",
        f"ERRORS: {json.dumps(result['errors'])}.",
    ]
    if result.get("process_failures"):
        lines.append(f"PROCESS FAILURES: {json.dumps(result['process_failures'])}.")
    for process in result["processes"]:
        lines.append(f"PROCESS {json.dumps(process, sort_keys=True)}")
    if "process_medians_ms" in result["face_figure"]:
        lines.append(
            f"FACE FIGURE: {json.dumps(result['face_figure'], sort_keys=True)}."
        )
    lines.append(
        "No speed sentence, PR, answer-key change, or engine change is published."
    )
    (attempt / "terminal.md").write_text("\n".join(lines) + "\n")
    return 0 if result["status"] in {"COMPLETE", "UNRESOLVED"} else 2


if __name__ == "__main__":
    sys.exit(main())
