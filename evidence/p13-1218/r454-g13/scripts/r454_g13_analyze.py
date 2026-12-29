#!/usr/bin/env python3
"""Compute Gate 13 speed-only rows from the fixed-probe raw bank."""

import json
import os
import re
import statistics
from pathlib import Path

FACES = {
    "llama32-3b": {
        "window": 475,
        "decode_pin": 190.5,
        "prefill_pin": 8448.6,
        "pin_prompt_n": 1021,
    },
    "phi4-mini": {
        "window": 512,
        "decode_pin": 111.7,
        "prefill_pin": 9609.1,
        "pin_prompt_n": 978,
    },
    "mistral-7b": {
        "window": 300,
        "decode_pin": 109.0,
        "prefill_pin": 4197.9,
        "pin_prompt_n": 1077,
    },
    "llama31-8b": {
        "window": 463,
        "decode_pin": 103.9,
        "prefill_pin": 2879.7,
        "pin_prompt_n": 1021,
    },
    "gemma-4-e4b": {
        "window": 512,
        "decode_pin": 107.8,
        "prefill_pin": 3907.8,
        "pin_prompt_n": 982,
    },
    "qwen35-4b": {
        "window": 512,
        "decode_pin": 133.2,
        "prefill_pin": 3968.2,
        "pin_prompt_n": 1005,
    },
    "nemotron-e4b": {
        "window": 512,
        "decode_pin": 95.5,
        "prefill_pin": 4534.2,
        "pin_prompt_n": 982,
    },
}
WHEEL = "7561f76800808802b65e8e639e4d7b42"
GATE_STATUS = "FAIL_C13 / EXACTNESS_BLOCKED"


def median(values):
    return statistics.median(values) if values else None


def spread(values):
    return max(values) - min(values) if values else None


def slow_rate(values):
    if not values:
        return None
    minimum = min(values)
    return sum(value > 1.10 * minimum for value in values) / len(values)


def metrics(record, window):
    prompt_tokens = record.get("prompt_tokens")
    prefill_ms = record.get("prefill_wall_ms")
    decode_ms = record.get("decode_wall_ms")
    if (
        decode_ms is None
        and record.get("full_wall_ms") is not None
        and prefill_ms is not None
    ):
        decode_ms = record["full_wall_ms"] - prefill_ms
    direct_ms = record.get("direct_decode_wall_ms")
    generated = record.get("generated_token_ids")
    direct = record.get("direct_generated_token_ids")
    stream_match = bool(
        generated is not None
        and direct is not None
        and generated == direct
        and record.get("stream_sha") == record.get("direct_stream_sha")
    )
    return {
        "prompt_tokens": prompt_tokens,
        "prefill_wall_ms": prefill_ms,
        "graded_decode_wall_ms": decode_ms,
        "fast_decode_wall_ms": direct_ms,
        "graded_decode_tok_s": 1000 * (window - 1) / decode_ms if decode_ms else None,
        "fast_decode_tok_s": 1000 * (window - 1) / direct_ms if direct_ms else None,
        "prefill_tok_s": (
            1000 * prompt_tokens / prefill_ms if prompt_tokens and prefill_ms else None
        ),
        "stream_match": stream_match,
        "graded_stream_sha": record.get("stream_sha"),
        "fast_stream_sha": record.get("direct_stream_sha"),
    }


def read_sample(raw, face, sample):
    path = raw / face / f"sample{sample}" / f"{face}-unprofiled.json"
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    window = FACES[face]["window"]
    steady = [
        r for r in payload.get("reps", []) if not r.get("cold") and "error" not in r
    ]
    record = steady[0] if len(steady) == 1 else None
    values = metrics(record, window) if record else {}
    valid = bool(
        payload.get("valid")
        and len(steady) == 1
        and values.get("stream_match")
        and all(
            values.get(key) is not None
            for key in ("graded_decode_tok_s", "fast_decode_tok_s", "prefill_tok_s")
        )
    )
    return {
        "path": path,
        "payload": payload,
        "record": record,
        "values": values,
        "valid": valid,
        "retained_reps": len(payload.get("reps", [])),
        "steady_reps": len(steady),
    }


def main():
    root = Path(
        os.environ.get("R454_G13_ROOT", str(Path(__file__).resolve().parents[1]))
    )
    raw = Path(os.environ.get("R454_G13_RAW", str(root / "raw")))
    session_path = raw / "session.log"
    session_text = session_path.read_text() if session_path.exists() else ""
    faces = {}
    rows = []
    retained_reps = 0
    steady_reps = 0
    for face, spec in FACES.items():
        items = [read_sample(raw, face, sample) for sample in range(5)]
        present = [item for item in items if item is not None]
        valid = [item for item in present if item["valid"]]
        retained_reps += sum(item["retained_reps"] for item in present)
        steady_reps += sum(item["steady_reps"] for item in present)
        values = {
            key: [
                item["values"][key]
                for item in valid
                if item["values"].get(key) is not None
            ]
            for key in ("graded_decode_tok_s", "fast_decode_tok_s", "prefill_tok_s")
        }
        n = len(valid)
        eligible = (
            n == 5
            and len(present) == 5
            and all(item["values"]["stream_match"] for item in valid)
        )
        result = {
            "face": face,
            "window": spec["window"],
            "wheel_md5": WHEEL,
            "processes_present": len(present),
            "steady_valid_processes": n,
            "eligible_for_speed_row": eligible,
            "ineligible_reason": None if eligible else f"n={n} or stream defect",
            "stream_defect": any(
                not item["values"].get("stream_match", False) for item in present
            ),
            "source_files": [str(item["path"].relative_to(raw)) for item in valid],
            "all_source_files": [
                str(item["path"].relative_to(raw)) for item in present
            ],
            "observations": [
                {
                    "sample": item["path"].parent.name,
                    "valid": item["valid"],
                    "stream_match": item["values"].get("stream_match"),
                    "graded_stream_sha": item["values"].get("graded_stream_sha"),
                    "fast_stream_sha": item["values"].get("fast_stream_sha"),
                    **item["values"],
                }
                for item in present
            ],
            "gate_status": GATE_STATUS,
            "score_pass_claimed": False,
            "logits_digest_change": "NOT_MEASURED_IN_GATE13_SPEED_ROUND",
        }
        for key, values_for_key in values.items():
            result[f"{key}_values"] = values_for_key
            result[f"median_{key}"] = median(values_for_key)
            result[f"{key}_spread"] = spread(values_for_key)
            result[f"{key}_slow_mode_rate"] = slow_rate(values_for_key)
        if (
            values["graded_decode_tok_s"]
            and values["fast_decode_tok_s"]
            and values["prefill_tok_s"]
        ):
            result["graded_decode_pct_of_pin"] = (
                result["median_graded_decode_tok_s"] / spec["decode_pin"] * 100
            )
            result["fast_decode_pct_of_pin"] = (
                result["median_fast_decode_tok_s"] / spec["decode_pin"] * 100
            )
            result["prefill_pct_of_pin"] = (
                result["median_prefill_tok_s"] / spec["prefill_pin"] * 100
            )
        if eligible:
            first = valid[0]["values"]
            row = {
                "face": face,
                "window": spec["window"],
                "wheel_md5": WHEEL,
                "n": n,
                "graded_decode_tok_s": result["median_graded_decode_tok_s"],
                "fast_decode_tok_s": result["median_fast_decode_tok_s"],
                "prefill_tok_s": result["median_prefill_tok_s"],
                "graded_decode_spread_tok_s": result["graded_decode_tok_s_spread"],
                "fast_decode_spread_tok_s": result["fast_decode_tok_s_spread"],
                "prefill_spread_tok_s": result["prefill_tok_s_spread"],
                "graded_decode_slow_mode_rate": result[
                    "graded_decode_tok_s_slow_mode_rate"
                ],
                "fast_decode_slow_mode_rate": result[
                    "fast_decode_tok_s_slow_mode_rate"
                ],
                "prefill_slow_mode_rate": result["prefill_tok_s_slow_mode_rate"],
                "frozen_printed_decode_pin_tok_s": spec["decode_pin"],
                "frozen_printed_prefill_pin_tok_s": spec["prefill_pin"],
                "graded_decode_pct_of_pin": result["graded_decode_pct_of_pin"],
                "fast_decode_pct_of_pin": result["fast_decode_pct_of_pin"],
                "prefill_pct_of_pin": result["prefill_pct_of_pin"],
                "prompt_tokens": first["prompt_tokens"],
                "pin_prompt_n": spec["pin_prompt_n"],
                "stream_match": True,
                "gate_status": GATE_STATUS,
                "score_pass_claimed": False,
                "logits_digest_change": "NOT_MEASURED_IN_GATE13_SPEED_ROUND",
                "source_files": result["source_files"],
            }
            rows.append(row)
        faces[face] = result
    starts = re.findall(r"GATE13_START iso=(\S+)", session_text)
    dones = re.findall(
        r"GATE13_DONE iso=(\S+) elapsed_s=(\d+) rc=(\d+) result_files=(\d+) expected_result_files=(\d+) stop=(\d+)",
        session_text,
    )
    output = {
        "gate": "R454 Gate 13 fixed-probe measurement",
        "scope": "SEVEN_AUTO_REGRESSIVE_DECODE_SPEED_ROWS_ONLY",
        "candidate_table_only": True,
        "published_rows_edited": False,
        "chart_rendered": False,
        "answer_key_repinned": False,
        "anchors_changed": False,
        "score_pass_claimed": False,
        "gate_status": GATE_STATUS,
        "logits_digest_change": "NOT_MEASURED_IN_GATE13_SPEED_ROUND",
        "mixed_builds": False,
        "session": {
            "start_stamps": starts,
            "done_stamps": dones,
            "session_bound_s": 1800,
            "face_start_stamps": {
                face: re.findall(
                    rf"GATE13_FACE_START iso=(\S+) face={re.escape(face)} ",
                    session_text,
                )
                for face in FACES
            },
            "face_done_stamps": {
                face: re.findall(
                    rf"GATE13_FACE_DONE iso=(\S+) face={re.escape(face)} ", session_text
                )
                for face in FACES
            },
        },
        "count_definitions": {
            "driver_processes": len(starts),
            "os_probe_processes": sum(
                item["processes_present"] for item in faces.values()
            ),
            "samples": sum(item["processes_present"] for item in faces.values()),
            "retained_reps": retained_reps,
            "steady_reps": steady_reps,
            "decode_arm_passes": retained_reps * 2,
            "prompt_arm_passes": retained_reps,
            "total_timed_passes": retained_reps * 3,
            "cold_records_excluded": retained_reps - steady_reps,
            "arm_pass_definition": "each retained rep contains GRADED decode, FAST decode, and prompt timing; steady counts exclude cold rep 0",
        },
        "faces": faces,
        "speed_rows": rows,
    }
    (root / "analysis.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n"
    )
    candidate = {
        "rows": rows,
        "scope": output["scope"],
        "candidate_row_count": len(rows),
        "candidate_table_only": True,
        "published": False,
        "gate_status": GATE_STATUS,
        "score_pass_claimed": False,
        "ineligible_faces": [
            {
                "face": face,
                "n": item["steady_valid_processes"],
                "reason": item["ineligible_reason"],
            }
            for face, item in faces.items()
            if not item["eligible_for_speed_row"]
        ],
    }
    (root / "candidate-table.json").write_text(
        json.dumps(candidate, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "result_files": output["count_definitions"]["os_probe_processes"],
                "speed_rows": len(rows),
                "faces": {
                    face: {
                        "n": item["steady_valid_processes"],
                        "eligible": item["eligible_for_speed_row"],
                    }
                    for face, item in faces.items()
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
