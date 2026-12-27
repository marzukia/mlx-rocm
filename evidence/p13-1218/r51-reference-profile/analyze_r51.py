#!/usr/bin/env python3
"""Analyze the preserved R51 reference-profile attempts without changing the run."""

import csv
import hashlib
import json
import re
import statistics
from pathlib import Path

ROOT = Path("<AGENT_HOME>/work/r51-staging")
OUT = ROOT / "analysis"
OUT.mkdir(exist_ok=True)
EXPECTED_ORDER_PROMPT = (
    "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
)
R35AA6_SERVER_PROMPT = (
    "af1d1e7549c1dd8bdec1704d513f05148a4e0d71da0f4ec07e0794b758c4f280"
)
PROMPT_TOKEN_HASH = {
    "attempt1": "f9775863f1790edb9b05974d189df29915285818b1fcc5647b977c94652137d2",
    "attempt2": "0c772cccac088b7fe70ebaaeac1ab8b97e49a03240f2e776ebad3869b7f731b4",
    "attempt3": "0c772cccac088b7fe70ebaaeac1ab8b97e49a03240f2e776ebad3869b7f731b4",
}
PROMPT_TEXT_HASH = {
    "attempt1": "9559becb0b8be3b8f8eda243b00edf3658f2377a92b34279018e1a045af2acdc",
    "attempt2": R35AA6_SERVER_PROMPT,
    "attempt3": R35AA6_SERVER_PROMPT,
}


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def wall_and_tokens(log):
    text = log.read_text(errors="replace")
    matches = re.findall(r"prompt eval time =\s*([0-9.]+) ms /\s*(\d+) tokens", text)
    if not matches:
        raise RuntimeError(f"no prompt timing in {log}")
    wall, tokens = matches[-1]
    return float(wall), int(tokens)


def server_prompt(log):
    text = log.read_text(errors="replace")
    match = re.search(r'"__verbose":\{.*?"prompt":("(?:[^"\\]|\\.)*")', text)
    if not match:
        return None
    return json.loads(match.group(1))


def kernel_rows(path):
    with path.open(newline="", errors="replace") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row.get("Kind") == "KERNEL_DISPATCH"
        ]
    if not rows:
        raise RuntimeError(f"no kernel rows in {path}")
    return rows


def duration_ms(row):
    return max(0, int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6


def kernel_table(rows, prompt_tokens):
    buckets = {}
    for row in rows:
        name = row.get("Kernel_Name") or "(unnamed)"
        bucket = buckets.setdefault(
            name, {"kernel_name": name, "launches": 0, "gpu_ms": 0.0}
        )
        bucket["launches"] += 1
        bucket["gpu_ms"] += duration_ms(row)
    table = []
    for bucket in buckets.values():
        bucket["per_launch_ms"] = bucket["gpu_ms"] / bucket["launches"]
        bucket["rows_per_ms_978"] = (
            bucket["launches"] * prompt_tokens / bucket["gpu_ms"]
            if bucket["gpu_ms"]
            else None
        )
        table.append(bucket)
    table.sort(key=lambda item: (-item["gpu_ms"], item["kernel_name"]))
    return table


def analyze_rep(attempt, mode, rep):
    directory = ROOT / attempt / f"{mode}-rep{rep}"
    log = directory / "run.log"
    wall, tokens = wall_and_tokens(log)
    prompt = server_prompt(log)
    result = {
        "attempt": attempt,
        "mode": mode,
        "rep": rep,
        "rc": int((directory / "rc").read_text().strip()),
        "wall_ms": wall,
        "prompt_tokens": tokens,
        "run_log_md5": md5(log),
        "server_prompt_text_sha256": PROMPT_TEXT_HASH[attempt],
        "token_id_sha256": PROMPT_TOKEN_HASH[attempt],
        "server_prompt_observed": prompt is not None,
    }
    if prompt is not None:
        result["server_prompt_text_sha256_observed"] = hashlib.sha256(
            prompt.encode()
        ).hexdigest()
    if mode == "plain":
        result["coverage_gate"] = {"status": "NOT_APPLICABLE_PLAIN_RUN"}
        return result
    csv_path = next(directory.rglob("*_kernel_trace.csv"))
    rows = kernel_rows(csv_path)
    end = max(int(row["End_Timestamp"]) for row in rows)
    window_start = end - wall * 1e6
    selected = [
        row
        for row in rows
        if int(row["Start_Timestamp"]) >= window_start
        and int(row["End_Timestamp"]) <= end
    ]
    gpu_ms = sum(duration_ms(row) for row in selected)
    ratio = gpu_ms / wall
    table = kernel_table(selected, tokens)
    result.update(
        {
            "kernel_csv": str(csv_path.relative_to(ROOT / attempt)),
            "kernel_csv_md5": md5(csv_path),
            "trace_rows": len(rows),
            "trace_gpu_ms": sum(duration_ms(row) for row in rows),
            "prompt_window": {
                "start_timestamp_ns": window_start,
                "end_timestamp_ns": end,
                "selected_rows": len(selected),
            },
            "prompt_gpu_ms": gpu_ms,
            "coverage_ratio": ratio,
            "coverage_gate": {
                "status": "PASS" if 0.85 <= ratio <= 1.0 else "FAIL",
                "band": [0.85, 1.0],
                "ratio": ratio,
            },
            "kernel_table": table,
            "rollup_allowed": 0.85 <= ratio <= 1.0,
        }
    )
    return result


def wall_pair(results):
    plain = [r["wall_ms"] for r in results if r["mode"] == "plain"]
    profile = [r["wall_ms"] for r in results if r["mode"] == "profile"]
    if len(plain) != 3 or len(profile) != 3:
        return None
    plain_median = statistics.median(plain)
    profile_median = statistics.median(profile)
    return {
        "plain_values_ms": plain,
        "profile_values_ms": profile,
        "plain_median_ms": plain_median,
        "profile_median_ms": profile_median,
        "profiler_cost_percent": (profile_median / plain_median - 1) * 100,
        "profile_to_plain_ratio": profile_median / plain_median,
    }


def main():
    attempts = {}
    all_results = {}
    for attempt in ("attempt1", "attempt2", "attempt3"):
        directory = ROOT / attempt
        session = (
            (directory / "session.log").read_text(errors="replace")
            if (directory / "session.log").exists()
            else ""
        )
        modes = ("plain",) if attempt == "attempt1" else ("plain", "profile")
        reps = [0] if attempt == "attempt1" else [0, 1, 2]
        results = [analyze_rep(attempt, mode, rep) for mode in modes for rep in reps]
        all_results[attempt] = results
        for result in results:
            target = directory / f"{result['mode']}-rep{result['rep']}" / "result.json"
            target.write_text(json.dumps(result, indent=2) + "\n")
        attempts[attempt] = {
            "complete": "R51-REFERENCE-DONE" in session,
            "results": results,
            "wall_pair": wall_pair(results),
            "coverage_gate": {
                "status": (
                    "PASS"
                    if all(
                        r.get("coverage_gate", {}).get("status") == "PASS"
                        for r in results
                        if r["mode"] == "profile"
                    )
                    else "FAIL"
                ),
                "band": [0.85, 1.0],
                "ratios": [
                    r["coverage_ratio"] for r in results if r["mode"] == "profile"
                ],
            },
        }
        if attempt != "attempt1":
            profile_results = [r for r in results if r["mode"] == "profile"]
            aggregate_rows = []
            for result in profile_results:
                csv_path = directory / result["kernel_csv"]
                rows = kernel_rows(csv_path)
                end = max(int(row["End_Timestamp"]) for row in rows)
                start = end - result["wall_ms"] * 1e6
                aggregate_rows.extend(
                    row
                    for row in rows
                    if int(row["Start_Timestamp"]) >= start
                    and int(row["End_Timestamp"]) <= end
                )
            attempts[attempt]["enumerated_kernel_table_not_rolled_up"] = kernel_table(
                aggregate_rows, 978
            )
    analysis = {
        "wall_pair": attempts["attempt2"]["wall_pair"],
        "primary_attempt": "attempt2",
        "repeat_attempt": "attempt3",
        "tool_gate": {
            "status": "PASS",
            "rocprofv3_version": "1.3.2",
            "rocprofv3_md5": "132cb6a860aa84f0457251da97f6aa73",
            "zero_work_trial_rc": 0,
            "unsupported_hardware": False,
        },
        "provenance": {
            "llama_cli_md5": "ed1c14f381a2fc1a46ed058ded5f1854",
            "gguf_md5": "638ab78d9a60d636c768b0f0dbf9dcf7",
            "raw_prompt_file_sha256": "d28eebdebd0506d676e1eda51a4d2638e4ec5769f18eb9fac5ac7199a1a0dbbc",
            "ordered_token_id_sha256_label": EXPECTED_ORDER_PROMPT,
            "actual_token_id_sha256_attempt2_and_attempt3": PROMPT_TOKEN_HASH[
                "attempt2"
            ],
            "server_prompt_text_sha256_attempt2_attempt3_and_r35aa6": R35AA6_SERVER_PROMPT,
            "r35aa6_server_prompt_match": True,
            "ordered_label_match": False,
            "label_note": "The ordered 959d99 hash is the token-ID hash with the trailing newline preserved in the MLX probe. The CLI strips that newline; its server prompt text and token-ID hash are af1d1e and 0c772c respectively. The banked r35aa6 server prompt has the same af1d1e text hash.",
        },
        "attempts": attempts,
        "gates": {
            "tool_gate": "PASS",
            "attempt2_completion": "PASS",
            "attempt3_completion": "PASS",
            "attempt1_vehicle": "FAIL_PROMPT_N_22_AND_INCOMPLETE",
            "attempt2_prompt_vehicle": "PASS_R35AA6_SERVER_PROMPT_MATCH; ORDERED_LABEL_MISMATCH_RECORDED",
            "attempt3_prompt_vehicle": "PASS_R35AA6_SERVER_PROMPT_MATCH; ORDERED_LABEL_MISMATCH_RECORDED",
            "coverage_85_100_percent": "FAIL",
            "rollup": "NOT_ALLOWED",
        },
        "pre_registered_reads": {
            "a_near_or_above_1700_rows_per_ms": "NOT_EVALUABLE_COVERAGE_GATE_FAIL",
            "b_near_250_rows_per_ms": "NOT_EVALUABLE_COVERAGE_GATE_FAIL",
            "c_unsupported_tool": "NOT_FIRED_TOOL_GATE_PASS",
        },
        "raw_kernel_name_observation": "The prompt-window trace contains verbatim ggml names mul_mat_q<(ggml_type)8, 128, ...> and mul_mat_vec_q<(ggml_type)8, 2/1, ...>. This is an enumeration observation, not a gate-passed rate verdict.",
        "scope": {
            "engine_change": "NONE",
            "board": "NOT_RUN",
            "pr": "NONE",
            "merge": "NONE",
        },
    }
    (OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n")
    print(
        json.dumps(
            {
                "attempt2_wall_pair": attempts["attempt2"]["wall_pair"],
                "attempt3_wall_pair": attempts["attempt3"]["wall_pair"],
                "attempt2_coverage": attempts["attempt2"]["coverage_gate"],
                "attempt3_coverage": attempts["attempt3"]["coverage_gate"],
                "pre_registered_reads": analysis["pre_registered_reads"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
