#!/usr/bin/env python3
"""R28 planted-case checks and independent phase/gate analysis."""

import csv
import json
import re
import statistics
import sys
from pathlib import Path

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
R28_LINE = re.compile(
    r"^R28PHASE D=(\d+) qL=(\d+) kL=(\d+) "
    r"kv_tile_staging_cycles=("
    + NUMBER
    + r") matrix_accumulation_cycles=("
    + NUMBER
    + r") softmax_rescale_cycles=("
    + NUMBER
    + r") output_store_cycles=("
    + NUMBER
    + r") cost_kv_tile_staging_cycles=("
    + NUMBER
    + r") cost_matrix_accumulation_cycles=("
    + NUMBER
    + r") cost_softmax_rescale_cycles=("
    + NUMBER
    + r") cost_output_store_cycles=("
    + NUMBER
    + r") span_cycles=("
    + NUMBER
    + r")"
)
OLD_R28_LINE = re.compile(
    r"^R28PHASE D=(\d+) qL=(\d+) kL=(\d+) phases=("
    + NUMBER
    + r") ("
    + NUMBER
    + r") ("
    + NUMBER
    + r") ("
    + NUMBER
    + r") costs=("
    + NUMBER
    + r") ("
    + NUMBER
    + r") ("
    + NUMBER
    + r") ("
    + NUMBER
    + r")"
)
DENOMINATOR_MS = 0.887161548
CLASS_CEILING_MS = 18.057157
EXPECTED_STREAM_1 = "3cb65cad26f0a517"
EXPECTED_STREAM_8 = "adc48af7fc0a03dc"
EXPECTED_LOGITS = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
PHASE_NAMES = [
    "kv_tile_staging",
    "matrix_accumulation",
    "softmax_rescale",
    "output_store",
]


def partition_check(phase_ms, denominator_ms=DENOMINATOR_MS):
    ratio = sum(phase_ms) / denominator_ms
    return 0.85 <= ratio <= 1.15, ratio


def coverage_check(actual_rows, expected_rows):
    return actual_rows == expected_rows


def parse_phase_line(line):
    match = R28_LINE.match(line)
    if match:
        return {
            "phases_cycles": [float(match.group(index)) for index in range(4, 8)],
            "costs_cycles": [float(match.group(index)) for index in range(8, 12)],
            "span_cycles": float(match.group(12)),
        }
    match = OLD_R28_LINE.match(line)
    if match:
        return {
            "phases_cycles": [float(match.group(index)) for index in range(4, 8)],
            "costs_cycles": [float(match.group(index)) for index in range(8, 12)],
            "span_cycles": None,
        }
    return None


def contamination_check(control_ms, candidate_ms):
    ratio = candidate_ms / control_ms if control_ms else float("inf")
    return 0.97 <= ratio <= 1.03, ratio


def pin_check(payload):
    gate = payload.get("output_gate") or {}
    reps = payload.get("reps") or []
    return bool(
        payload.get("valid") is True
        and gate.get("pass") is True
        and gate.get("stream_sha") == EXPECTED_STREAM_8
        and gate.get("logits_sha256") == EXPECTED_LOGITS
        and reps
        and all(row.get("stream_sha") == EXPECTED_STREAM_1 for row in reps)
    )


def layout_check(text):
    smem = re.search(
        r"\[wmma-layout\].*dynamic_smem=(\d+).*global_scratch_bytes=", text
    )
    occupancy = re.search(r"\[wmma-layout\].*blocks_per_CU=(\d+)", text)
    return bool(
        smem
        and occupancy
        and int(smem.group(1)) == 16384
        and int(occupancy.group(1)) == 4
    )


def self_test():
    good_partition = [DENOMINATOR_MS * 0.25] * 4
    bad_partition = [
        DENOMINATOR_MS * 0.50,
        DENOMINATOR_MS * 0.30,
        DENOMINATOR_MS * 0.20,
        DENOMINATOR_MS * 0.20,
    ]
    checks = [
        (
            "partition",
            partition_check(good_partition)[0],
            partition_check(bad_partition)[0],
        ),
        (
            "matrix_window",
            contamination_check(100.0, 100.0)[0],
            contamination_check(100.0, 104.0)[0],
        ),
        (
            "output_pins",
            pin_check(
                {
                    "valid": True,
                    "output_gate": {
                        "pass": True,
                        "stream_sha": EXPECTED_STREAM_8,
                        "logits_sha256": EXPECTED_LOGITS,
                    },
                    "reps": [{"stream_sha": EXPECTED_STREAM_1}],
                }
            ),
            pin_check({"valid": True, "output_gate": {"pass": False}}),
        ),
        (
            "layout",
            layout_check(
                "[wmma-layout] dynamic_smem=16384 global_scratch_bytes=1 [wmma-layout] blocks_per_CU=4"
            ),
            layout_check(
                "[wmma-layout] dynamic_smem=32768 global_scratch_bytes=1 [wmma-layout] blocks_per_CU=2"
            ),
        ),
        ("coverage_scope", coverage_check(93, 93), coverage_check(154, 93)),
    ]
    ok = True
    for name, good, bad in checks:
        good_ok = bool(good)
        bad_ok = not bool(bad)
        ok = ok and good_ok and bad_ok
        print(f"R28-PLANTED-GOOD-CASE gate={name} pass={good_ok}")
        print(
            f"R28-PLANTED-BAD-CASE gate={name} gate_pass={bool(bad)} expected_fail={bad_ok}"
        )
    return 0 if ok else 1


def class_for(name):
    lowered = name.lower()
    if any(token in lowered for token in ("sdpa", "attention", "flash", "logsumexp")):
        return "attention"
    if any(
        token in lowered
        for token in (
            "cijk",
            "qmm",
            "qmv",
            "gemm",
            "matmul",
            "gemv",
            "rocblas",
            "ggml",
            "mul_mat",
        )
    ):
        return "matrix"
    return "other"


def trace_rows(root, arm):
    rows = []
    for path in sorted((root / "traces" / arm).rglob("*kernel_trace.csv")):
        with path.open(newline="", errors="replace") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def window_rows(rows, record):
    selected = [
        row
        for row in rows
        if record.get("start_ns") is not None
        and record.get("end_ns") is not None
        and int(record["start_ns"])
        <= int(row.get("Start_Timestamp", "0"))
        <= int(record["end_ns"])
    ]
    matrix = [
        row for row in selected if class_for(row.get("Kernel_Name") or "") == "matrix"
    ]
    wmma = [
        row
        for row in selected
        if "kernel_sdpa_flash_wmma" in (row.get("Kernel_Name") or "")
    ]
    duration = sum(
        max(
            0, int(row.get("End_Timestamp", "0")) - int(row.get("Start_Timestamp", "0"))
        )
        / 1e6
        for row in matrix
    )
    return {
        "matrix_launches": len(matrix),
        "matrix_duration_ms": duration,
        "wmma_launches": len(wmma),
        "selected_rows": len(selected),
    }


def load_arm(root, arm):
    result_path = root / "raw" / arm / "result.json"
    log_path = root / "logs" / f"{arm}.log"
    payload = json.loads(result_path.read_text())
    text = log_path.read_text(errors="replace")
    rows = trace_rows(root, arm)
    windows = [
        window_rows(rows, record)
        for record in payload.get("reps", [])
        if not record.get("cold") and "error" not in record
    ]
    return payload, text, windows


def analyze(root):
    arms = {arm: load_arm(root, arm) for arm in ("control", "instrumented")}
    analysis = {"status": "R28_ANALYSIS", "gates": {}, "arms": {}}
    planted = self_test()
    analysis["planted_cases_pass"] = planted == 0
    for arm, (payload, text, windows) in arms.items():
        analysis["arms"][arm] = {
            "wheel_md5": payload.get("wheel_md5"),
            "repo_head": payload.get("repo_head"),
            "valid": payload.get("valid"),
            "output_pin_pass": pin_check(payload),
            "layout_pass": layout_check(text),
            "matrix_windows": windows,
        }
        for index, window in enumerate(windows):
            print(
                f"R28-MATRIX-WINDOW arm={arm} rep={index} launches={window['matrix_launches']} duration_ms={window['matrix_duration_ms']:.9f} wmma_launches={window['wmma_launches']}"
            )
    control_windows = arms["control"][2]
    candidate_windows = arms["instrumented"][2]
    ratios = []
    for left, right in zip(control_windows, candidate_windows):
        if left["matrix_duration_ms"] > 0 and right["matrix_duration_ms"] > 0:
            ratios.append(right["matrix_duration_ms"] / left["matrix_duration_ms"])
    matrix_ratio = statistics.median(ratios) if ratios else None
    matrix_pass = bool(ratios and all(0.97 <= ratio <= 1.03 for ratio in ratios))
    analysis["gates"]["matrix_window"] = {
        "pass": matrix_pass,
        "ratio": matrix_ratio,
        "ratios": ratios,
        "limit": 0.03,
    }
    print(
        f"R28-MATRIX-RATIO ratio={matrix_ratio} status={'PASS' if matrix_pass else 'FAIL'}"
    )
    pin_pass = all(analysis["arms"][arm]["output_pin_pass"] for arm in arms)
    layout_pass = all(analysis["arms"][arm]["layout_pass"] for arm in arms)
    analysis["gates"]["output_pins"] = {"pass": pin_pass}
    analysis["gates"]["layout"] = {"pass": layout_pass}
    launch_pass = bool(
        control_windows
        and candidate_windows
        and all(
            row["wmma_launches"] == 31 for row in control_windows + candidate_windows
        )
    )
    analysis["gates"]["launch_count"] = {"pass": launch_pass, "required_per_rep": 31}
    instrument_text = arms["instrumented"][1]
    clock_match = re.search(
        r"\[r28-instrument\].*zero_status=(\d+).*clock_status=(\d+).*clock_rate_khz=(\d+)",
        instrument_text,
    )
    clock_rate = int(clock_match.group(3)) if clock_match else 0
    phase_rows = []
    for line in instrument_text.splitlines():
        parsed = parse_phase_line(line)
        if parsed:
            phase_rows.append(parsed)
    workgroups_match = re.search(r"grid_workgroups=(\d+)", instrument_text)
    workgroups = int(workgroups_match.group(1)) if workgroups_match else 0
    launches_match = re.search(r"launches_per_rep=(\d+)", instrument_text)
    launches_per_rep = int(launches_match.group(1)) if launches_match else 0
    timed_reps = int(os_environ_reps(arms["instrumented"][0]))
    expected_rows = timed_reps * launches_per_rep * workgroups
    print(
        f"R28-COVERAGE-INPUT timed_reps={timed_reps} attention_layers={launches_per_rep} workgroups_per_launch={workgroups} expected_rows={expected_rows} formula=reps*attention_layers*workgroups_per_launch"
    )
    coverage_pass = expected_rows > 0 and coverage_check(len(phase_rows), expected_rows)
    span_pass = False
    phase_pass = False
    mean_ratio = None
    median_ratio = None
    min_ratio = None
    max_ratio = None
    mean_span_ratio = None
    median_span_ratio = None
    phase_ms_rows = []
    if (
        clock_rate > 0
        and clock_match
        and int(clock_match.group(1)) == 0
        and int(clock_match.group(2)) == 0
    ):
        for row in phase_rows:
            phase_ms = [value / clock_rate for value in row["phases_cycles"]]
            row["phases_ms"] = phase_ms
            row["sum_ms"] = sum(phase_ms)
            row["ratio"] = row["sum_ms"] / DENOMINATOR_MS
            if row["span_cycles"] is not None:
                row["span_ms"] = row["span_cycles"] / clock_rate
                row["span_ratio"] = row["sum_ms"] / row["span_ms"]
            else:
                row["span_ms"] = row["sum_ms"]
                row["span_ratio"] = row["ratio"]
            phase_ms_rows.append(row)
        if phase_ms_rows:
            mean_ratio = statistics.mean(row["ratio"] for row in phase_ms_rows)
            median_ratio = statistics.median(row["ratio"] for row in phase_ms_rows)
            min_ratio = min(row["ratio"] for row in phase_ms_rows)
            max_ratio = max(row["ratio"] for row in phase_ms_rows)
            mean_span_ratio = statistics.mean(
                row["span_ratio"] for row in phase_ms_rows
            )
            median_span_ratio = statistics.median(
                row["span_ratio"] for row in phase_ms_rows
            )
        span_pass = bool(
            phase_ms_rows
            and mean_span_ratio is not None
            and 0.85 <= mean_span_ratio <= 1.15
        )
        phase_pass = coverage_pass and span_pass
    analysis["gates"]["phase_partition"] = {
        "pass": phase_pass,
        "coverage_pass": coverage_pass,
        "span_pass": span_pass,
        "rows": len(phase_rows),
        "expected_rows": expected_rows,
        "clock_rate_khz": clock_rate,
        "launch_denominator_context_ms": DENOMINATOR_MS,
        "band": [0.85, 1.15],
        "mean_ratio": mean_ratio,
        "median_ratio": median_ratio,
        "min_ratio": min_ratio,
        "max_ratio": max_ratio,
        "mean_span_ratio": mean_span_ratio,
        "median_span_ratio": median_span_ratio,
        "workgroups": workgroups,
        "launches_per_rep": launches_per_rep,
        "aggregation": "mean across workgroups and timed launches; span is each row's own span",
    }
    analysis["phase_rows_summary"] = {
        "count": len(phase_ms_rows),
        "mean_ratio": mean_ratio,
        "median_ratio": median_ratio,
        "min_ratio": min_ratio,
        "max_ratio": max_ratio,
        "mean_span_ratio": mean_span_ratio,
        "median_span_ratio": median_span_ratio,
    }
    other_pass = all(
        analysis["gates"][name]["pass"]
        for name in ("matrix_window", "output_pins", "layout", "launch_count")
    )
    if not phase_pass:
        status = "INSTRUMENT_FINDING"
    elif not other_pass or planted != 0:
        status = "GATE_FAIL"
    else:
        status = "R28_COMPLETE"
    analysis["status"] = status
    target = None
    read = "NO_PARTITION_PUBLISHED"
    if phase_pass and phase_ms_rows:
        fractions = [
            statistics.median(
                row["phases_ms"][index] / row["span_ms"] for row in phase_ms_rows
            )
            for index in range(4)
        ]
        largest = max(range(4), key=lambda index: fractions[index])
        if fractions[largest] >= 0.60:
            target = PHASE_NAMES[largest]
            read = "SINGLE_PHASE_TARGET"
        elif max(fractions) < 0.40:
            target = "KERNEL_FORM_R22_INNER_LOOP"
            read = "SPREAD_ACROSS_LOOP"
        else:
            read = "NO_SINGLE_PHASE_TARGET"
        analysis["phase_fractions"] = dict(zip(PHASE_NAMES, fractions))
        analysis["campaign_target"] = target
        analysis["read"] = read
        analysis["class_ceiling_ms"] = CLASS_CEILING_MS
        if target in PHASE_NAMES:
            analysis["target_phase_class_price_ms"] = (
                statistics.median(
                    row["phases_ms"][PHASE_NAMES.index(target)] for row in phase_ms_rows
                )
                * launches_per_rep
            )
    else:
        analysis["campaign_target"] = None
        analysis["read"] = read
    attempt = 0
    attempt_env = root / "results" / "attempt.env"
    if attempt_env.exists():
        attempt = int(attempt_env.read_text().strip().split("=", 1)[1])
    analysis["attempt"] = attempt
    driver_env = root / "results" / "driver.env"
    if driver_env.exists():
        values = dict(
            line.split("=", 1)
            for line in driver_env.read_text().splitlines()
            if "=" in line
        )
        analysis["driver_elapsed_s"] = int(values.get("elapsed_s", "0"))
    (root / "results").mkdir(parents=True, exist_ok=True)
    (root / "results" / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R28 terminal",
        "",
        f"STATUS: {status}.",
        "",
        f"DRIVER_ELAPSED_S: {analysis.get('driver_elapsed_s', 'unavailable')}.",
        "",
        "FIELD_READ: R28PHASE named phase fields and span_cycles; unit=cycles; source=instrumented arm log.",
        f"PHASE_PARTITION: pass={phase_pass}; coverage_pass={coverage_pass}; span_pass={span_pass}; rows={len(phase_rows)}; expected={expected_rows}; mean_span_ratio={mean_span_ratio}; launch_context_ratio={mean_ratio}.",
        f"MATRIX_WINDOW: pass={matrix_pass}; ratio={matrix_ratio}.",
        f"OUTPUT_PINS: pass={pin_pass}. LAYOUT: pass={layout_pass}. LAUNCH_COUNT: pass={launch_pass}.",
        f"READ: {read}. CAMPAIGN_TARGET: {target}.",
        "",
    ]
    if phase_pass:
        for name, fraction in analysis.get("phase_fractions", {}).items():
            lines.append(f"- {name}: median_fraction={fraction:.9f}.")
        if "target_phase_class_price_ms" in analysis:
            lines.append(
                f"- target_phase_class_price_ms={analysis['target_phase_class_price_ms']:.9f}; class_ceiling_ms={CLASS_CEILING_MS:.9f}."
            )
    else:
        lines.append(
            "No partition is published. No third attempt is authorised without a named defect site."
        )
    lines += ["", "No speed sentence or anchor percentage is issued."]
    if status == "INSTRUMENT_FINDING" and attempt == 3:
        lines.append("IN_KERNEL_STAMP_ROUTE=BANKED_DEAD; NO_ATTEMPT_4.")
    (root / "terminal.md").write_text("\n".join(lines) + "\n")
    print(
        f"R28-TERMINAL status={status} phase_partition={phase_pass} matrix_window={matrix_pass} output_pins={pin_pass} layout={layout_pass} launch_count={launch_pass} read={read} target={target}"
    )
    return 0 if status == "R28_COMPLETE" else 2


def os_environ_reps(payload):
    return max(1, len(payload.get("reps", [])))


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        sys.exit(self_test())
    if len(sys.argv) != 2:
        raise SystemExit("usage: r28_phase_analyze.py OUT_DIR | --self-test")
    sys.exit(analyze(Path(sys.argv[1]).resolve()))
