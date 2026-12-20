#!/usr/bin/env python3
"""Build the R101 zero-card host-tail paper from banked artifacts."""

import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
R99 = ROOT / "evidence/p13-1218/r99-matrix-clean-basis/r99-analysis.json"
R87 = ROOT / "evidence/p13-1218/r87-attempt1"
FIX_WALL_MS = 154.780886
REFERENCE_FROZEN_PIN_MS = 101.7785
REFERENCE_SESSION_WALL_MS = 92.3


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_wall_differences(leg):
    if leg == "fix":
        unprofiled = R87 / "raw/fix-unprofiled/phi4-mini-unprofiled.json"
        profiled = R87 / "raw/fix-profiled/phi4-mini-unprofiled.json"
        key = "rep"
    else:
        unprofiled = R87 / "raw/reference-unprofiled.json"
        profiled = R87 / "raw/reference-profiled.json"
        key = "index"

    def rows(path):
        payload = load(path)
        result = {}
        for row in payload.get("reps", payload.get("records", [])):
            if leg == "fix" and (row.get("cold") or row.get("error")):
                continue
            if leg == "reference" and (row.get("warmup") or row.get("prompt_n") != 978):
                continue
            result[row[key]] = row.get("wall_ms", row.get("http_wall_ms"))
        return result

    left, right = rows(unprofiled), rows(profiled)
    return [right[index] - left[index] for index in sorted(left.keys() & right.keys())]


def main():
    r99 = load(R99)
    classes = r99["classes"]
    busy = {
        leg: sum(row["gpu_ms_per_pass"] for row in classes[leg].values())
        for leg in ("fix", "reference")
    }
    fix_outside = FIX_WALL_MS - busy["fix"]
    reference_outside = {
        "frozen_pin": REFERENCE_FROZEN_PIN_MS - busy["reference"],
        "session_92_3": REFERENCE_SESSION_WALL_MS - busy["reference"],
    }
    host_gap = {name: fix_outside - value for name, value in reference_outside.items()}
    attention_delta = (
        classes["fix"]["attention_parked"]["gpu_ms_per_pass"]
        - classes["reference"]["attention_parked"]["gpu_ms_per_pass"]
    )
    decomposition = {
        "attention": attention_delta,
        "matrix": next(
            row["fix_minus_reference_ms_per_pass"]
            for row in r99["class_pairs"]
            if row["class"] == "matrix"
        ),
        "copies_staging": next(
            row["fix_minus_reference_ms_per_pass"]
            for row in r99["class_pairs"]
            if row["class"] == "copies_staging"
        ),
        "normalisation_rope_small": next(
            row["fix_minus_reference_ms_per_pass"]
            for row in r99["class_pairs"]
            if row["class"] == "normalisation_rope_small"
        ),
        "weight_unpack_dequant": next(
            row["fix_minus_reference_ms_per_pass"]
            for row in r99["class_pairs"]
            if row["class"] == "weight_unpack_dequant"
        ),
    }
    profiler = {}
    for leg in ("fix", "reference"):
        values = paired_wall_differences(leg)
        profiler[leg] = {
            "paired_wall_difference_ms": values,
            "median_ms": statistics.median(values),
            "min_ms": min(values),
            "max_ms": max(values),
            "interpretation": "Observed profiled-minus-unprofiled wall difference, not a profiler-only cost.",
        }
    first_line = (
        "R101 HOST TAIL: the unpriced host/between-kernel gap is "
        f"{host_gap['frozen_pin']:.6f} to {host_gap['session_92_3']:.6f} ms/pass, "
        "depending on whether REFERENCE is paired with the frozen pin or the 92.3 ms session wall; no single host cost is claimed."
    )
    components = [
        {
            "component": "identity/output-gate work",
            "timed_region": "Outside per-rep wall and outside the clean nine-pass trace windows.",
            "printed_cost_ms": None,
            "cost_status": "UNPRICED",
            "evidence": "evidence/p13-1218/r87-attempt1/r70_probe.py output_gate block; R.identity_run(..., 8) and the extra model call occur after timed reps.",
        },
        {
            "component": "token derivation",
            "timed_region": "Inside the per-rep wall through R.identity_run/generate_step.",
            "printed_cost_ms": None,
            "cost_status": "UNPRICED; included in the residual, not separately timed.",
            "evidence": "harness/run.py identity_run; banked per-rep wall records contain no host-phase timer.",
        },
        {
            "component": "first-decode enqueue and sync",
            "timed_region": "Inside the per-rep wall; decode kernel rows are after the clean prefill boundary and are excluded from R99 busy time.",
            "printed_cost_ms": None,
            "cost_status": "UNPRICED; host enqueue/sync has no separate printed duration.",
            "evidence": "harness/run.py identity_run and the R87 trace boundary rule.",
        },
        {
            "component": "allocator and cache bookkeeping",
            "timed_region": "Inside the per-rep wall because snapshot() and counter reads precede end_ns.",
            "printed_cost_ms": None,
            "cost_status": "UNPRICED; counters and byte fields are printed, durations are not.",
            "evidence": "evidence/p13-1218/r87-attempt1/r70_probe.py snapshot and per-rep record fields.",
        },
        {
            "component": "profiler cost",
            "timed_region": "Profiled legs only; unprofiled wall remains the gate basis.",
            "printed_cost_ms": profiler,
            "cost_status": "OBSERVED_WALL_DIFFERENCE_NOT_PROFILER_ONLY",
            "evidence": "R87 raw unprofiled/profiled wall pairs; R94 results explicitly mark wall_pair=PROFILED_DIRECTIONAL_ONLY.",
        },
    ]
    payload = {
        "status": "R101_ZERO_CARD_HOST_TAIL_PAPER",
        "first_line": first_line,
        "basis": {
            "fix_wall_ms": FIX_WALL_MS,
            "reference_frozen_pin_ms": REFERENCE_FROZEN_PIN_MS,
            "reference_session_wall_ms": REFERENCE_SESSION_WALL_MS,
            "fix_busy_ms_per_pass": busy["fix"],
            "reference_busy_ms_per_pass": busy["reference"],
            "fix_outside_kernel_ms_per_pass": fix_outside,
            "reference_outside_kernel_ms_per_pass": reference_outside,
            "host_between_kernel_gap_ms_per_pass": host_gap,
            "source_r99": str(R99.relative_to(ROOT)),
            "source_r99_sha256": sha(R99),
        },
        "decomposition_ms_per_pass": decomposition,
        "decomposition_sum_ms_per_pass": sum(decomposition.values()),
        "busy_gap_ms_per_pass": busy["fix"] - busy["reference"],
        "components": components,
        "one_measurement": {
            "card_minutes_max": 2,
            "design": "One unprofiled one-rep phase-timer control on the unchanged wheel, with the same prompt and no profiler. Time token derivation, first-decode enqueue/sync, allocator/cache snapshots, and output-gate work separately; print phase milliseconds and total wall.",
            "purpose": "Price the remaining host/between-kernel residual without changing model, weights, answer key, or the clean kernel basis.",
            "executed": False,
        },
        "checks": {
            "zero_card": True,
            "no_hardware_framing": True,
            "clean_basis_or_nothing": True,
            "output_gate_outside_timed_reps": True,
            "profiler_not_in_unprofiled_wall": True,
        },
    }
    (OUT / "r101-analysis.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R101 zero-card host-tail paper",
        "",
        first_line,
        "",
        f"BASIS: FIX wall={FIX_WALL_MS:.6f} ms minus clean busy={busy['fix']:.6f} ms/pass gives outside-kernel time={fix_outside:.6f} ms/pass. REFERENCE busy={busy['reference']:.6f} ms/pass gives outside-kernel time={reference_outside['frozen_pin']:.6f} ms/pass against the frozen pin and {reference_outside['session_92_3']:.6f} ms/pass against the 92.3 ms session wall. This is host/between-kernel accounting, not a hardware claim.",
        "",
        "DECOMPOSITION: busy gap=37.274367 ms/pass = attention +33.413139, matrix +6.778625, copies/staging +5.714318, offset by normalisation/rope/small -5.773204 and weight unpack/dequant -2.858511. The two winning classes are retained; no class is hidden.",
        "",
        "COMPONENTS:",
    ]
    for component in components:
        lines.append(
            f"- {component['component']}: cost_status={component['cost_status']}; timed_region={component['timed_region']} evidence={component['evidence']}."
        )
    lines.extend(
        [
            "",
            f"PROFILER PROXY: FIX paired wall-difference median={profiler['fix']['median_ms']:.6f} ms, range={profiler['fix']['min_ms']:.6f} to {profiler['fix']['max_ms']:.6f} ms; REFERENCE median={profiler['reference']['median_ms']:.6f} ms. These are observed wall differences, not profiler-only costs, and do not enter the unprofiled host-tail residual.",
            "",
            "ONE MEASUREMENT: budget at most 2 card minutes. Run one unprofiled one-rep phase-timer control on the unchanged wheel with the same prompt and no profiler. Time token derivation, first-decode enqueue/sync, allocator/cache snapshots, and output-gate work separately; print phase milliseconds and total wall. This prices the remaining residual without changing model, weights, answer key, or the clean kernel basis.",
            "",
            "STATUS: zero card; no build, decode, answer-key, anchor, vLLM, PR merge, or hardware claim. R100 remains a separate ordered build and paired run.",
            "",
        ]
    )
    (OUT / "terminal.md").write_text("\n".join(lines))
    print(
        json.dumps(
            {"status": payload["status"], "first_line": first_line}, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
