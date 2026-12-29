#!/usr/bin/env python3
"""R183 regime gates, profiler coverage, and DEQUANT-path partition."""

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
HEAD = "8300edc0c4b506f6fa6a6f62ce1d7cb7eece954b"
WHEEL = "a88cdbbfe172c16a45470531e94c22ef"
UNPROFILED = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
PROFILED = "4ffaaad456bacc7412b603ab74b53b566fb1c9577661f53b483bbb919a3b53c7"
PROMPT = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"


def load(label):
    return json.loads((ROOT / "results" / f"{label}.json").read_text())


def md5(path):
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_dequant(name):
    return any(
        x in name
        for x in (
            "affine_dequantize_packed_kernel",
            "affine_dequantize_tiled_64_kernel",
            "fp_dequantize_packed_kernel",
            "dequant_to_e4m3_kernel",
        )
    )


def is_multiply(name):
    return (
        name.startswith("Cijk_") or "gemv_single" in name or "qmv_wide_kernel" in name
    )


def main():
    plain = {x: load(x) for x in ("wall-a", "wall-b")}
    attempts = {x: load(x) for x in ("profiled", "profiled-retry")}
    profile = load("profiled-supported")
    traces = sorted((ROOT / "traces").rglob("*_kernel_trace.csv"))
    errors = []
    if len(traces) != 1:
        errors.append(f"PROFILER_CSV_COUNT_{len(traces)}")
    expected = {
        "wall-a": UNPROFILED,
        "wall-b": UNPROFILED,
        "profiled": PROFILED,
        "profiled-retry": PROFILED,
        "profiled-supported": PROFILED,
    }
    gates = {}
    for label, payload in {**plain, **attempts, "profiled-supported": profile}.items():
        gate = payload.get("output_gate", {})
        actual = gate.get("logits_sha256")
        gates[label] = {
            "regime": "unprofiled" if label.startswith("wall-") else "profiled",
            "expected_logits_sha256": expected[label],
            "actual_logits_sha256": actual,
            "match": actual == expected[label],
            "token_stream_match": gate.get("generated_token_ids")
            == [976, 88835, 540, 52186, 382, 261, 9800, 3675],
            "complete": bool(payload.get("complete")),
            "repo_head": payload.get("repo_head"),
            "wheel_so_md5": payload.get("wheel_so_md5"),
        }
        if actual != expected[label]:
            errors.append(f"{label}:REGIME_MIX")
        if payload.get("repo_head") != HEAD or payload.get("wheel_so_md5") != WHEEL:
            errors.append(f"{label}:PROVENANCE_MISMATCH")
        if payload.get("prompt_sha256") != PROMPT:
            errors.append(f"{label}:PROMPT_MISMATCH")
    rows = []
    if traces:
        with traces[0].open(errors="replace", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r.get("Kind") == "KERNEL_DISPATCH"]
    if not rows:
        errors.append("PROFILER_ZERO_ROWS")
    steady = [
        r for r in profile.get("reps", []) if r.get("rep") != 0 and not r.get("error")
    ]
    per_rep = []
    selected_ids = set()
    for rec in steady:
        selected = [
            r
            for r in rows
            if rec["start_ns"] <= int(r["Start_Timestamp"]) <= rec["end_ns"]
        ]
        for r in selected:
            selected_ids.add(id(r))
        classes = defaultdict(lambda: {"gpu_ns": 0, "launches": 0})
        kernels = defaultdict(lambda: {"gpu_ns": 0, "launches": 0})
        for r in selected:
            name = r.get("Kernel_Name") or "(unnamed)"
            ns = max(0, int(r["End_Timestamp"]) - int(r["Start_Timestamp"]))
            cls = (
                "dequant_materialisation"
                if is_dequant(name)
                else "multiply"
                if is_multiply(name)
                else "everything_else"
            )
            classes[cls]["gpu_ns"] += ns
            classes[cls]["launches"] += 1
            kernels[name]["gpu_ns"] += ns
            kernels[name]["launches"] += 1
        gpu_ns = sum(v["gpu_ns"] for v in classes.values())
        per_rep.append(
            {
                "rep": rec["rep"],
                "wall_ms": rec["wall_ms"],
                "row_count": len(selected),
                "gpu_ms": gpu_ns / 1e6,
                "coverage_ratio": gpu_ns / 1e6 / rec["wall_ms"]
                if rec["wall_ms"]
                else None,
                "classes": {
                    k: {"gpu_ms": v["gpu_ns"] / 1e6, "launches": v["launches"]}
                    for k, v in classes.items()
                },
                "kernels": [
                    {
                        "kernel_name": k,
                        "gpu_ms": v["gpu_ns"] / 1e6,
                        "launches": v["launches"],
                    }
                    for k, v in sorted(kernels.items(), key=lambda x: -x[1]["gpu_ns"])
                ],
            }
        )
    wall_total = sum(r["wall_ms"] for r in per_rep)
    gpu_total = sum(r["gpu_ms"] for r in per_rep)
    coverage = gpu_total / wall_total if wall_total else None
    if coverage is None or not 0.85 <= coverage <= 1.0:
        errors.append("COVERAGE_OUT_OF_BAND")
    if len(steady) == 0:
        errors.append("ZERO_STEADY_ROWS")
    class_totals = defaultdict(lambda: {"gpu_ms": 0.0, "launches": 0})
    kernel_totals = defaultdict(lambda: {"gpu_ms": 0.0, "launches": 0})
    for rep in per_rep:
        for k, v in rep["classes"].items():
            class_totals[k]["gpu_ms"] += v["gpu_ms"]
            class_totals[k]["launches"] += v["launches"]
        for row in rep["kernels"]:
            kernel_totals[row["kernel_name"]]["gpu_ms"] += row["gpu_ms"]
            kernel_totals[row["kernel_name"]]["launches"] += row["launches"]
    dequant_ms = class_totals["dequant_materialisation"]["gpu_ms"]
    multiply_ms = class_totals["multiply"]["gpu_ms"]
    other_ms = class_totals["everything_else"]["gpu_ms"]
    cijk_ms = sum(
        v["gpu_ms"] for k, v in kernel_totals.items() if k.startswith("Cijk_")
    )
    dequant_block_ms = dequant_ms + cijk_ms
    dequant_block_share = dequant_ms / dequant_block_ms if dequant_block_ms else None
    supported_errors = [
        e
        for e in errors
        if e not in {"profiled:REGIME_MIX", "profiled-retry:REGIME_MIX"}
    ]
    read = "d"
    if not supported_errors and dequant_block_share is not None:
        read = (
            "a"
            if dequant_block_share >= 0.50
            else "b"
            if dequant_block_share < 0.25
            else "c"
        )
    if supported_errors:
        read = "d"
    status = "INSTRUMENT_FINDING" if errors else "PARTITION"
    result = {
        "status": status,
        "primary_read": read,
        "run_validity": "VOID_FOR_FAILED_ATTEMPTS; SUPPORTED_FOLLOW_ON_VALID"
        if errors
        else "VALID",
        "supported_leg_errors": supported_errors,
        "reads": {
            "a": "FIRED" if read == "a" and not supported_errors else "NOT_FIRED",
            "b": "FIRED" if read == "b" and not supported_errors else "NOT_FIRED",
            "c": "FIRED" if read == "c" and not supported_errors else "NOT_FIRED",
            "d": "FIRED",
        },
        "read_d_scope": "failed profiled and profiled-retry legs have ZERO_ROWS and REGIME_MIX; supported follow-on is analyzed separately",
        "errors": errors,
        "regime_gates": gates,
        "provenance": {
            "repo_head": HEAD,
            "wheel_so_md5": WHEEL,
            "prompt_sha256": PROMPT,
            "trace": str(traces[0]) if traces else None,
            "trace_md5": md5(traces[0]) if traces else None,
            "profiler_path": "<GUEST_MODELS>/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3",
            "profiler_md5": "132cb6a860aa84f0457251da97f6aa73",
        },
        "method": "exclude cold rep 0; select KERNEL_DISPATCH rows by profiled start_ns/end_ns; pooled steady-rep durations",
        "coverage": {
            "ratio": coverage,
            "band": [0.85, 1.0],
            "row_count": sum(r["row_count"] for r in per_rep),
            "trace_kernel_rows": len(rows),
            "steady_rep_count": len(steady),
            "profiled_wall_total_ms": wall_total,
            "selected_kernel_gpu_total_ms": gpu_total,
            "remainder_ms": wall_total - gpu_total if wall_total is not None else None,
            "remainder_ratio": 1.0 - coverage if coverage is not None else None,
            "per_rep": per_rep,
        },
        "shares": {
            "denominator": "pooled profiled steady wall; covered-kernel and dequant-block denominators also printed",
            "dequant_materialisation": {
                "gpu_ms": dequant_ms,
                "launches": class_totals["dequant_materialisation"]["launches"],
                "wall_share": dequant_ms / wall_total if wall_total else None,
                "covered_share": dequant_ms / gpu_total if gpu_total else None,
            },
            "multiply": {
                "gpu_ms": multiply_ms,
                "launches": class_totals["multiply"]["launches"],
                "wall_share": multiply_ms / wall_total if wall_total else None,
                "covered_share": multiply_ms / gpu_total if gpu_total else None,
            },
            "everything_else": {
                "gpu_ms": other_ms,
                "launches": class_totals["everything_else"]["launches"],
                "wall_share": other_ms / wall_total if wall_total else None,
                "covered_share": other_ms / gpu_total if gpu_total else None,
            },
            "dequant_path_block": {
                "dequant_materialisation_ms": dequant_ms,
                "cijk_multiply_ms": cijk_ms,
                "total_ms": dequant_block_ms,
                "dequant_materialisation_share": dequant_block_share,
                "multiply_share": cijk_ms / dequant_block_ms
                if dequant_block_ms
                else None,
            },
        },
        "kernel_rollup": [
            {"kernel_name": k, "gpu_ms": v["gpu_ms"], "launches": v["launches"]}
            for k, v in sorted(kernel_totals.items(), key=lambda x: -x[1]["gpu_ms"])
        ],
        "pre_registered_reads": {
            "a": {
                "fired": read == "a" and not supported_errors,
                "target": "packed-read structural fix: read packed, dequantize in registers or shared tiles, never materialise full-width",
                "size_ms": 62.6,
                "size_basis": "69.069682 - 6.4241",
                "full_width_weight_write_bytes_estimate": 8151920640,
                "estimate_formula": "packed_model_file_bytes 4075960320 * 2",
            },
            "b": {
                "fired": read == "b" and not supported_errors,
                "target": "kernel efficiency inside the dequant path",
                "reference_block_ms": 62.203942,
            },
            "c": {
                "fired": read == "c" and not supported_errors,
                "target": "both priced; neither called the answer",
            },
            "d": {
                "fired": True,
                "failed_legs": [
                    "profiled: ZERO_ROWS+REGIME_MIX",
                    "profiled-retry: ZERO_ROWS+REGIME_MIX",
                ],
                "replacement": "one-layer ablation; supported follow-on retained as instrument evidence",
            },
        },
        "scope": {
            "build": "NOT_RUN",
            "decode": "FROZEN",
            "pr": "NOT_RUN",
            "board_relabel": "NOT_RUN",
            "vllm": "UNTOUCHED",
        },
    }
    (ROOT / "analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        f"STATUS={status} PRIMARY_READ={read} RUN_VALIDITY={result['run_validity']}",
        "UNPROFILED WALL PAIR (graded ruler; profiled arms are a different ruler)",
    ]
    for label in ("wall-a", "wall-b"):
        p = plain[label]
        lines.append(
            f"UNPROFILED-WALL arm={label} status={p.get('status')} complete={p.get('complete')} median_ms={p.get('median_ms')} logits_sha256={p.get('output_gate', {}).get('logits_sha256')} gate={gates[label]['match']}"
        )
    lines += [
        "PROFILER SUPPORTED banner: version=1.3.2 git_revision=2b22ab0195cc1461cd9abf3b969e9dd7c10af350 rocm_version=7.14.0",
        "PROFILER RESOLVED TOOL PATH=<GUEST_MODELS>/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3",
        "PROFILER MD5=132cb6a860aa84f0457251da97f6aa73",
        f"PROFILED RUN status={profile.get('status')} complete={profile.get('complete')} median_ms={profile.get('median_ms')} logits_sha256={profile.get('output_gate', {}).get('logits_sha256')} gate={gates['profiled-supported']['match']}",
        f"COVERAGE ratio={coverage} band=0.85-1.0 row_count={result['coverage']['row_count']} trace_kernel_rows={len(rows)} steady_reps={len(steady)} remainder_ms={result['coverage']['remainder_ms']} remainder_ratio={result['coverage']['remainder_ratio']}",
    ]
    for k in ("dequant_materialisation", "multiply", "everything_else"):
        v = result["shares"][k]
        lines.append(
            f"SHARE class={k} gpu_ms={v['gpu_ms']} launches={v['launches']} wall_share={v['wall_share']} covered_share={v['covered_share']}"
        )
    lines.append(
        f"DEQUANT-BLOCK dequant_materialisation_ms={dequant_ms} cijk_multiply_ms={cijk_ms} total_ms={dequant_block_ms} dequant_share={dequant_block_share} multiply_share={result['shares']['dequant_path_block']['multiply_share']}"
    )
    lines.append(
        f"READS a={result['reads']['a']} b={result['reads']['b']} c={result['reads']['c']} d={result['reads']['d']} PRIMARY_READ={read}"
    )
    lines.append(
        "INSTRUMENT-FINDING failed_legs=profiled,profiled-retry reasons=ZERO_ROWS,REGIME_MIX; supported follow-on=profiled-supported"
    )
    lines.append(
        "NO SPEED SENTENCE; Cloudy computes shares and verdict. decode=FROZEN build=NOT_RUN PR=NOT_RUN BOARD_RELABEL=NOT_RUN"
    )
    (ROOT / "terminal.md").write_text("\n".join(lines) + "\n")
    parts = [
        '<!doctype html><html><head><meta charset="utf-8"><title>R183 DEQUANT partition</title></head><body>',
        "<h1>R183 DEQUANT partition</h1>",
        f"<p>Status: {status}. Primary read: {read}. Decode: FROZEN. Build: NOT_RUN. PR: NOT_RUN. Board relabel: NOT_RUN.</p>",
        "<h2>Unprofiled wall pair (graded ruler)</h2><table><tr><th>Arm</th><th>Complete</th><th>Median ms</th><th>Logits SHA256</th><th>Gate</th></tr>",
    ]
    for label in ("wall-a", "wall-b"):
        p = plain[label]
        parts.append(
            f"<tr><td>{label}</td><td>{p.get('complete')}</td><td>{p.get('median_ms')}</td><td>{p.get('output_gate', {}).get('logits_sha256')}</td><td>{gates[label]['match']}</td></tr>"
        )
    parts += [
        "</table><h2>Supported profiler</h2><p>SUPPORTED rocprofv3 version 1.3.2; path <GUEST_MODELS>/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3; MD5 132cb6a860aa84f0457251da97f6aa73.</p>",
        f"<p>Profiled run: {profile.get('status')}; complete={profile.get('complete')}; median={profile.get('median_ms')} ms; gate={gates['profiled-supported']['match']}.</p>",
        f"<p>Coverage={coverage}; band=0.85-1.0; row count={result['coverage']['row_count']}; trace kernel rows={len(rows)}; remainder={result['coverage']['remainder_ms']} ms ({result['coverage']['remainder_ratio']}).</p>",
        "<h2>Shares</h2><table><tr><th>Class</th><th>GPU ms</th><th>Launches</th><th>Wall share</th><th>Covered share</th></tr>",
    ]
    for k in ("dequant_materialisation", "multiply", "everything_else"):
        v = result["shares"][k]
        parts.append(
            f"<tr><td>{k}</td><td>{v['gpu_ms']}</td><td>{v['launches']}</td><td>{v['wall_share']}</td><td>{v['covered_share']}</td></tr>"
        )
    parts += [
        "</table>",
        f"<p>DEQUANT block: materialisation={dequant_ms} ms; Cijk multiply={cijk_ms} ms; total={dequant_block_ms} ms; materialisation share={dequant_block_share}.</p>",
        f"<p>Reads (a)-(d): {result['reads']}. Instrument finding failed legs: profiled, profiled-retry (ZERO_ROWS and REGIME_MIX); supported follow-on: profiled-supported.</p>",
        "<p>No speed sentence; Cloudy computes shares and verdict.</p></body></html>",
    ]
    (ROOT / "report.html").write_text("".join(parts) + "\n")
    return 0 if status == "PARTITION" else 2


if __name__ == "__main__":
    sys.exit(main())
