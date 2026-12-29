#!/usr/bin/env python3
"""R173 reference prefill partition with Cloudy's non-negotiable gates."""

import csv
import hashlib
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

FAMILIES = (
    "tensile_gemm",
    "mlx_quantised_path",
    "dense_matvec",
    "attention",
    "staging",
    "other",
)
EXPECTED_TOK_S = 9609.1
TOLERANCE = 0.05
COVERAGE_BAND = (0.85, 1.0)
EXPECTED_PROMPT_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"


def md5(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_env(path):
    result = {}
    if not path.exists():
        return result
    for line in path.read_text(errors="replace").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key] = value
    return result


def median(values):
    return statistics.median(values) if values else None


def family_for(name):
    lowered = name.lower()
    # Reference aliases are explicit. R170's MLX names remain supported.
    if "gemv_single" in lowered or "mul_mat_vec" in lowered:
        return "dense_matvec"
    if name.startswith("Cijk_"):
        return "tensile_gemm"
    if any(
        token in lowered
        for token in (
            "qmv_wide_kernel",
            "affine_dequantize_packed_kernel",
            "mul_mat_q",
            "qmm",
        )
    ):
        return "mlx_quantised_path"
    if "mul_mat" in lowered or "gemm" in lowered:
        return "tensile_gemm"
    if any(token in lowered for token in ("sdpa", "attention", "flash", "logsumexp")):
        return "attention"
    if any(
        token in lowered
        for token in (
            "dequant",
            "copy_",
            "copybuffer",
            "fillbuffer",
            "slice_",
            "gather_",
            "staging",
            "quantize",
            "quantise",
        )
    ):
        return "staging"
    return "other"


def grid_shape(row):
    return "x".join(str(row.get("Grid_Size_" + axis, "1") or "1") for axis in "XYZ")


def trace_rows(path):
    with path.open(errors="replace", newline="") as handle:
        return [
            row
            for row in csv.DictReader(handle)
            if row.get("Kind") == "KERNEL_DISPATCH"
        ]


def duration_ms(row):
    return max(0, int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6


def empty_families():
    return {name: [0, 0.0] for name in FAMILIES}


def analyze_reference(root):
    errors = []
    raw_path = root / "raw" / "reference-profiled-a.json"
    payload = json.loads(raw_path.read_text())
    records = [
        row
        for row in payload.get("records", [])
        if not row.get("warmup") and row.get("prompt_n") == 978
    ]
    if len(records) != 9:
        errors.append(f"STEADY_RECORD_COUNT={len(records)}")
    prompt_sha = payload.get("prompt_sha256")
    if prompt_sha != EXPECTED_PROMPT_SHA:
        errors.append("PROMPT_SHA_MISMATCH")

    paths = sorted((root / "traces" / "profiled-a").rglob("*_kernel_trace.csv"))
    rows = []
    if len(paths) == 1:
        rows = trace_rows(paths[0])
    if not rows:
        errors.append("PROFILER_ZERO_ROWS")
    if len(paths) != 1:
        errors.append(f"PROFILER_TRACE_CSV_COUNT_{len(paths)}")

    provenance = read_env(root / "provenance.env")
    version_log = root / "logs" / "profiler-version.log"
    server_log = root / "logs" / "reference-profiled-a-server.log"
    version_text = (
        version_log.read_text(errors="replace") if version_log.exists() else ""
    )
    server_text = server_log.read_text(errors="replace") if server_log.exists() else ""
    unsupported = bool(
        re.search(
            r"unsupported[- ]device", version_text + "\n" + server_text, re.IGNORECASE
        )
    )
    support_banner = "version:" in version_text and "HSA version" in server_text
    if unsupported:
        errors.append("PROFILER_UNSUPPORTED_DEVICE")
    if not support_banner:
        errors.append("PROFILER_SUPPORT_BANNER_MISSING")

    anchor_path = root / "results" / "anchor-form.json"
    if not anchor_path.exists():
        anchor_path = root / "raw" / "anchor-form" / "result.json"
    anchor = json.loads(anchor_path.read_text()) if anchor_path.exists() else {}
    anchor_tok_s = anchor.get("tok_s")
    anchor_ok = (
        anchor.get("status") == "PASS"
        and anchor.get("prompt_n") == 978
        and isinstance(anchor_tok_s, (int, float))
        and abs(anchor_tok_s / EXPECTED_TOK_S - 1.0) <= TOLERANCE
    )
    if not anchor_ok:
        errors.append("ANCHOR_SANITY_FAIL")

    per_rep = []
    pooled = empty_families()
    kernel_series = defaultdict(list)
    if rows:
        for record in records:
            selected = [
                row
                for row in rows
                if record["start_ns"] <= int(row["Start_Timestamp"]) <= record["end_ns"]
            ]
            if not selected:
                errors.append(f"REP_{record.get('index')}_ZERO_ROWS")
                continue
            families = empty_families()
            kernels = defaultdict(lambda: [0, 0.0])
            for row in selected:
                name = row.get("Kernel_Name") or "(unnamed)"
                ms = duration_ms(row)
                family = family_for(name)
                families[family][0] += 1
                families[family][1] += ms
                key = (family, name, grid_shape(row))
                kernels[key][0] += 1
                kernels[key][1] += ms
            wall = float(record["http_wall_ms"])
            gpu_total = sum(value[1] for value in families.values())
            coverage = gpu_total / wall if wall else None
            per_rep.append(
                {
                    "rep": record.get("index"),
                    "wall_ms": wall,
                    "prompt_ms": float(record["prompt_ms"]),
                    "gpu_ms": gpu_total,
                    "coverage_ratio": coverage,
                    "families": families,
                    "kernel_rows": [
                        {
                            "family": key[0],
                            "kernel_name": key[1],
                            "grid_shape": key[2],
                            "launches": value[0],
                            "gpu_ms": value[1],
                        }
                        for key, value in sorted(kernels.items())
                    ],
                }
            )
            for family, value in families.items():
                pooled[family][0] += value[0]
                pooled[family][1] += value[1]
            for key, value in kernels.items():
                kernel_series[key].append(value)

    if not per_rep:
        errors.append("NO_SELECTED_RECORDS")
    coverage_values = [
        row["coverage_ratio"] for row in per_rep if row["coverage_ratio"] is not None
    ]
    profile_total = sum(row["wall_ms"] for row in per_rep)
    gpu_total = sum(row["gpu_ms"] for row in per_rep)
    pooled_coverage = gpu_total / profile_total if profile_total else None
    if (
        pooled_coverage is None
        or not COVERAGE_BAND[0] <= pooled_coverage <= COVERAGE_BAND[1]
    ):
        errors.append("COVERAGE_OUT_OF_BAND")
    if any(
        value is None or not COVERAGE_BAND[0] <= value <= COVERAGE_BAND[1]
        for value in coverage_values
    ):
        errors.append("PER_REP_COVERAGE_OUT_OF_BAND")

    total_pooled_ms = sum(value[1] for value in pooled.values())
    pooled_shares = {
        family: (pooled[family][1] / total_pooled_ms if total_pooled_ms else None)
        for family in FAMILIES
    }
    family_rollup = []
    for family in FAMILIES:
        values = [row["families"][family] for row in per_rep]
        family_rollup.append(
            {
                "family": family,
                "median_launches_per_steady_pass": median(
                    [value[0] for value in values]
                ),
                "median_gpu_ms_per_steady_pass": median([value[1] for value in values]),
                "pooled_launches": pooled[family][0],
                "pooled_gpu_ms": pooled[family][1],
                "pooled_share": pooled_shares[family],
                "independent_medians_label": "independent medians, do not sum to 100 percent",
            }
        )

    kernel_rollup = []
    for (family, name, grid), values in sorted(kernel_series.items()):
        kernel_rollup.append(
            {
                "family": family,
                "kernel_name": name,
                "grid_shape": grid,
                "median_launches_per_steady_pass": median(
                    [value[0] for value in values]
                ),
                "median_gpu_ms_per_steady_pass": median([value[1] for value in values]),
                "pooled_launches": sum(value[0] for value in values),
                "pooled_gpu_ms": sum(value[1] for value in values),
            }
        )

    ours_path = root / "scripts" / "ours-family-summary.json"
    ours = (
        json.loads(ours_path.read_text())
        if ours_path.exists()
        else {"family_summary": []}
    )
    ours_rows = {row["family"]: row for row in ours.get("family_summary", [])}
    ours_total_ms = sum(
        float(row.get("total_gpu_ms", 0.0)) for row in ours_rows.values()
    )
    ours_shares = {
        family: (
            float(ours_rows[family].get("total_gpu_ms", 0.0)) / ours_total_ms
            if ours_total_ms and family in ours_rows
            else None
        )
        for family in FAMILIES
    }
    if not ours_rows:
        errors.append("OURS_FAMILY_SUMMARY_MISSING")

    comparison = []
    above = []
    for row in family_rollup:
        family = row["family"]
        reference_share = row["pooled_share"]
        ours_share = ours_shares.get(family)
        ratio = (
            reference_share / ours_share
            if reference_share is not None and ours_share
            else None
        )
        ours_row = ours_rows.get(family, {})
        different_fields = []
        if ratio is not None and ratio > 1.0:
            above.append(family)
            different_fields = [
                "family_share",
                "kernel_ms_per_pass",
                "launches_per_pass",
                "wall_ms_per_pass",
                "coverage_ratio",
                "kernel_name",
                "grid_shape",
            ]
        comparison.append(
            {
                "family": family,
                "reference_pooled_share": reference_share,
                "ours_pooled_share": ours_share,
                "share_ratio": ratio,
                "above_100_percent_of_ours": bool(ratio is not None and ratio > 1.0),
                "reference_median_gpu_ms": row["median_gpu_ms_per_steady_pass"],
                "ours_median_gpu_ms": ours_row.get("gpu_ms_per_steady_pass_median"),
                "reference_pooled_launches": row["pooled_launches"],
                "ours_pooled_launches": ours_row.get("total_launches"),
                "different_fields": different_fields,
            }
        )

    attention_ratio = next(
        (row["share_ratio"] for row in comparison if row["family"] == "attention"), None
    )
    near = attention_ratio is not None and 0.75 <= attention_ratio <= 1.25
    far_below = attention_ratio is not None and attention_ratio < 0.75
    reads = {
        "read_a": {
            "name": "reference attention share at or near ours",
            "status": "FIRED" if near else "NOT_FIRED",
            "attention_share_ratio": attention_ratio,
            "near_rule": "0.75 <= reference_share / ours_share <= 1.25",
            "interpretation": (
                "matrix route and packed 4-bit path are the target"
                if near
                else "not selected"
            ),
        },
        "read_b": {
            "name": "reference attention far below ours",
            "status": "FIRED" if far_below else "NOT_FIRED",
            "attention_share_ratio": attention_ratio,
            "far_below_rule": "reference_share / ours_share < 0.75",
            "interpretation": (
                "attention gets the first structural candidate"
                if far_below
                else "not selected"
            ),
        },
        "read_c": {
            "name": "any reference family share above 100 percent of ours",
            "status": "FIRED" if above else "NOT_FIRED",
            "families": above,
            "different_fields": {
                family: next(
                    row["different_fields"]
                    for row in comparison
                    if row["family"] == family
                )
                for family in above
            },
            "interpretation": (
                "instrument finding; no win claim" if above else "no above-ours family"
            ),
        },
    }
    instrument_finding = bool(above)
    status = (
        "PARTITION" if not errors and not instrument_finding else "INSTRUMENT_FINDING"
    )
    result = {
        "status": status,
        "partition_published": not errors and not instrument_finding,
        "label": "CANDIDATE_DENOMINATOR_NOT_YET_GRADED",
        "decode": "FROZEN",
        "build": "NOT_RUN",
        "errors": errors,
        "instrument_finding": instrument_finding,
        "scope": {
            "pr": "NONE",
            "merge": "NONE",
            "vllm": "UNTOUCHED",
            "anchor_change": "NONE",
            "product_change": "NONE",
        },
        "prompt": {"tokens": 978, "sha256": prompt_sha},
        "profiler": {
            "path": provenance.get("profiler_path"),
            "md5": provenance.get("profiler_md5"),
            "server_path": provenance.get("server_path"),
            "server_md5": provenance.get("server_md5"),
            "cli_path": provenance.get("cli_path"),
            "cli_md5": provenance.get("cli_md5"),
            "gguf_path": provenance.get("gguf_path"),
            "gguf_md5": provenance.get("gguf_md5"),
            "version_banner_present": "version:" in version_text,
            "support_banner_present": support_banner,
            "unsupported_device": unsupported,
            "trace_csv_count": len(paths),
            "kernel_dispatch_rows": len(rows),
        },
        "anchor_sanity": {
            "status": "PASS" if anchor_ok else "FAIL",
            "prompt_n": anchor.get("prompt_n"),
            "tok_s": anchor_tok_s,
            "expected_tok_s": EXPECTED_TOK_S,
            "tolerance": TOLERANCE,
            "source": (
                str(anchor_path.relative_to(root)) if anchor_path.exists() else None
            ),
        },
        "coverage": {
            "band": list(COVERAGE_BAND),
            "pooled_ratio": pooled_coverage,
            "per_rep_ratios": coverage_values,
            "per_rep_min": min(coverage_values) if coverage_values else None,
            "per_rep_max": max(coverage_values) if coverage_values else None,
            "status": (
                "PASS" if not any("COVERAGE" in error for error in errors) else "FAIL"
            ),
        },
        "per_rep": per_rep,
        "family_rollup": family_rollup,
        "kernel_rollup": kernel_rollup,
        "comparison_to_r170": comparison,
        "reads": reads,
        "ours_source": {
            "path": "evidence/p13-1218/r170-family-pricing/analysis.json",
            "md5": ours.get("source_md5"),
            "method": "pooled family GPU ms divided by pooled family GPU ms; independent medians are not a share denominator",
        },
        "method": "select KERNEL_DISPATCH rows by each reference client start_ns/end_ns; exclude warmup; map reference kernel names explicitly into R170's six labels; coverage uses HTTP wall time",
    }
    (root / "analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )

    start = read_env(root / "results" / "start.env")
    lines = [
        f"R173-START iso={start.get('start_iso', 'MISSING')}",
        f"STATUS={status}",
        f"PARTITION_PUBLISHED={str(result['partition_published']).lower()}",
        "DECODE=FROZEN BUILD=NOT_RUN LABEL=CANDIDATE_DENOMINATOR_NOT_YET_GRADED",
        f"PROFILER path={result['profiler']['path']} md5={result['profiler']['md5']} support_banner={str(support_banner).lower()} unsupported_device={str(unsupported).lower()}",
        f"TRACE csv_count={len(paths)} kernel_dispatch_rows={len(rows)}",
        f"ANCHOR_SANITY status={result['anchor_sanity']['status']} prompt_n={anchor.get('prompt_n')} tok_s={anchor_tok_s} expected_tok_s={EXPECTED_TOK_S} tolerance={TOLERANCE}",
        f"COVERAGE pooled={pooled_coverage} per_rep_min={result['coverage']['per_rep_min']} per_rep_max={result['coverage']['per_rep_max']} band=0.85-1.00",
    ]
    for row in comparison:
        lines.append(
            f"FAMILY family={row['family']} reference_share={row['reference_pooled_share']} ours_share={row['ours_pooled_share']} share_ratio={row['share_ratio']} "
            f"reference_median_ms={row['reference_median_gpu_ms']} ours_median_ms={row['ours_median_gpu_ms']} above_ours={str(row['above_100_percent_of_ours']).lower()}"
        )
    for key in ("read_a", "read_b", "read_c"):
        read = reads[key]
        lines.append(
            f"{key.upper()} status={read['status']} detail={json.dumps(read, sort_keys=True)}"
        )
    if instrument_finding:
        lines.append(
            f"INSTRUMENT_FINDING families={json.dumps(above)} different_fields={json.dumps(reads['read_c']['different_fields'], sort_keys=True)}"
        )
    lines.append(f"ERRORS: {json.dumps(errors, sort_keys=True)}")
    lines.append(
        "NO_PERCENTAGE_AGAINST_ANCHOR=true; no build, PR, merge, or vLLM change is published."
    )
    (root / "terminal.md").write_text("\n".join(lines) + "\n")
    return 0 if status == "PARTITION" else 2


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: r173_analyze.py REFERENCE_ROOT")
    root = Path(sys.argv[1]).resolve()
    try:
        return analyze_reference(root)
    except Exception as error:  # noqa: BLE001
        errors = [f"ANALYZER_EXCEPTION={type(error).__name__}:{error}"]
        result = {
            "status": "INSTRUMENT_FINDING",
            "partition_published": False,
            "errors": errors,
            "decode": "FROZEN",
            "build": "NOT_RUN",
            "label": "CANDIDATE_DENOMINATOR_NOT_YET_GRADED",
        }
        (root / "analysis.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n"
        )
        (root / "terminal.md").write_text(
            f"STATUS=INSTRUMENT_FINDING\nPARTITION_PUBLISHED=false\nERRORS: {json.dumps(errors)}\nDECODE=FROZEN BUILD=NOT_RUN\n"
        )
        print(json.dumps(result, sort_keys=True), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
