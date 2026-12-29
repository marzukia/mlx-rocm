#!/usr/bin/env python3
"""Build the R169 file-only corrected class-share record."""

import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

REPO = Path(sys.argv[1]).resolve()
SOURCE = Path(sys.argv[2]).resolve()
OUT = Path(sys.argv[3]).resolve()
EXPECTED_CIJK_ROWS = 1503
EXPECTED_QUANT_ROWS = 295
CLASSES = ("dense_tensile", "mlx_quantised", "attention", "dequant_staging", "other")


def md5(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def median(values):
    return statistics.median(values) if values else None


def load_json(path):
    return json.loads(Path(path).read_text())


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise SystemExit(f"output directory is not empty: {OUT}")
    source_analysis = load_json(SOURCE / "analysis.json")
    plain = load_json(SOURCE / "results/unprofiled.json")
    profiled = load_json(SOURCE / "results/profiled.json")
    pr_analysis = load_json(
        REPO / "evidence/p13-1218/r166-host-allocation/analysis.json"
    )
    csv_path = SOURCE / "traces/profiled/node-a/2558677_kernel_trace.csv"
    source_md5sums = SOURCE / "MD5SUMS"
    before = {
        "csv_md5": md5(csv_path),
        "r168_md5sums_md5": md5(source_md5sums),
        "unprofiled_json_md5": md5(SOURCE / "results/unprofiled.json"),
        "profiled_json_md5": md5(SOURCE / "results/profiled.json"),
    }
    session_unprofiled_wall = plain["steady"]["median_ms"]
    session_profiled_wall = profiled["steady"]["median_ms"]
    graded_pr_wall = pr_analysis["pooled"]["pr"]["median_ms"]
    per_rep = []
    for source_rep in source_analysis["per_rep"]:
        class_rows = {row["class"]: row for row in source_rep["class_rows"]}
        kernel_rows = source_rep["kernel_rows"]
        quant = {
            "gpu_ms": sum(
                row["gpu_ms"]
                for row in kernel_rows
                if "affine_dequantize_packed_kernel" in row["kernel_name"]
            ),
            "launches": sum(
                row["launches"]
                for row in kernel_rows
                if "affine_dequantize_packed_kernel" in row["kernel_name"]
            ),
        }
        staging = class_rows["dequant_staging"]
        values = {
            "dense_tensile": dict(class_rows["matrix_dense"]),
            "mlx_quantised": quant,
            "attention": dict(class_rows["attention"]),
            "dequant_staging": {
                "gpu_ms": staging["gpu_ms"] - quant["gpu_ms"],
                "launches": staging["launches"] - quant["launches"],
            },
            "other": dict(class_rows["other"]),
        }
        values["total_kernel"] = {
            "gpu_ms": sum(value["gpu_ms"] for value in values.values()),
            "launches": sum(value["launches"] for value in values.values()),
        }
        own_wall = source_rep["unprofiled_wall_ms"]
        record = {
            "rep": source_rep["rep"],
            "unprofiled_wall_ms": own_wall,
            "profiled_wall_ms": source_rep["profiled_wall_ms"],
            "classes": values,
            "share_of_own_unprofiled_wall": {
                name: value["gpu_ms"] / own_wall for name, value in values.items()
            },
            "share_of_session_unprofiled_wall": {
                name: value["gpu_ms"] / session_unprofiled_wall
                for name, value in values.items()
            },
        }
        per_rep.append(record)
    if not per_rep:
        raise SystemExit("no steady per-rep records")
    rollup = []
    for name in CLASSES + ("total_kernel",):
        values = [rep["classes"][name]["gpu_ms"] for rep in per_rep]
        launches = [rep["classes"][name]["launches"] for rep in per_rep]
        own_shares = [rep["share_of_own_unprofiled_wall"][name] for rep in per_rep]
        rollup.append(
            {
                "class": name,
                "median_kernel_ms_per_pass_instrument_session": median(values),
                "median_launches_per_pass": median(launches),
                "share_of_session_unprofiled_wall": median(values)
                / session_unprofiled_wall,
                "median_share_of_own_unprofiled_wall": median(own_shares),
            }
        )
    census_counts = {"Cijk_": 0, "affine_dequantize_packed_kernel": 0}
    census_ms = {"Cijk_": 0.0, "affine_dequantize_packed_kernel": 0.0}
    total_gpu_ms = 0.0
    total_rows = 0
    with csv_path.open(errors="replace", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("Kind") != "KERNEL_DISPATCH":
                continue
            name = row.get("Kernel_Name") or ""
            duration = (
                max(0, int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6
            )
            total_rows += 1
            total_gpu_ms += duration
            if name.startswith("Cijk_"):
                census_counts["Cijk_"] += 1
                census_ms["Cijk_"] += duration
            if "affine_dequantize_packed_kernel" in name:
                census_counts["affine_dequantize_packed_kernel"] += 1
                census_ms["affine_dequantize_packed_kernel"] += duration
    census = []
    for name in census_counts:  # noqa: PLC0206
        census.append(
            {
                "kernel_family": name,
                "rows": census_counts[name],
                "gpu_ms": census_ms[name],
                "share_of_full_session_gpu_ms": census_ms[name] / total_gpu_ms,
                "percent_of_full_session_gpu_ms": 100 * census_ms[name] / total_gpu_ms,
            }
        )
    if (
        census_counts["Cijk_"] != EXPECTED_CIJK_ROWS
        or census_counts["affine_dequantize_packed_kernel"] != EXPECTED_QUANT_ROWS
    ):
        raise SystemExit(f"CSV census mismatch: {census_counts}")
    after = {
        "csv_md5": md5(csv_path),
        "r168_md5sums_md5": md5(source_md5sums),
        "unprofiled_json_md5": md5(SOURCE / "results/unprofiled.json"),
        "profiled_json_md5": md5(SOURCE / "results/profiled.json"),
    }
    if before != after:
        raise SystemExit("source raw files or digests changed")
    analysis = {
        "status": "BANKED_FOR_CLOUDY_REVIEW",
        "label": "CANDIDATE_DENOMINATOR_NOT_YET_GRADED",
        "scope": "file-only; no card; no build; decode=FROZEN; no PR, merge, or vLLM change",
        "source_bank": str(SOURCE),
        "source_csv": str(csv_path),
        "source_hashes": before,
        "source_raw_files_unchanged": True,
        "source_digests_unchanged": True,
        "session": {
            "unprofiled_wall_ms": session_unprofiled_wall,
            "profiled_wall_ms": session_profiled_wall,
            "graded_pr_wall_ms": graded_pr_wall,
            "session_minus_graded_pr_wall_ms": session_unprofiled_wall - graded_pr_wall,
            "coverage_ratio": source_analysis["coverage_ratio"],
            "absolute_values_regime": "INSTRUMENT_SESSION",
        },
        "class_definitions": {
            "dense_tensile": "R168 matrix_dense rollup relabelled; dense Tensile family including Cijk_, qmv_wide_kernel, and gemv_single",
            "mlx_quantised": "affine_dequantize_packed_kernel only",
            "dequant_staging": "R168 dequant_staging minus mlx_quantised, so classes do not overlap",
            "attention": "R168 attention rollup",
            "other": "R168 other rollup",
        },
        "class_rollup": rollup,
        "per_rep": per_rep,
        "full_csv_census": {
            "rows": total_rows,
            "gpu_ms": total_gpu_ms,
            "families": census,
            "note": "Full CSV census is separate from the per-rep instrument-session rollup.",
        },
        "wall_comparison": {
            "session_unprofiled_wall_ms": session_unprofiled_wall,
            "graded_pr_wall_ms": graded_pr_wall,
            "difference_ms": session_unprofiled_wall - graded_pr_wall,
            "reason": "Cross-session face variation; do not compare instrument-session absolutes with the graded wall or the 80 percent line.",
        },
        "card_total_correction": {
            "components_seconds": [42, 86, 13, 222, 15],
            "seconds": sum([42, 86, 13, 222, 15]),
            "display": "6 min 18 s",
            "source": "Cloudy partial ruling b1f104d1 self-report",
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    share_lines = [
        "# R169 corrected class-share table",
        "",
        f"STATUS: BANKED_FOR_CLOUDY_REVIEW; LABEL={analysis['label']}; ABSOLUTES=INSTRUMENT_SESSION",
        f"SESSION_UNPROFILED_WALL_MS={session_unprofiled_wall}; GRADED_PR_WALL_MS={graded_pr_wall}; DIFFERENCE_MS={session_unprofiled_wall - graded_pr_wall}",
        "",
        "The dense_tensile row is the accepted R168 matrix_dense rollup relabelled. The mlx_quantised row contains only affine_dequantize_packed_kernel. Staging is reduced by that kernel so each value has one class. Shares use the session's own unprofiled wall; the per-rep column uses each rep's own wall.",
        "",
        "| class | median kernel ms per pass | median launches per pass | share of session unprofiled wall | median share of own unprofiled wall |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rollup:
        share_lines.append(
            f"| {row['class']} | {row['median_kernel_ms_per_pass_instrument_session']} | {row['median_launches_per_pass']} | {row['share_of_session_unprofiled_wall']} | {row['median_share_of_own_unprofiled_wall']} |"
        )
    share_lines.extend(
        [
            "",
            "Full CSV census, separate from the per-rep denominator:",
            "",
            "| kernel family | rows | GPU ms | share of full-session GPU ms | percent |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in census:
        share_lines.append(
            f"| {row['kernel_family']} | {row['rows']} | {row['gpu_ms']} | {row['share_of_full_session_gpu_ms']} | {row['percent_of_full_session_gpu_ms']} |"
        )
    share_lines.extend(
        [
            "",
            f"Wall difference banked: session unprofiled={session_unprofiled_wall} ms versus graded PR={graded_pr_wall} ms; difference={session_unprofiled_wall - graded_pr_wall} ms. Cross-session absolutes are not graded-wall measurements.",
            "",
            f"Cloudy card-total correction: {analysis['card_total_correction']['display']} ({analysis['card_total_correction']['seconds']} s). Raw CSV and R168 digests are unchanged.",
            "",
        ]
    )
    (OUT / "SHARE.md").write_text("\n".join(share_lines))
    with (OUT / "PER-REP.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "rep",
                "class",
                "kernel_ms",
                "unprofiled_wall_ms",
                "profiled_wall_ms",
                "share_of_own_unprofiled_wall",
                "share_of_session_unprofiled_wall",
            ]
        )
        for rep in per_rep:
            for name in CLASSES + ("total_kernel",):
                writer.writerow(
                    [
                        rep["rep"],
                        name,
                        rep["classes"][name]["gpu_ms"],
                        rep["unprofiled_wall_ms"],
                        rep["profiled_wall_ms"],
                        rep["share_of_own_unprofiled_wall"][name],
                        rep["share_of_session_unprofiled_wall"][name],
                    ]
                )
    provenance = f"""# R169 provenance

Source: Cloudy's R168 partial ruling b1f104d1fadd51608856349fc51b66bedcc97827 and its R169 file-only order.

Raw CSV: {csv_path}. Raw CSV MD5={before["csv_md5"]}; R168 MD5SUMS MD5={before["r168_md5sums_md5"]}. Both are unchanged after analysis.

Session unprofiled wall={session_unprofiled_wall} ms; profiled wall={session_profiled_wall} ms; graded PR wall={graded_pr_wall} ms from evidence/p13-1218/r166-host-allocation/analysis.json. Difference={session_unprofiled_wall - graded_pr_wall} ms. This is cross-session face variation, not a new graded measurement.

The full CSV census contains {total_rows} kernel rows and {total_gpu_ms} GPU ms. Cijk_ has {census_counts["Cijk_"]} rows and {census_ms["Cijk_"]} GPU ms; affine_dequantize_packed_kernel has {census_counts["affine_dequantize_packed_kernel"]} rows and {census_ms["affine_dequantize_packed_kernel"]} GPU ms.

Cloudy card-total correction: 42 + 86 + 13 + 222 + 15 = 378 s = 6 min 18 s. No card was spent for R169.
"""
    (OUT / "PROVENANCE.md").write_text(provenance)
    order = """# R169 order

Source: Cloudy's R168 partial ruling b1f104d1fadd51608856349fc51b66bedcc97827.

File-only correction; no card. Re-label the duplicate class rows as dense_tensile and mlx_quantised. Publish shares against this session's own unprofiled wall, mark absolutes INSTRUMENT_SESSION, add per-rep normalisation, and leave the raw CSV and digests untouched. Also preserve the wall-difference reason and Cloudy's card-total correction.
"""
    (OUT / "order.md").write_text(order)
    verification = {
        "status": "PASS",
        "raw_csv_unchanged": True,
        "r168_digests_unchanged": True,
        "source_hashes": before,
        "expected_cijk_rows": EXPECTED_CIJK_ROWS,
        "actual_cijk_rows": census_counts["Cijk_"],
        "expected_quantised_rows": EXPECTED_QUANT_ROWS,
        "actual_quantised_rows": census_counts["affine_dequantize_packed_kernel"],
        "per_rep_count": len(per_rep),
        "class_overlap_check": "mlx_quantised subtracted from dequant_staging",
        "card_total_correction_seconds": 378,
    }
    (OUT / "verification.json").write_text(
        json.dumps(verification, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "output": str(OUT),
                "per_rep_count": len(per_rep),
                "cijk_rows": census_counts["Cijk_"],
                "quantised_rows": census_counts["affine_dequantize_packed_kernel"],
                "session_unprofiled_wall_ms": session_unprofiled_wall,
                "graded_pr_wall_ms": graded_pr_wall,
                "difference_ms": session_unprofiled_wall - graded_pr_wall,
                "card_total_correction_seconds": 378,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
