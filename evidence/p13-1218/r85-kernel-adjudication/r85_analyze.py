#!/usr/bin/env python3
"""Offline R85 kernel-family and matmul-rate adjudication from tracked traces."""

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

REFERENCE_LOW = 77.0
REFERENCE_HIGH = 87.0


def load(path):
    return json.loads(Path(path).read_text())


def duration_ns(row):
    return max(0, int(row["End_Timestamp"]) - int(row["Start_Timestamp"]))


def family(name):
    lower = name.lower()
    if "cijk_" in lower:
        return "cijk_dequant_rocblas"
    if "qmm_wmma_dense_kernel" in lower:
        return "qmm_wmma_dense"
    if "qmv_wide_kernel" in lower:
        return "qmv_wide_decode"
    if "gemv_single" in lower:
        return "gemv_single_decode"
    if any(token in lower for token in ("sdpa", "attention", "flash", "logsumexp")):
        return "attention"
    if any(
        token in lower for token in ("dequant", "copy", "slice", "gather", "staging")
    ):
        return "dequant_staging"
    return "other"


def phi4_shapes(n):
    return [
        (3072, n, 3072, 31),
        (3072, n, 8192, 31),
        (5120, n, 3072, 32),
        (16384, n, 3072, 31),
    ]


def mistral_shapes():
    return [
        (1024, 1078, 4096, 64),
        (4096, 1078, 4096, 62),
        (14336, 1078, 4096, 62),
        (4096, 1078, 14336, 31),
    ]


def flops_per_rep(shapes):
    return sum(2 * M * N * K * launches for M, N, K, launches in shapes) / 1e12


def r33_records(root):
    analysis = load(root / "analysis.json")
    records = []
    for arm in analysis.get("arms", []):
        for original in arm.get("records", []):
            if original.get("discarded") or original.get("error"):
                continue
            record = dict(original)
            record["_arm"] = arm.get("name")
            record["_path"] = arm.get("path_label") or "UNLABELED"
            record["_valid_rate"] = True
            record["_shape"] = phi4_shapes(int(arm["N"]) - 1)
            record["_shape_basis"] = (
                "phi4 shape template generalized to arm N-1; scrubbed log contains only the N=977 decision set"
            )
            records.append(record)
    provenance = {
        "wheel_md5": analysis.get("provenance", {}).get("wheel_so_md5"),
        "repo_head": (
            "94043d56478fba55464d2645d5f76d5f87f68bd4"
            if root.name == "r33a1"
            else "c2102e7b5db0ff3d6c08c4b643e4456b57db7dcd"
        ),
        "repo_head_basis": "timestamp-bound registered-probe/finalization commits; no repo_head field in the tracked payload",
        "pre_rollback": True,
    }
    return analysis, records, provenance


def r55_records(root, face):
    analysis = load(root / "analysis.json")
    face_data = analysis["faces"][face]
    raw_name = (
        "phi4-mini-profiled.json" if face == "phi4-mini" else "mistral-7b-profiled.json"
    )
    raw = load(root / "raw" / raw_name)
    raw_by_rep = {record["rep"]: record for record in raw.get("reps", [])}
    records = []
    for analysis_rep in face_data.get("per_rep", []):
        rep = analysis_rep["rep"]
        original = raw_by_rep.get(rep)
        if original is None:
            continue
        record = dict(original)
        record["_arm"] = face
        record["_path"] = (
            "WARM_QUANTIZED" if (original.get("hits") or 0) > 0 else "CHURNED_QUANTIZED"
        )
        record["_valid_rate"] = not bool(original.get("error")) and bool(
            original.get("stream_sha")
        )
        if face == "phi4-mini":
            record["_shape"] = phi4_shapes(977)
            record["_shape_basis"] = (
                "exact per-rep [gemm-decide] shape set in the tracked profile log"
            )
        else:
            record["_shape"] = mistral_shapes()
            record["_shape_basis"] = (
                "exact valid-rep [gemm-decide] shape set in the tracked profile log"
            )
        records.append(record)
    provenance = dict(analysis.get("provenance", {}))
    provenance["wheel_md5"] = provenance.get("wheel_so_md5")
    provenance["pre_rollback"] = True
    return analysis, records, provenance


def join_trace(csv_path, records, per_record=False):
    kernel = defaultdict(lambda: [0, 0])
    rep_kernel = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    rep_rows = defaultdict(list)

    def add(record, row):
        name = row.get("Kernel_Name") or "(unnamed)"
        duration = duration_ns(row)
        kernel[name][0] += 1
        kernel[name][1] += duration
        rep_kernel[id(record)][name][0] += 1
        rep_kernel[id(record)][name][1] += duration
        rep_rows[id(record)].append((int(row["Start_Timestamp"]), name, duration / 1e6))

    if per_record:
        for record in records:
            with Path(csv_path).open(errors="replace", newline="") as handle:
                for row in csv.DictReader(handle):
                    if row.get("Kind") != "KERNEL_DISPATCH":
                        continue
                    start = int(row["Start_Timestamp"])
                    if record["start_ns"] <= start <= record["end_ns"]:
                        add(record, row)
        return kernel, rep_kernel, rep_rows
    with Path(csv_path).open(errors="replace", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("Kind") != "KERNEL_DISPATCH":
                continue
            start = int(row["Start_Timestamp"])
            for record in records:
                if record["start_ns"] <= start <= record["end_ns"]:
                    add(record, row)
                    break
    return kernel, rep_kernel, rep_rows


def rate_row(family_name, records, rep_kernel):
    valid = [record for record in records if record.get("_valid_rate")]
    excluded = [record for record in records if not record.get("_valid_rate")]
    if not valid:
        return None
    template = (
        valid[0].get("_shape")
        if family_name in ("cijk_dequant_rocblas", "qmm_wmma_dense")
        else None
    )
    if not template:
        return {
            "family": family_name,
            "path": "DECODE",
            "launches": sum(
                rep_kernel[id(record)][name][0]
                for record in valid
                for name in rep_kernel[id(record)]
                if family(name) == family_name
            ),
            "gpu_ms": sum(
                rep_kernel[id(record)][name][1]
                for record in valid
                for name in rep_kernel[id(record)]
                if family(name) == family_name
            )
            / 1e6,
            "rate_tflops_per_s": None,
            "branch": "NOT_EVALUABLE_SHAPE_NOT_RECORDED",
            "shape_arithmetic": "decode shape is not recorded in the tracked CSV or decision log; no rate claimed",
            "excluded_records": [
                {
                    "arm": r.get("_arm"),
                    "rep": r.get("rep"),
                    "reason": "invalid profile arm",
                }
                for r in excluded
            ],
        }
    flops = flops_per_rep(template)
    duration_ms = (
        sum(
            rep_kernel[id(record)][name][1]
            for record in valid
            for name in rep_kernel[id(record)]
            if family(name) == family_name
        )
        / 1e6
    )
    rate = flops * len(valid) / (duration_ms / 1000) if duration_ms > 0 else None
    if rate is None:
        branch = "NOT_EVALUABLE_ZERO_DURATION"
    elif REFERENCE_LOW <= rate <= REFERENCE_HIGH:
        branch = "MECHANISM_1_SELECTION_OR_STAGING"
    elif rate < REFERENCE_LOW:
        branch = "MECHANISM_2_PACKED_ROWS"
    else:
        branch = "ABOVE_REFERENCE_BAND"
    per_record = []
    for record in valid:
        record_duration = (
            sum(
                rep_kernel[id(record)][name][1]
                for name in rep_kernel[id(record)]
                if family(name) == family_name
            )
            / 1e6
        )
        per_record.append(
            {
                "arm": record.get("_arm"),
                "rep": record.get("rep"),
                "wall_ms": record.get("wall_ms"),
                "family_gpu_ms": record_duration,
                "rate_tflops_per_s": (
                    flops / (record_duration / 1000) if record_duration > 0 else None
                ),
            }
        )
    return {
        "family": family_name,
        "path": valid[0].get("_path"),
        "records": len(valid),
        "launches": sum(
            rep_kernel[id(record)][name][0]
            for record in valid
            for name in rep_kernel[id(record)]
            if family(name) == family_name
        ),
        "gpu_ms": duration_ms,
        "flops_per_rep_tflops": flops,
        "rate_tflops_per_s": rate,
        "branch": branch,
        "shape_arithmetic": "2 * sum(M*N*K*launches) / (total_family_duration_seconds) / 1e12",
        "shape_basis": valid[0].get("_shape_basis"),
        "per_record": per_record,
        "excluded_records": [
            {"arm": r.get("_arm"), "rep": r.get("rep"), "reason": "invalid profile arm"}
            for r in excluded
        ],
    }


def decision_segments(log_path):
    segments = {}
    current = []
    current_rep = None
    for line in Path(log_path).read_text(errors="replace").splitlines():
        if line.startswith("R54-REP "):
            rep = json.loads(line.split("R54-REP ", 1)[1])["rep"]
            segments[rep] = current
            current = []
            current_rep = rep
            continue
        match = re.search(r"\[gemm-decide\] M=(\d+) N=(\d+) K=(\d+)", line)
        if match:
            current.append(tuple(map(int, match.groups())))
    if current:
        segments[current_rep] = current
    return segments


def shape_rate_rows(records, rep_rows, sequence_for):
    aggregate = defaultdict(lambda: [0, 0.0])
    metadata = {}
    mismatches = []
    for record in records:
        if not record.get("_valid_rate"):
            continue
        sequence = sequence_for(record)
        if not sequence:
            continue
        for family_name in ("cijk_dequant_rocblas", "qmm_wmma_dense"):
            rows = sorted(
                (row for row in rep_rows[id(record)] if family(row[1]) == family_name),
                key=lambda row: row[0],
            )
            if not rows:
                continue
            if len(rows) != len(sequence):
                mismatches.append(
                    {
                        "arm": record.get("_arm"),
                        "rep": record.get("rep"),
                        "family": family_name,
                        "rows": len(rows),
                        "sequence": len(sequence),
                    }
                )
                continue
            for shape, (_start, _name, duration_ms) in zip(sequence, rows):
                key = (family_name, shape)
                aggregate[key][0] += 1
                aggregate[key][1] += duration_ms
                metadata[key] = (record.get("_path"), record.get("_shape_basis"))
    rows = []
    for (family_name, shape), (launches, duration_ms) in sorted(aggregate.items()):
        M, N, K = shape
        flops = 2 * M * N * K * launches / 1e12
        rate = flops / (duration_ms / 1000) if duration_ms > 0 else None
        if rate is None:
            branch = "NOT_EVALUABLE_ZERO_DURATION"
        elif REFERENCE_LOW <= rate <= REFERENCE_HIGH:
            branch = "MECHANISM_1_SELECTION_OR_STAGING"
        elif rate < REFERENCE_LOW:
            branch = "MECHANISM_2_PACKED_ROWS"
        else:
            branch = "ABOVE_REFERENCE_BAND"
        path, basis = metadata[(family_name, shape)]
        rows.append(
            {
                "family": family_name,
                "shape": list(shape),
                "path": path,
                "launches": launches,
                "gpu_ms": duration_ms,
                "flops_per_launch_tflops": flops / launches if launches else None,
                "rate_tflops_per_s": rate,
                "branch": branch,
                "shape_arithmetic": "2 * M * N * K * launches / (total_shape_duration_seconds) / 1e12",
                "shape_basis": basis,
            }
        )
    return rows, mismatches


def csv_kernel_row_count(csv_path):
    count = 0
    with Path(csv_path).open(errors="replace", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("Kind") == "KERNEL_DISPATCH":
                count += 1
    return count


def analyze_bank(kind, root, csv_path, records, provenance, sequence_for):
    kernel, rep_kernel, rep_rows = join_trace(
        csv_path, records, per_record=kind.startswith("r55")
    )
    wall_total = sum(record["wall_ms"] for record in records)
    gpu_total = sum(value[1] for value in kernel.values()) / 1e6
    coverage = gpu_total / wall_total if wall_total else None
    exact = []
    families = defaultdict(lambda: [0, 0])
    for name, (launches, nanoseconds) in kernel.items():
        gpu_ms = nanoseconds / 1e6
        exact.append(
            {
                "kernel_name": name,
                "family": family(name),
                "launches": launches,
                "gpu_ms": gpu_ms,
                "share_of_profiled_wall": gpu_ms / wall_total,
            }
        )
        families[family(name)][0] += launches
        families[family(name)][1] += nanoseconds
    family_rows = [
        {
            "family": name,
            "launches": value[0],
            "gpu_ms": value[1] / 1e6,
            "share_of_profiled_wall": value[1] / 1e6 / wall_total,
        }
        for name, value in sorted(families.items(), key=lambda item: -item[1][1])
    ]
    family_context = []
    for name in (
        "cijk_dequant_rocblas",
        "qmm_wmma_dense",
        "qmv_wide_decode",
        "gemv_single_decode",
    ):
        matching = [
            record
            for record in records
            if any(
                family(kernel_name) == name for kernel_name in rep_kernel[id(record)]
            )
        ]
        if not matching:
            continue
        row = rate_row(name, matching, rep_kernel)
        if row is not None:
            family_context.append(row)
    shape_rows, mismatches = shape_rate_rows(records, rep_rows, sequence_for)
    decode_rows = [
        row
        for row in family_context
        if row["family"] in ("qmv_wide_decode", "gemv_single_decode")
    ]
    rate_rows = shape_rows + decode_rows
    warm_rates = [
        row
        for row in shape_rows
        if "WARM" in row.get("path", "") and row.get("rate_tflops_per_s") is not None
    ]
    if any(row["branch"] == "MECHANISM_1_SELECTION_OR_STAGING" for row in warm_rates):
        winning = "MECHANISM_1_SELECTION_OR_STAGING"
    elif warm_rates and all(
        row["branch"] == "MECHANISM_2_PACKED_ROWS" for row in warm_rates
    ):
        winning = "MECHANISM_2_PACKED_ROWS"
    else:
        winning = "MIXED_OR_NOT_EVALUABLE"
    return {
        "kind": kind,
        "root": str(root),
        "csv": str(csv_path),
        "provenance": provenance,
        "selected_records": len(records),
        "raw_csv_kernel_rows": csv_kernel_row_count(csv_path),
        "selected_kernel_launches": sum(value[0] for value in kernel.values()),
        "profiled_wall_ms": wall_total,
        "gpu_total_ms": gpu_total,
        "coverage_ratio": coverage,
        "coverage_ok": coverage is not None and 0.85 <= coverage <= 1.0,
        "families": family_rows,
        "exact_kernels": sorted(exact, key=lambda row: -row["gpu_ms"]),
        "matmul_rates": rate_rows,
        "family_rate_context": family_context,
        "sequence_mismatches": mismatches,
        "winning_branch": winning,
    }


def terminal(result):
    lines = [
        "# R85 zero-card kernel and matmul adjudication",
        "",
        "STATUS: R85_ZERO_CARD_TRACE_READ. No card run, build, PR, packet change, decode, answer-key change, precision move, anchor change, or vLLM touch.",
        "",
        "METHOD: raw KERNEL_DISPATCH rows are joined to per-rep start_ns/end_ns. Shape duration is summed before each rate calculation; no cross-kernel or blended-family average is used. Exact kernel rows are in kernel-adjudication.json.",
        "FAMILY_MAP: Cijk is dequant+rocBLAS, qmm_wmma_dense is fused WMMA, qmv_wide_decode and gemv_single_decode are decode matmul, attention includes SDPA/flash/logsumexp, dequant_staging includes copy/slice/gather, and other is the remainder.",
        "",
    ]
    for bank in result["banks"]:
        prov = bank["provenance"]
        lines.append(
            "BANK %s wheel_md5=%s repo_head=%s pre_rollback=%s raw_csv_kernel_rows=%d selected_records=%d selected_kernel_launches=%d profiled_wall_ms=%s gpu_total_ms=%s coverage_ratio=%s coverage_ok=%s."  # noqa: UP031
            % (
                bank["kind"],
                prov.get("wheel_md5"),
                prov.get("repo_head"),
                prov.get("pre_rollback"),
                bank["raw_csv_kernel_rows"],
                bank["selected_records"],
                bank["selected_kernel_launches"],
                bank["profiled_wall_ms"],
                bank["gpu_total_ms"],
                bank["coverage_ratio"],
                bank["coverage_ok"],
            )
        )
        if prov.get("repo_head_basis"):
            lines.append(
                "PROVENANCE_BASIS {}: {}.".format(bank["kind"], prov["repo_head_basis"])
            )
        for row in bank["families"]:
            lines.append(
                "FAMILY %s family=%s launches=%d gpu_ms=%s share_of_profiled_wall=%s."  # noqa: UP031
                % (
                    bank["kind"],
                    row["family"],
                    row["launches"],
                    row["gpu_ms"],
                    row["share_of_profiled_wall"],
                )
            )
        lines.append(
            "TOTAL %s launches=%d gpu_ms=%s profiled_wall_ms=%s coverage_ratio=%s."  # noqa: UP031
            % (
                bank["kind"],
                sum(row["launches"] for row in bank["families"]),
                bank["gpu_total_ms"],
                bank["profiled_wall_ms"],
                bank["coverage_ratio"],
            )
        )
        for row in bank["matmul_rates"]:
            lines.append(
                "MATMUL {} family={} shape={} path={} launches={} gpu_ms={} flops_per_launch_tflops={} rate_tflops_per_s={} branch={} shape_basis={}.".format(
                    bank["kind"],
                    row["family"],
                    row.get("shape", "NOT_RECORDED"),
                    row.get("path"),
                    row.get("launches"),
                    row.get("gpu_ms"),
                    row.get(
                        "flops_per_launch_tflops", row.get("flops_per_rep_tflops", "NA")
                    ),
                    row.get("rate_tflops_per_s") or "NOT_EVALUABLE",
                    row["branch"],
                    row.get("shape_basis", row.get("shape_arithmetic", "NA")),
                )
            )
        lines.append("")
    all_rate_rows = [row for bank in result["banks"] for row in bank["matmul_rates"]]
    mechanism_1_count = sum(
        row["branch"] == "MECHANISM_1_SELECTION_OR_STAGING" for row in all_rate_rows
    )
    mechanism_2_count = sum(
        row["branch"] == "MECHANISM_2_PACKED_ROWS" for row in all_rate_rows
    )
    above_count = sum(row["branch"] == "ABOVE_REFERENCE_BAND" for row in all_rate_rows)
    not_evaluable_count = sum(
        row["branch"] == "NOT_EVALUABLE_SHAPE_NOT_RECORDED" for row in all_rate_rows
    )
    lines += [
        "BRANCH_SUMMARY: mechanism 1 fires for %d shape rows; mechanism 2 fires for %d below-band shape rows; above-band context rows=%d; decode rows not evaluable=%d."  # noqa: UP031
        % (mechanism_1_count, mechanism_2_count, above_count, not_evaluable_count),
        "CAVEAT: profiled walls are inflated; r24 measured +5.5 percent. Kernel durations are valid for rate arithmetic, while profiled absolute walls are not speed denominators.",
        "CAVEAT: R55b rep 2 is included in the profiler coverage population but excluded from rate scoring because the profile arm is invalid. R33 non-977 shape sets are explicitly labeled as generalized template arithmetic.",
        "CAVEAT: all quoted trace sets are pre-rollback. Wheel md5 and repo head are stamped above; R33 repo heads are timestamp-bound because the tracked payload has no repo_head field.",
        "WINNING_BRANCH: {}. Per-kernel branch rows above are authoritative; no blended average substitutes for them.".format(
            result["winning_branch"]
        ),
    ]
    if result["winning_branch"] == "MECHANISM_1_SELECTION_OR_STAGING":
        lines.append(
            "CHEAPEST_TEST: one existing-wheel paired selection test at phi4-mini N=978 using the R38D controls: default warm arm and MLX_ROCM_QMM_DEQUANT_GEMM=0 plus MLX_ROCM_WMMA_QMM=0 QMV arm, 10 reps with cold excluded and one default control in the same session. Identity digest leg is mandatory; any move voids the arm and no automatic re-run follows. No build; budget 1 card minute."
        )
    elif result["winning_branch"] == "MECHANISM_2_PACKED_ROWS":
        lines.append(
            "CHEAPEST_TEST: one mechanism-2 build followed by one phi4-mini paired board/candidate session with 10 reps and cold excluded, profiler gate before analysis, 240 s card budget or 4 card minutes. No build was started for R85."
        )
    else:
        lines.append(
            "CHEAPEST_TEST: no single branch wins; Cloudy must choose the next branch before any build or run. Budget 0 card minutes for R85."
        )
    lines.append("PR remains closed and the PR packet is unchanged this round.")
    return "\n".join(lines) + "\n"


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r85_analyze.py EVIDENCE_ROOT OUTPUT_DIR")
    evidence = Path(sys.argv[1]).resolve()
    output = Path(sys.argv[2]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    banks = []
    canonical_log = evidence / "evidence/p13-1218/r55-phi4/raw/phi4-mini-profiled.log"
    canonical = decision_segments(canonical_log)[1]

    def r33_sequence(record):
        n = int(record["_arm"]) - 1
        return [(M, n, K) for M, _N, K in canonical]

    for name in ("r33a1", "r33a2"):
        root = evidence / "evidence/p13-1218" / name
        _analysis, records, provenance = r33_records(root)
        banks.append(
            analyze_bank(
                name,
                root,
                root / "profile_kernel_trace.csv",
                records,
                provenance,
                r33_sequence,
            )
        )
    for name, face in (("r55-phi4", "phi4-mini"), ("r55b-mistral", "mistral-7b")):
        root = evidence / "evidence/p13-1218" / name
        _analysis, records, provenance = r55_records(root, face)
        csv_path = next((root / "profile" / face).rglob("*_kernel_trace.csv"))
        log_name = (
            "phi4-mini-profiled.log"
            if face == "phi4-mini"
            else "mistral-7b-profiled.log"
        )
        segments = decision_segments(root / "raw" / log_name)
        banks.append(
            analyze_bank(
                name,
                root,
                csv_path,
                records,
                provenance,
                lambda record, segments=segments: segments.get(record["rep"]),
            )
        )
    winning = next(
        (
            bank["winning_branch"]
            for bank in banks
            if bank["winning_branch"] == "MECHANISM_1_SELECTION_OR_STAGING"
        ),
        None,
    )
    if winning is None:
        winning = next(
            (
                bank["winning_branch"]
                for bank in banks
                if bank["winning_branch"] == "MECHANISM_2_PACKED_ROWS"
            ),
            "MIXED_OR_NOT_EVALUABLE",
        )
    for bank in banks:
        bank["root"] = str(Path(bank["root"]).relative_to(evidence))
        bank["csv"] = str(Path(bank["csv"]).relative_to(evidence))
    result = {
        "status": "R85_ZERO_CARD_TRACE_READ",
        "reference_band_tflops_per_s": [REFERENCE_LOW, REFERENCE_HIGH],
        "winning_branch": winning,
        "banks": banks,
        "scope": {
            "card_runs": 0,
            "builds": 0,
            "pr": "CLOSED",
            "packet": "UNCHANGED",
            "decode": "FROZEN",
            "answer_key": "UNTOUCHED",
            "vllm": "UNTOUCHED",
        },
    }
    (output / "kernel-adjudication.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    (output / "terminal.md").write_text(terminal(result))
    print(
        json.dumps(
            {
                "status": result["status"],
                "winning_branch": winning,
                "banks": [
                    {
                        "kind": bank["kind"],
                        "coverage_ratio": bank["coverage_ratio"],
                        "coverage_ok": bank["coverage_ok"],
                        "matmul_rates": [
                            {
                                "family": row["family"],
                                "rate": row.get("rate_tflops_per_s"),
                                "branch": row["branch"],
                            }
                            for row in bank["matmul_rates"]
                        ],
                    }
                    for bank in banks
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
