#!/usr/bin/env python3
"""Round 24 offline kernel-CSV analysis and terminal generation."""

import csv
import hashlib
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

ACCEPTED_MS = 154.119
FLOOR_MS = 20.26
COVERAGE_LO = 0.85
COVERAGE_HI = 1.0


def md5_file(path):
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def class_for(name):
    n = name.lower()
    if any(x in n for x in ("sdpa", "attention", "flash")):
        return "attention"
    if any(
        x in n
        for x in (
            "copy_gg_byval",
            "sliceupdate",
            "slice_update",
            "copy_v",
            "copy_s",
            "gather_rows",
        )
    ):
        return "cache_write"
    if any(
        x in n
        for x in (
            "qmv",
            "qmm",
            "quantized",
            "matmul",
            "gemm",
            "cijk",
            "dequant",
            "gemv",
        )
    ):
        return "matrix_quant"
    return "other"


def provenance():
    result = {}
    for label, var in (
        ("tool_md5", "R24_TOOL"),
        ("analyze_md5", "R24_ANALYZE"),
        ("flagfile_md5", "R24_FLAGFILE"),
        ("wheel_so_md5", "R24_SO"),
        ("profiler_md5", "R24_PROFILER"),
        ("prompt_md5", "R24_PROMPT"),
    ):
        path = os.environ.get(var)
        result[label] = md5_file(path) if path and Path(path).exists() else "missing"
    return result


def machine_time(session):
    start = re.search(r"R24-START (\d{2}:\d{2}:\d{2})", session)
    done = re.search(r"R24-ARMS-DONE (\d{2}:\d{2}:\d{2})", session)
    if not start or not done:
        return {
            "start": start.group(1) if start else "missing",
            "done": done.group(1) if done else "missing",
            "seconds": None,
        }

    def seconds(value):
        h, m, s = (int(x) for x in value.split(":"))
        return h * 3600 + m * 60 + s

    elapsed = seconds(done.group(1)) - seconds(start.group(1))
    if elapsed < 0:
        elapsed += 24 * 3600
    return {"start": start.group(1), "done": done.group(1), "seconds": elapsed}


def write_outputs(out, result, prov, session):
    result = dict(result)
    result["provenance"] = prov
    result["machine_time"] = machine_time(session)
    (out / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    plain = result.get("plain", {})
    profile = result.get("profile", {})
    timing = result.get("machine_time", {})
    lines = [
        "# ROUND 24 terminal",
        "",
        "Provenance: tool_md5={}; analyze_md5={}; flagfile_md5={}; wheel_so_md5={}; profiler_md5={}; prompt_md5={}. Configuration overrides=none.".format(
            prov.get("tool_md5", "missing"),
            prov.get("analyze_md5", "missing"),
            prov.get("flagfile_md5", "missing"),
            prov.get("wheel_so_md5", "missing"),
            prov.get("profiler_md5", "missing"),
            prov.get("prompt_md5", "missing"),
        ),
        "Machine time: start={}; done={}; seconds={}.".format(
            timing.get("start", "missing"),
            timing.get("done", "missing"),
            timing.get("seconds", "missing"),
        ),
        "WALL PAIR: plain_median_ms={:.3f}; profile_median_ms={:.3f}; accepted_ms={:.3f}; floor_ms={:.2f}; reproduction={}.".format(
            plain.get("median_ms", 0),
            profile.get("median_ms", 0),
            ACCEPTED_MS,
            FLOOR_MS,
            result.get("reproduction", False),
        ),
        "SHA PAIR: match={}; prompt_sha_match={}.".format(
            result.get("sha_pair_match", False), result.get("prompt_sha_match", False)
        ),
        "PROFILER: status={}; csv_rows={}; selected_kernel_rows={}. The support banner is in session.log.".format(
            result.get("status", "UNKNOWN"),
            result.get("profiler", {}).get("csv_rows", 0),
            result.get("profiler", {}).get("selected_kernel_rows", 0),
        ),
        "COVERAGE: ratio={}; band=0.85-1.0; status={}.".format(
            result.get("coverage", {}).get("ratio", "missing"),
            result.get("status", "UNKNOWN"),
        ),
        "PLAIN_REPS walls_ms={}.".format(plain.get("walls_ms", [])),
        "PROFILE_REPS walls_ms={}.".format(profile.get("walls_ms", [])),
    ]
    if result.get("status") == "PARTITION":
        for name, row in result.get("classes", {}).items():
            lines.append(
                "CLASS %s gpu_ms=%.3f launches=%d share_ratio=%.6f."  # noqa: UP031
                % (name, row["gpu_ms"], row["launches"], row["share_ratio"])
            )
        for row in result.get("kernels", []):
            lines.append(
                "KERNEL %s launches=%d gpu_ms=%.3f share_ratio=%.6f."  # noqa: UP031
                % (row["kernel"], row["launches"], row["gpu_ms"], row["share_ratio"])
            )
    else:
        lines.append(
            "PARTITION: status={}; no class rollup published.".format(
                result.get("status", "UNKNOWN")
            )
        )
        if result.get("error"):
            lines.append("INSTRUMENT ERROR: {}.".format(result["error"]))
    lines.append("No PR, no battery, and no mistral re-run.")
    (out / "terminal.md").write_text("\n".join(lines) + "\n")


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: r24_analyze.py RAW_OUT_DIR")
    out = Path(sys.argv[1])
    plain = json.loads((out / "plain.json").read_text())
    profile = json.loads((out / "profile.json").read_text())
    session_path = out / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    prov = provenance()
    plain_steady = plain["steady"]
    profile_steady = profile["steady"]
    result = {
        "status": "INSTRUMENT_FINDING",
        "plain": {
            "median_ms": plain_steady["median_ms"],
            "spread_ms": plain_steady["spread_ms"],
            "walls_ms": plain_steady["walls_ms"],
        },
        "profile": {
            "median_ms": profile_steady["median_ms"],
            "spread_ms": profile_steady["spread_ms"],
            "walls_ms": profile_steady["walls_ms"],
        },
        "reproduction": abs(plain_steady["median_ms"] - ACCEPTED_MS) <= FLOOR_MS,
        "sha_pair_match": len(plain["reps"]) == len(profile["reps"])
        and all(
            a["stream_sha"] == b["stream_sha"]
            for a, b in zip(plain["reps"], profile["reps"])
        ),
        "prompt_sha_match": plain["prompt_sha256"] == profile["prompt_sha256"],
        "profiler": {},
        "coverage": {},
    }
    try:
        trace_roots = (out.parent / "profile_trace", out / "profile_trace")
        csv_paths = sorted(
            {path for root in trace_roots for path in root.rglob("*_kernel_trace.csv")}
        )
        if len(csv_paths) != 1:
            result["status"] = "PROFILER_UNSUPPORTED"
            result["error"] = "expected one kernel trace CSV, found %d" % len(csv_paths)  # noqa: UP031
            write_outputs(out, result, prov, session)
            return
        csv_path = csv_paths[0]
        steady = [r for r in profile["reps"] if not r["cold"]]
        rows_by_rep = {r["rep"]: [] for r in steady}
        csv_rows = 0
        with csv_path.open(errors="replace", newline="") as f:
            for row in csv.DictReader(f):
                csv_rows += 1
                if row.get("Kind") != "KERNEL_DISPATCH":
                    continue
                start = int(row["Start_Timestamp"])
                end = int(row["End_Timestamp"])
                for rec in steady:
                    if rec["start_ns"] <= start <= rec["end_ns"]:
                        rows_by_rep[rec["rep"]].append((row, start, end))
                        break
        kernels = defaultdict(lambda: {"launches": 0, "gpu_ns": 0})
        classes = defaultdict(lambda: {"launches": 0, "gpu_ns": 0})
        rep_rows = []
        selected = 0
        total_gpu_ns = 0
        for rec in steady:
            rep_gpu_ns = 0
            rep_launches = 0
            for row, start, end in rows_by_rep[rec["rep"]]:
                name = row.get("Kernel_Name") or "(unnamed)"
                duration = max(0, end - start)
                kernels[name]["launches"] += 1
                kernels[name]["gpu_ns"] += duration
                cls = class_for(name)
                classes[cls]["launches"] += 1
                classes[cls]["gpu_ns"] += duration
                rep_gpu_ns += duration
                rep_launches += 1
                selected += 1
                total_gpu_ns += duration
            rep_wall_ms = rec["wall_ms"]
            rep_rows.append(
                {
                    "rep": rec["rep"],
                    "wall_ms": rep_wall_ms,
                    "gpu_ms": rep_gpu_ns / 1e6,
                    "launches": rep_launches,
                    "coverage_ratio": (
                        (rep_gpu_ns / 1e6) / rep_wall_ms if rep_wall_ms else None
                    ),
                }
            )
        wall_total_ms = sum(r["wall_ms"] for r in steady)
        gpu_total_ms = total_gpu_ns / 1e6
        coverage_ratio = gpu_total_ms / wall_total_ms if wall_total_ms else None
        coverage_ok = (
            coverage_ratio is not None and COVERAGE_LO <= coverage_ratio <= COVERAGE_HI
        )
        result["profiler"] = {
            "csv": str(csv_path),
            "csv_rows": csv_rows,
            "selected_kernel_rows": selected,
        }
        result["coverage"] = {
            "ratio": coverage_ratio,
            "band": [COVERAGE_LO, COVERAGE_HI],
            "ok": coverage_ok,
            "profile_wall_total_ms": wall_total_ms,
            "gpu_total_ms": gpu_total_ms,
            "rep_rows": rep_rows,
        }
        class_rows = {}
        for name, row in classes.items():
            class_rows[name] = {
                "gpu_ms": row["gpu_ns"] / 1e6,
                "launches": row["launches"],
                "share_ratio": (
                    (row["gpu_ns"] / 1e6) / wall_total_ms if wall_total_ms else None
                ),
            }
        combined_ns = classes["attention"]["gpu_ns"] + classes["cache_write"]["gpu_ns"]
        class_rows["attention_cache_write"] = {
            "gpu_ms": combined_ns / 1e6,
            "launches": classes["attention"]["launches"]
            + classes["cache_write"]["launches"],
            "share_ratio": (
                (combined_ns / 1e6) / wall_total_ms if wall_total_ms else None
            ),
        }
        kernel_rows = [
            {
                "kernel": name,
                "launches": row["launches"],
                "gpu_ms": row["gpu_ns"] / 1e6,
                "share_ratio": (
                    (row["gpu_ns"] / 1e6) / wall_total_ms if wall_total_ms else None
                ),
            }
            for name, row in sorted(
                kernels.items(), key=lambda item: (-item[1]["gpu_ns"], item[0])
            )
        ]
        if not coverage_ok:
            result["status"] = "INSTRUMENT_FINDING"
        elif not result["reproduction"]:
            result["status"] = "DIFFERENT_STATE"
        elif not result["sha_pair_match"] or not result["prompt_sha_match"]:
            result["status"] = "INSTRUMENT_FINDING"
            result["error"] = "plain and profiled stream SHA pairs differ"
        else:
            result["status"] = "PARTITION"
            result["classes"] = class_rows
            result["kernels"] = kernel_rows
            result["launch_count"] = selected
    except Exception as exc:  # noqa: BLE001
        result["status"] = "INSTRUMENT_FINDING"
        result["error"] = "{}: {}".format(
            type(exc).__name__,
            str(exc).replace("\n", " ")[:500],
        )
    write_outputs(out, result, prov, session)


if __name__ == "__main__":
    main()
