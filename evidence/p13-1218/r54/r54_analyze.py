#!/usr/bin/env python3
"""Offline R54 gates, per-rep normalization, and pre-registered reads."""

import csv
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

EXPECTED_SO = "7f741814096164ab1883328c11882965"
FACES = {
    "phi4-mini": {
        "prompt_tokens": 978,
        "prompt_sha256": "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da",
    },
    "mistral-7b": {
        "prompt_tokens": 1079,
        "prompt_sha256": "69095c639045b164f4e2e1cc7b82f050c28bf1057d9dc847abfadebeba38378e",
    },
}
SELECTED_FACES = os.environ.get("R54_FACES", "").split()
if SELECTED_FACES:
    FACES = {name: FACES[name] for name in SELECTED_FACES}


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def class_for(name):
    lowered = name.lower()
    if any(token in lowered for token in ("sdpa", "attention", "flash", "logsumexp")):
        return "attention"
    if any(
        token in lowered
        for token in ("dequant", "copy_", "copybuffer", "slice_", "gather_", "staging")
    ):
        return "dequant_staging"
    if any(
        token in lowered
        for token in ("qmv", "qmm", "quantized", "matmul", "gemm", "cijk", "gemv")
    ):
        return "matrix_dense"
    return "other"


def duration_ms(row):
    return max(0, int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6


def read_trace(path):
    rows = []
    with path.open(errors="replace", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(row)
    return rows


def session_time(session):
    start = re.search(r"R54-START (\S+)", session)
    done = re.search(r"R54-(?:ARMS-)?DONE (\S+)", session)
    if not start or not done:
        return {
            "start": start.group(1) if start else "missing",
            "done": done.group(1) if done else "missing",
            "seconds": None,
        }

    def parse(value):
        return datetime.fromisoformat(value.replace("Z", "+00:00"))

    try:
        seconds = (parse(done.group(1)) - parse(start.group(1))).total_seconds()
    except ValueError:
        seconds = None
    return {"start": start.group(1), "done": done.group(1), "seconds": seconds}


def counters(record):
    return {
        key: record.get(key)
        for key in (
            "hits",
            "inserts",
            "evictions",
            "cache_peak",
            "cap",
            "effective_cap",
        )
    }


def kernel_rows_for_rep(rows, record):
    selected = []
    for row in rows:
        if row.get("Kind") != "KERNEL_DISPATCH":
            continue
        try:
            start = int(row["Start_Timestamp"])
        except (KeyError, ValueError):
            continue
        if record["start_ns"] <= start <= record["end_ns"]:
            selected.append(row)
    return selected


def summarize_rows(rows, c_ms):
    kernels = defaultdict(lambda: {"gpu_ms": 0.0, "launches": 0})
    classes = defaultdict(lambda: {"gpu_ms": 0.0, "launches": 0})
    for row in rows:
        name = row.get("Kernel_Name") or "(unnamed)"
        gpu_ms = duration_ms(row)
        cls = class_for(name)
        kernels[name]["gpu_ms"] += gpu_ms
        kernels[name]["launches"] += 1
        classes[cls]["gpu_ms"] += gpu_ms
        classes[cls]["launches"] += 1
    kernel_output = [
        {
            "kernel_name": name,
            "class": class_for(name),
            "gpu_ms": values["gpu_ms"],
            "share_of_unprofiled_C": values["gpu_ms"] / c_ms,
            "launches": values["launches"],
        }
        for name, values in sorted(
            kernels.items(), key=lambda item: (-item[1]["gpu_ms"], item[0])
        )
    ]
    class_output = [
        {
            "class": name,
            "gpu_ms": values["gpu_ms"],
            "share_of_unprofiled_C": values["gpu_ms"] / c_ms,
            "launches": values["launches"],
        }
        for name, values in sorted(
            classes.items(), key=lambda item: (-item[1]["gpu_ms"], item[0])
        )
    ]
    return kernel_output, class_output


def rollup(per_rep, key, rows_key):
    names = sorted({row[key] for rep in per_rep for row in rep[rows_key]})
    output = []
    for name in names:
        values = []
        for rep in per_rep:
            match = next((row for row in rep[rows_key] if row[key] == name), None)
            values.append(
                match
                if match is not None
                else {
                    key: name,
                    "gpu_ms": 0.0,
                    "share_of_unprofiled_C": 0.0,
                    "launches": 0,
                }
            )
        output.append(
            {
                key: name,
                "median_gpu_ms": statistics.median(row["gpu_ms"] for row in values),
                "median_share_of_unprofiled_C": statistics.median(
                    row["share_of_unprofiled_C"] for row in values
                ),
                "median_launches": statistics.median(row["launches"] for row in values),
            }
        )
    return sorted(
        output, key=lambda row: (-row["median_share_of_unprofiled_C"], row[key])
    )


def main():
    if len(sys.argv) != 6:
        raise SystemExit("usage: r54_analyze.py ATTEMPT_DIR REPO PROFILER SO PROMPT")
    attempt = Path(sys.argv[1])
    repo = Path(sys.argv[2])
    profiler = Path(sys.argv[3])
    so = Path(sys.argv[4])
    prompt = Path(sys.argv[5])
    raw = attempt / "raw"
    session_path = attempt / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    repo_head = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    result = {
        "status": "INSTRUMENT_FINDING",
        "partition_published": False,
        "errors": [],
        "faces": {},
        "machine_time": session_time(session),
        "provenance": {
            "repo_head": repo_head,
            "analyzer_repo_head": repo_head,
            "wheel_so_md5": md5_file(so),
            "profiler_md5": md5_file(profiler) if profiler.exists() else "missing",
            "probe_md5": md5_file(repo / "evidence/p13-1218/r54/r54_probe.py"),
            "analyzer_md5": md5_file(repo / "evidence/p13-1218/r54/r54_analyze.py"),
            "prompt_file_md5": md5_file(prompt),
            "profiler_support_banner_present": "rocprofv3" in session.lower(),
        },
        "pre_registered_reads": {},
        "target_pricing": {
            "phi4_required_savings_ms": 28.0,
            "mistral_required_savings_ms": 8.5,
            "speed_sentence": "NONE",
            "anchor_percentage": "NONE",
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
    if not result["provenance"]["profiler_support_banner_present"]:
        result["errors"].append("PROFILER_SUPPORT_BANNER_MISSING")
    for face, expected in FACES.items():
        face_result = {"errors": []}
        result["faces"][face] = face_result
        plain_path = raw / f"{face}-unprofiled.json"
        profile_path = raw / f"{face}-profiled.json"
        if not plain_path.exists():
            face_result["errors"].append("UNPROFILED_RESULT_MISSING")
            result["errors"].append(f"{face}:UNPROFILED_RESULT_MISSING")
            continue
        plain = json.loads(plain_path.read_text())
        face_result["plain_summary"] = {
            "valid": plain.get("valid"),
            "complete": plain.get("complete"),
            "steady": plain.get("steady"),
            "wall_gate": plain.get("wall_gate"),
            "prompt_sha256": plain.get("prompt_sha256"),
            "wheel_so_md5": plain.get("wheel_so_md5"),
        }
        if plain.get("error"):
            face_result["errors"].append(f"UNPROFILED_ERROR:{plain['error']}")
        for record in plain.get("reps", []):
            if record.get("error"):
                face_result["errors"].append(
                    f"REP_{record.get('rep')}:UNPROFILED_ERROR:{record['error']}"
                )
        if not profile_path.exists():
            face_result["errors"].append("PROFILED_ARM_NOT_RUN")
            result["errors"].append(f"{face}:PROFILED_ARM_NOT_RUN")
            continue
        profiled = json.loads(profile_path.read_text())
        face_result["profiled_summary"] = {
            "valid": profiled.get("valid"),
            "complete": profiled.get("complete"),
            "steady": profiled.get("steady"),
            "prompt_sha256": profiled.get("prompt_sha256"),
            "wheel_so_md5": profiled.get("wheel_so_md5"),
        }
        arm_repo_head = plain.get("repo_head")
        for label, payload in (("unprofiled", plain), ("profiled", profiled)):
            if payload.get("wheel_so_md5") != EXPECTED_SO:
                face_result["errors"].append(f"{label}:WHEEL_MD5_MISMATCH")
            if (
                payload.get("prompt_tokens") != expected["prompt_tokens"]
                or payload.get("prompt_sha256") != expected["prompt_sha256"]
            ):
                face_result["errors"].append(f"{label}:PROMPT_HASH_MISMATCH")
            if payload.get("repo_head") != arm_repo_head:
                face_result["errors"].append(f"{label}:REPO_HEAD_MISMATCH")
            if (
                not payload.get("complete")
                or not payload.get("stream_stable")
                or not payload.get("counter_layout_valid")
            ):
                face_result["errors"].append(f"{label}:ARM_VALIDITY_FAIL")
        if not plain.get("wall_gate", {}).get("pass"):
            face_result["errors"].append("UNPROFILED_WALL_GATE_FAIL")
        csv_paths = sorted((attempt / "profile" / face).rglob("*_kernel_trace.csv"))
        if len(csv_paths) != 1:
            face_result["errors"].append(f"PROFILER_CSV_COUNT_{len(csv_paths)}")
            result["errors"].append(f"{face}:PROFILER_CSV_COUNT_{len(csv_paths)}")
            continue
        csv_path = csv_paths[0]
        rows = read_trace(csv_path)
        kernel_rows = [row for row in rows if row.get("Kind") == "KERNEL_DISPATCH"]
        face_result["profiler"] = {
            "csv": str(csv_path),
            "csv_rows": len(rows),
            "kernel_rows": len(kernel_rows),
            "csv_md5": md5_file(csv_path),
        }
        if not kernel_rows:
            face_result["errors"].append("PROFILER_ZERO_ROWS")
            result["errors"].append(f"{face}:PROFILER_ZERO_ROWS")
            continue
        plain_by_rep = {record["rep"]: record for record in plain.get("reps", [])}
        per_rep = []
        for profile_record in profiled.get("reps", []):
            if profile_record.get("cold"):
                continue
            rep = profile_record["rep"]
            plain_record = plain_by_rep.get(rep)
            if plain_record is None:
                face_result["errors"].append(
                    f"REP_{rep}:UNPROFILED_COUNTERPART_MISSING"
                )
                continue
            if profile_record.get("stream_sha") != plain_record.get("stream_sha"):
                face_result["errors"].append(f"REP_{rep}:OUTPUT_STREAM_MISMATCH")
            selected = kernel_rows_for_rep(kernel_rows, profile_record)
            if not selected:
                face_result["errors"].append(f"REP_{rep}:PROFILER_ZERO_ROWS")
                continue
            c_ms = plain_record["wall_ms"]
            kernels, classes = summarize_rows(selected, c_ms)
            gpu_ms = sum(row["gpu_ms"] for row in kernels)
            per_rep.append(
                {
                    "rep": rep,
                    "C_unprofiled_wall_ms": c_ms,
                    "profiled_wall_ms": profile_record["wall_ms"],
                    "gpu_ms": gpu_ms,
                    "coverage_ratio": (
                        gpu_ms / profile_record["wall_ms"]
                        if profile_record["wall_ms"]
                        else None
                    ),
                    "unprofiled_counters": counters(plain_record),
                    "profiled_counters": counters(profile_record),
                    "kernel_rows": kernels,
                    "class_rows": classes,
                }
            )
        face_result["per_rep"] = per_rep
        if not per_rep:
            face_result["errors"].append("NO_NORMALIZED_REPS")
            result["errors"].append(f"{face}:NO_NORMALIZED_REPS")
            continue
        profiled_wall_total = sum(rep["profiled_wall_ms"] for rep in per_rep)
        gpu_total = sum(rep["gpu_ms"] for rep in per_rep)
        coverage_ratio = (
            gpu_total / profiled_wall_total if profiled_wall_total else None
        )
        coverage_ok = coverage_ratio is not None and 0.85 <= coverage_ratio <= 1.0
        face_result["coverage"] = {
            "ratio": coverage_ratio,
            "band": [0.85, 1.0],
            "ok": coverage_ok,
            "gpu_total_ms": gpu_total,
            "profiled_wall_total_ms": profiled_wall_total,
        }
        if not coverage_ok:
            face_result["errors"].append("COVERAGE_OUT_OF_BAND")
            result["errors"].append(f"{face}:COVERAGE_OUT_OF_BAND")
            continue
        face_result["class_rollup"] = rollup(per_rep, "class", "class_rows")
        face_result["kernel_rollup"] = rollup(per_rep, "kernel_name", "kernel_rows")
        face_result["rollup_total_share_of_unprofiled_C"] = statistics.median(
            rep["gpu_ms"] / rep["C_unprofiled_wall_ms"] for rep in per_rep
        )
    for face, face_result in result["faces"].items():
        for error in face_result.get("errors", []):
            result["errors"].append(f"{face}:{error}")
    if result["errors"]:
        result["status"] = "INSTRUMENT_FINDING"
        for face_result in result["faces"].values():
            face_result.pop("class_rollup", None)
            face_result.pop("kernel_rollup", None)
            face_result.pop("rollup_total_share_of_unprofiled_C", None)
    else:
        result["status"] = "PARTITION"
        result["partition_published"] = True
        reads = {}
        if "phi4-mini" in result["faces"]:
            phi4_classes = {
                row["class"]: row
                for row in result["faces"]["phi4-mini"]["class_rollup"]
            }
            reads["a_matrix_dense_60_percent_phi4"] = {
                "status": (
                    "FIRED"
                    if phi4_classes.get("matrix_dense", {}).get(
                        "median_share_of_unprofiled_C", 0
                    )
                    >= 0.60
                    else "NOT_FIRED"
                ),
                "target": "GEMM rate at M=977; price against 28.0 ms phi4 needs",
            }
        else:
            reads["a_matrix_dense_60_percent_phi4"] = {
                "status": "NOT_EVALUABLE",
                "reason": "phi4 face not selected",
            }
        dequant_hits = [
            face
            for face in FACES
            if any(
                row["class"] == "dequant_staging"
                and row["median_share_of_unprofiled_C"] >= 0.20
                for row in result["faces"][face]["class_rollup"]
            )
        ]
        reads["b_dequant_staging_20_percent"] = {
            "status": "FIRED" if dequant_hits else "NOT_FIRED",
            "faces": dequant_hits,
            "target": "full-width materialization / cache policy; price against 8.5 ms mistral needs",
        }
        attention_hits = [
            face
            for face in FACES
            if any(
                row["class"] == "attention"
                and row["median_share_of_unprofiled_C"] >= 0.20
                for row in result["faces"][face]["class_rollup"]
            )
        ]
        reads["c_attention_20_percent"] = {
            "status": "FIRED" if attention_hits else "NOT_FIRED",
            "faces": attention_hits,
            "target": "attention core candidate",
        }
        small_op_hits = []
        for face in FACES:
            face_result = result["faces"][face]
            no_class_20 = all(
                row["median_share_of_unprofiled_C"] < 0.20
                for row in face_result["class_rollup"]
            )
            if no_class_20 and face_result["rollup_total_share_of_unprofiled_C"] < 0.60:
                small_op_hits.append(face)
        reads["d_wide_small_op_launch_tax"] = {
            "status": "FIRED" if small_op_hits else "NOT_FIRED",
            "faces": small_op_hits,
            "target": "fusion / launch-count campaign",
        }
        reads["e_instrument_finding"] = {
            "status": "NOT_FIRED",
            "reason": "all wall and coverage gates passed",
        }
        result["pre_registered_reads"] = reads
    if result["errors"]:
        result["pre_registered_reads"] = {
            name: {"status": "NOT_EVALUABLE", "reason": "instrument gate failed"}
            for name in (
                "a_matrix_dense_60_percent_phi4",
                "b_dequant_staging_20_percent",
                "c_attention_20_percent",
                "d_wide_small_op_launch_tax",
                "e_instrument_finding",
            )
        }
        result["pre_registered_reads"]["e_instrument_finding"] = {
            "status": "FIRED",
            "errors": result["errors"],
        }
    (attempt / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# R54 bar experiment terminal",
        "",
        f"STATUS: {result['status']}; partition_published={result['partition_published']}.",
        f"MACHINE TIME: {json.dumps(result['machine_time'], sort_keys=True)}.",
        f"PROVENANCE: {json.dumps(result['provenance'], sort_keys=True)}.",
        f"ERRORS: {json.dumps(result['errors'])}.",
    ]
    for face, face_result in result["faces"].items():
        lines.append(
            f"FACE {face}: {json.dumps(face_result.get('plain_summary', {}), sort_keys=True)}"
        )
        if "coverage" in face_result:
            lines.append(
                f"COVERAGE {face}: {json.dumps(face_result['coverage'], sort_keys=True)}"
            )
        if "class_rollup" in face_result:
            for row in face_result["class_rollup"]:
                lines.append(f"CLASS {face} {json.dumps(row, sort_keys=True)}")
        else:
            lines.append(f"PARTITION {face}: NOT_PUBLISHED")
    lines.append(
        f"READS: {json.dumps(result['pre_registered_reads'], sort_keys=True)}."
    )
    lines.append(
        "No speed sentence, anchor percentage, PR, answer-key change, or engine change is published."
    )
    (attempt / "terminal.md").write_text("\n".join(lines) + "\n")
    return 0 if result["status"] == "PARTITION" else 2


if __name__ == "__main__":
    sys.exit(main())
