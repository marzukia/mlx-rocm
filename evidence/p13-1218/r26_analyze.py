#!/usr/bin/env python3
"""ROUND 26 offline per-class replay analysis and amended reads."""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

EXPECTED_SO_MD5 = "7f741814096164ab1883328c11882965"
LAYER_COUNT = 32
LAYER_COST_MS = 4.5413
C_RELATIVE_SE = 0.001885
COVERAGE_PERCENT = 94.4


def md5_file(path):
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance():
    result = {}
    for label, var in (
        ("extract_md5", "R26_EXTRACT"),
        ("replay_md5", "R26_REPLAY"),
        ("analyze_md5", "R26_ANALYZE"),
        ("wheel_so_md5", "R26_SO"),
    ):
        path = os.environ.get(var)
        result[label] = md5_file(path) if path and Path(path).exists() else "missing"
    return result


def machine_time(session):
    start = re.search(r"R26-START (\d{2}:\d{2}:\d{2})", session)
    done = re.search(r"R26-ARMS-DONE (\d{2}:\d{2}:\d{2})", session)
    if not start or not done:
        return {"start": "missing", "done": "missing", "seconds": None}

    def seconds(value):
        h, m, s = (int(x) for x in value.split(":"))
        return h * 3600 + m * 60 + s

    elapsed = seconds(done.group(1)) - seconds(start.group(1))
    if elapsed < 0:
        elapsed += 24 * 3600
    return {"start": start.group(1), "done": done.group(1), "seconds": elapsed}


def class_result_path(out, class_index, mode, label):
    suffix = "_" + label if label else ""
    return out / ("class_%d_%s%s.json" % (class_index, mode, suffix))  # noqa: UP031


def retention_evidence(out):
    evidence = {}
    for label in ("candidate_ip_single", "candidate_ip_per_launch"):
        path = out / (f"class_3_smoke_{label}.json")
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            evidence[label] = {"status": "ERROR", "error": str(exc)}
            continue
        evidence[label] = {
            "status": "OK" if data.get("valid") is True else "VOID",
            "release_per_launch": data.get("release_per_launch"),
            "launch_limit": data.get("launch_limit"),
            "reps": data.get("reps", []),
        }
    return evidence


def write_outputs(out, result, prov, session):
    result = dict(result)
    result["retention_arms"] = retention_evidence(out)
    result["provenance"] = prov
    result["machine_time"] = machine_time(session)
    (out / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    timing = result["machine_time"]
    lines = [
        "# ROUND 26 terminal",
        "",
        "Provenance: extract_md5={}; replay_md5={}; analyze_md5={}; wheel_so_md5={}. Configuration overrides=none.".format(
            prov.get("extract_md5", "missing"),
            prov.get("replay_md5", "missing"),
            prov.get("analyze_md5", "missing"),
            prov.get("wheel_so_md5", "missing"),
        ),
        "Machine time: start={}; done={}; seconds={}.".format(
            timing["start"], timing["done"], timing["seconds"]
        ),
        "SHAPE DIGEST: {}. Closure: 31+31+32+31=125 launches per rep; layer count=32.".format(
            result.get("shape_list_digest_sha256", "missing")
        ),
    ]
    for label, arm in result.get("retention_arms", {}).items():
        lines.append(
            "RETENTION ARM label={} status={} release_per_launch={} launch_limit={}.".format(
                label,
                arm.get("status"),
                arm.get("release_per_launch"),
                arm.get("launch_limit"),
            )
        )
        for rep in arm.get("reps", []):
            lines.append(
                "RETENTION SAMPLE label=%s rep=%d live_with_outputs_bytes=%s live_after_free_bytes=%s peak_after_free_bytes=%s cache_after_free_bytes=%s."  # noqa: UP031
                % (
                    label,
                    rep.get("rep"),
                    rep.get("live_with_outputs_bytes"),
                    rep.get("live_after_free_bytes"),
                    rep.get("peak_after_free_bytes"),
                    rep.get("cache_after_free_bytes"),
                )
            )
    for row in result.get("classes", []):
        if row.get("status") != "OK":
            lines.append(
                "CLASS index=%d status=%s error=%s."  # noqa: UP031
                % (
                    row.get("class_index", "missing"),
                    row.get("status"),
                    row.get("error", "none"),
                )
            )
            continue
        lines.append(
            "CLASS index=%d status=OK M=%d N=%d K=%d launches_per_rep=%d launches_per_layer=%.6f allocation_bytes=%d median_full_list_ms=%.6f spread_full_list_ms=%.6f per_launch_ms=%.6f weighted_per_layer_ms=%.6f."  # noqa: UP031
            % (
                row["class_index"],
                row["M"],
                row["N"],
                row["K"],
                row["launches_per_rep"],
                row["launches_per_layer"],
                row["allocation_bytes"],
                row["median_full_list_ms"],
                row["spread_full_list_ms"],
                row["per_launch_ms"],
                row["weighted_per_layer_ms"],
            )
        )
        lines.append(
            "RETENTION class_index=%d release_per_launch=%s launch_limit=%s live_with_outputs_bytes=%s live_after_free_bytes=%s."  # noqa: UP031
            % (
                row["class_index"],
                row.get("release_per_launch"),
                row.get("launch_limit"),
                row.get("live_with_outputs_bytes"),
                row.get("live_after_free_bytes"),
            )
        )
        lines.append(
            "DEGENERACY class_index=%d flops_per_launch_gflops=%.3f implied_dense_tflops_per_s=%.3f."  # noqa: UP031
            % (
                row["class_index"],
                row["flops_per_launch_gflops"],
                row["implied_dense_tflops_per_s"],
            )
        )
    if "weighted_per_layer_ms" in result:
        lines.append(
            "WEIGHTED SUM: X_ms_per_layer={:.6f}; full_list_sum_ms={:.6f}; full_list_sum_div_32_ms={:.6f}; unit_crosscheck_ok={}; units=ms/layer-equivalent.".format(
                result["weighted_per_layer_ms"],
                result["full_list_sum_ms"],
                result["full_list_sum_div_32_ms"],
                result["unit_crosscheck_ok"],
            )
        )
    lines.append(
        f"COVERAGE: classes_cover={COVERAGE_PERCENT:.1f}% of layer multiply-add mass; a read-(a) result prices the whole layer with this disclosure."
    )
    lines.append(
        "READ: status={}; X_ms_per_layer={}; C_ms_per_layer={:.4f}; ratio={}; read={}; action={}.".format(
            result.get("status", "UNKNOWN"),
            result.get("weighted_per_layer_ms", "missing"),
            LAYER_COST_MS,
            result.get("ratio", "missing"),
            result.get("read", "NONE"),
            result.get("action", "none"),
        )
    )
    if result.get("non_separation"):
        lines.append(
            "NON_SEPARATION: replay accounts for the whole layer wall; cannot separate matmul from the rest; treated as read (a)."
        )
    if result.get("error"):
        lines.append(
            "INSTRUMENT ERROR: {}; differing fields={}.".format(
                result["error"], result.get("differing_fields", [])
            )
        )
    lines.append(
        "DENSE READ ASSUMPTION: dense bfloat16 full-width weights match the cached dequant read for phi4-mini q8full; packed-weight reads are not reproduced. See r26_root_read.md."
    )
    lines.append(
        "No speed sentence and no anchor percentage. No PR, no battery, no mistral re-run, and no answer-key rows."
    )
    (out / "terminal.md").write_text("\n".join(lines) + "\n")


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: r26_analyze.py RAW_OUT_DIR")
    out = Path(sys.argv[1])
    session_path = out / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    prov = provenance()
    shape_path = out / "shape_list.json"
    if not shape_path.exists():
        write_outputs(
            out,
            {"status": "RUN_FAILED", "error": "missing shape_list.json"},
            prov,
            session,
        )
        return
    shape = json.loads(shape_path.read_text())
    canonical = json.dumps(
        shape["classes"], sort_keys=True, separators=(",", ":")
    ).encode()
    if hashlib.sha256(canonical).hexdigest() != shape["shape_list_digest_sha256"]:
        write_outputs(
            out,
            {"status": "INSTRUMENT_VOID", "error": "shape-list digest mismatch"},
            prov,
            session,
        )
        return
    if os.environ.get("R26_ROUTE_CLOSED") == "1":
        write_outputs(
            out,
            {
                "status": "ROUTE_CLOSED",
                "read": "TOKEN_LENGTH_FIT_NEXT",
                "action": "replay route closed; token-length scaling fit replaces it",
                "shape_list_digest_sha256": shape["shape_list_digest_sha256"],
                "error": "both candidate discriminators failed",
            },
            prov,
            session,
        )
        return
    ordered = sorted(
        enumerate(shape["classes"]),
        key=lambda item: item[1]["M"] * item[1]["N"] * item[1]["K"],
    )
    classes = []
    differing = []
    valid = True
    for _position, (class_index, row) in enumerate(ordered):
        smoke_path = class_result_path(
            out, class_index, "smoke", os.environ.get("R26_SMOKE_LABEL", "")
        )
        timed_path = class_result_path(
            out, class_index, "timed", os.environ.get("R26_TIMED_LABEL", "")
        )
        detail = {
            "class_index": class_index,
            "M": row["M"],
            "N": row["N"],
            "K": row["K"],
            "launches_per_rep": row["launches_per_rep"],
            "launches_per_layer": row["launches_per_layer"],
            "status": "MISSING",
            "error": "none",
        }
        if not smoke_path.exists() or not timed_path.exists():
            detail["error"] = "missing smoke or timed result"
            classes.append(detail)
            valid = False
            differing.append("class %d missing result" % class_index)  # noqa: UP031
            continue
        smoke = json.loads(smoke_path.read_text())
        timed = json.loads(timed_path.read_text())
        checks = {
            "class index": smoke.get("class_index") == class_index
            and timed.get("class_index") == class_index,
            "shape digest": smoke.get("shape_list_digest_sha256")
            == shape["shape_list_digest_sha256"]
            and timed.get("shape_list_digest_sha256")
            == shape["shape_list_digest_sha256"],
            "wheel": smoke.get("wheel_so_md5") == EXPECTED_SO_MD5
            and timed.get("wheel_so_md5") == EXPECTED_SO_MD5,
            "shape": smoke.get("shape") == row and timed.get("shape") == row,
            "smoke validity": smoke.get("valid") is True
            and smoke.get("steady", {}).get("n") == 1,
            "timed validity": timed.get("valid") is True
            and timed.get("steady", {}).get("n") == 9,
            "release mode": smoke.get("release_per_launch")
            == (os.environ.get("R26_SMOKE_LABEL") == "candidate_ip")
            and timed.get("release_per_launch")
            == (os.environ.get("R26_TIMED_LABEL") == "timed_per_launch"),
            "memory probes": all(
                all(
                    key in rep
                    for key in (
                        "live_with_outputs_bytes",
                        "live_after_free_bytes",
                        "peak_after_free_bytes",
                        "cache_after_free_bytes",
                    )
                )
                for result in (smoke, timed)
                for rep in result.get("reps", [])
            )
            and all(
                key in result.get("memory_after_alloc", {})
                for result in (smoke, timed)
                for key in ("active_bytes", "peak_bytes", "cache_bytes")
            ),
        }
        failed = [name for name, ok in checks.items() if not ok]
        if failed:
            detail["status"] = "VOID"
            detail["error"] = ",".join(failed)
            classes.append(detail)
            valid = False
            differing.extend("class %d %s" % (class_index, name) for name in failed)  # noqa: UP031
            continue
        median = timed["steady"]["median_ms"]
        launches = row["launches_per_rep"]
        per_launch = median / launches
        weighted = per_launch * row["launches_per_layer"]
        flops_per_launch = 2 * row["M"] * row["N"] * row["K"]
        implied_dense_tflops_per_s = flops_per_launch / (per_launch * 1e-3) / 1e12
        detail.update(
            {
                "status": "OK",
                "allocation_bytes": timed["allocation_bytes"]["total_bytes"],
                "median_full_list_ms": median,
                "spread_full_list_ms": timed["steady"]["spread_ms"],
                "per_launch_ms": per_launch,
                "weighted_per_layer_ms": weighted,
                "walls_ms": timed["steady"]["walls_ms"],
                "release_per_launch": timed.get("release_per_launch"),
                "launch_limit": timed.get("launch_limit"),
                "live_with_outputs_bytes": timed["reps"][-1].get(
                    "live_with_outputs_bytes"
                ),
                "live_after_free_bytes": timed["reps"][-1].get("live_after_free_bytes"),
                "flops_per_launch_gflops": flops_per_launch / 1e9,
                "implied_dense_tflops_per_s": implied_dense_tflops_per_s,
            }
        )
        classes.append(detail)
    if not valid:
        write_outputs(
            out,
            {
                "status": "INSTRUMENT_VOID",
                "shape_list_digest_sha256": shape["shape_list_digest_sha256"],
                "classes": classes,
                "error": "one or more classes failed smoke, timed, shape, wheel, or validity checks",
                "differing_fields": differing,
                "parameter_count_definition": shape.get(
                    "parameter_count_definition", ""
                ),
            },
            prov,
            session,
        )
        return
    weighted_values = [row["weighted_per_layer_ms"] for row in classes]
    full_values = [row["median_full_list_ms"] for row in classes]
    weighted_sum = sum(weighted_values)
    full_sum = sum(full_values)
    divided = full_sum / LAYER_COUNT
    unit_ok = abs(weighted_sum - divided) < 1e-6
    ratio = weighted_sum / LAYER_COST_MS
    result = {
        "status": "INSTRUMENT_VOID",
        "shape_list_digest_sha256": shape["shape_list_digest_sha256"],
        "classes": classes,
        "weighted_per_layer_ms": weighted_sum,
        "full_list_sum_ms": full_sum,
        "full_list_sum_div_32_ms": divided,
        "unit_crosscheck_ok": unit_ok,
        "ratio": ratio,
        "layer_cost_ms": LAYER_COST_MS,
        "layer_cost_relative_se": C_RELATIVE_SE,
        "coverage_percent": COVERAGE_PERCENT,
        "closure": "31+31+32+31=125",
        "parameter_count_definition": shape.get("parameter_count_definition", ""),
        "differing_fields": [],
    }
    if not unit_ok:
        result["error"] = (
            "weighted per-layer sum does not cross-check full-list sum / 32"
        )
        result["differing_fields"] = ["units"]
        write_outputs(out, result, prov, session)
        return
    if ratio > 1.10:
        result.update(
            {
                "read": "READ_E_INSTRUMENT_VOID",
                "action": "instrument VOID; differing field=standalone dense replay wall versus steady layer cost",
                "error": "standalone replay exceeds 1.10C",
                "differing_fields": ["standalone replay wall versus steady layer cost"],
            }
        )
    elif ratio > 1.00:
        result.update(
            {
                "status": "READ_D",
                "read": "READ_D_EQUAL_WITHIN_10_PERCENT",
                "action": "equal within 10%; disclose non-separation and treat as read (a)",
                "non_separation": True,
            }
        )
    elif ratio >= 0.90:
        result.update(
            {
                "status": "READ_A",
                "read": "READ_A_MATMUL_DOMINATED",
                "action": "quantized/dense matmul path is the campaign; milestone cut 17.9%; parity cut 35.1%",
            }
        )
    elif ratio >= 0.70:
        result.update(
            {
                "status": "READ_B",
                "read": "READ_B_PARTIALLY_MATMUL_BOUND",
                "action": "GEMM first; one layer-substitution run for residue 0.45-1.36 ms/layer",
            }
        )
    else:
        result.update(
            {
                "status": "READ_C",
                "read": "READ_C_NOT_MATMUL_BOUND",
                "action": "next instrument is a layer-substitution run at fixed L; no third profiler attempt",
            }
        )
    write_outputs(out, result, prov, session)


if __name__ == "__main__":
    main()
