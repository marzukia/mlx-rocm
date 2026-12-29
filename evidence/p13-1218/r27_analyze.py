#!/usr/bin/env python3
"""ROUND 27: compare five quantized arms with the accepted dense bank."""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

EXPECTED_SO_MD5 = "7f741814096164ab1883328c11882965"
LAYER_COST_MS = 4.5413


def md5_file(path):
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance():
    result = {}
    for label, var in (
        ("extract_md5", "R27_EXTRACT"),
        ("replay_md5", "R27_REPLAY"),
        ("analyze_md5", "R27_ANALYZE"),
        ("wheel_so_md5", "R27_SO"),
    ):
        path = os.environ.get(var)
        result[label] = md5_file(path) if path and Path(path).exists() else "missing"
    return result


def machine_time(session):
    start = re.search(r"R27-START (\d{2}:\d{2}:\d{2})", session)
    done = re.search(r"R27-ARMS-DONE (\d{2}:\d{2}:\d{2})", session)
    if not start or not done:
        return {"start": "missing", "done": "missing", "seconds": None}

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
    timing = result["machine_time"]
    lines = [
        "# ROUND 27 terminal",
        "",
        "Provenance: extract_md5={}; replay_md5={}; analyze_md5={}; wheel_so_md5={}.".format(
            prov.get("extract_md5"),
            prov.get("replay_md5"),
            prov.get("analyze_md5"),
            prov.get("wheel_so_md5"),
        ),
        "Machine time: start={}; done={}; seconds={}.".format(
            timing["start"], timing["done"], timing["seconds"]
        ),
        "SHAPE DIGEST: {}.".format(result.get("shape_list_digest_sha256", "missing")),
    ]
    for row in result.get("classes", []):
        if row.get("status") != "OK":
            lines.append(
                "CLASS index={} status={} error={}.".format(
                    row.get("class_index"), row.get("status"), row.get("error")
                )
            )
            continue
        for arm in ("dense_ref", "quantized_q4", "quantized_q4_default"):
            if arm not in row:
                continue
            item = row[arm]
            lines.append(
                "ARM class_index=%d arm=%s median_full_list_ms=%.6f spread_full_list_ms=%.6f per_launch_ms=%.6f allocation_bytes=%d live_with_outputs_bytes=%s live_after_free_bytes=%s active_after_alloc_bytes=%s."  # noqa: UP031
                % (
                    row["class_index"],
                    arm,
                    item["median_full_list_ms"],
                    item["spread_full_list_ms"],
                    item["per_launch_ms"],
                    item["allocation_bytes"],
                    item.get("live_with_outputs_bytes"),
                    item.get("live_after_free_bytes"),
                    item.get("active_after_alloc_bytes"),
                )
            )
        lines.append(
            "COMPARE class_index=%d quantized_over_dense=%.6f quantized_weighted_per_layer_ms=%.6f dense_weighted_per_layer_ms=%.6f."  # noqa: UP031
            % (
                row["class_index"],
                row["quantized_over_dense"],
                row["quantized_weighted_per_layer_ms"],
                row["dense_weighted_per_layer_ms"],
            )
        )
        lines.append(
            "DEGENERACY class_index=%d flops_per_launch_gflops=%.3f dense_implied_tflops_per_s=%.3f quantized_implied_tflops_per_s=%.3f."  # noqa: UP031
            % (
                row["class_index"],
                row["flops_per_launch_gflops"],
                row["dense_implied_tflops_per_s"],
                row["quantized_implied_tflops_per_s"],
            )
        )
    if "pin_comparison" in result:
        pin = result["pin_comparison"]
        lines.append(
            "PIN COMPARISON class_index=3 default_over_pin0={:.6f} slower_fraction={:.6f} status={} action={}.".format(
                pin["default_over_pin0"],
                pin["slower_fraction"],
                pin["status"],
                pin["action"],
            )
        )
    if "quantized_weighted_per_layer_ms" in result:
        lines.append(
            "WEIGHTED SUM: dense_ms_per_layer={:.6f} quantized_ms_per_layer={:.6f} layer_wall_ms={:.4f} unit_crosscheck_ok={}.".format(
                result["dense_weighted_per_layer_ms"],
                result["quantized_weighted_per_layer_ms"],
                LAYER_COST_MS,
                result["unit_crosscheck_ok"],
            )
        )
    lines.append(
        "READ: status={}; read={}; action={}.".format(
            result.get("status"), result.get("read"), result.get("action")
        )
    )
    if result.get("state_difference"):
        lines.append("STATE DIFFERENCE: {}.".format(result["state_difference"]))
    if result.get("error"):
        lines.append("INSTRUMENT ERROR: {}.".format(result["error"]))
    lines.append(
        "REFERENCE: dense values come from accepted r26a3 with pin=0; quantized arms use real q8full model weights re-quantized to affine 4-bit. Packed-weight engine reproduction is limited to the selected projections."
    )
    lines.append(
        "No anchor percentage, PR, merge, or graded-gain claim is made by this terminal."
    )
    (out / "terminal.md").write_text("\n".join(lines) + "\n")


def summary(data):
    steady = data["steady"]
    last = data["reps"][-1]
    memory = data.get("memory_after_alloc", {})
    return {
        "median_full_list_ms": steady["median_ms"],
        "spread_full_list_ms": steady["spread_ms"],
        "per_launch_ms": steady["median_ms"] / data["shape"]["launches_per_rep"],
        "allocation_bytes": data["allocation_bytes"]["total_bytes"],
        "live_with_outputs_bytes": last.get("live_with_outputs_bytes"),
        "live_after_free_bytes": last.get("live_after_free_bytes"),
        "active_after_alloc_bytes": memory.get("active_bytes"),
    }


def valid_data(data, row, shape, arm, pin):
    steady = data.get("steady", {})
    checks = {
        "valid": data.get("valid") is True,
        "arm": arm == "timed_unpinned" or data.get("arm") == arm,
        "wheel": data.get("wheel_so_md5") == EXPECTED_SO_MD5,
        "shape": data.get("shape") == row,
        "digest": data.get("shape_list_digest_sha256")
        == shape["shape_list_digest_sha256"],
        "steady": steady.get("n") == 9,
        "pin": data.get("pin_env") == pin,
    }
    if arm.startswith("quantized"):
        checks["memory"] = all(
            key in data.get("memory_after_alloc", {})
            for key in ("active_bytes", "peak_bytes", "cache_bytes")
        )
    return [name for name, ok in checks.items() if not ok]


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: r27_analyze.py RAW_OUT_DIR")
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
    dense_bank = Path(os.environ.get("R27_DENSE_BANK", ""))
    if not dense_bank.is_dir():
        write_outputs(
            out,
            {"status": "INSTRUMENT_VOID", "error": "R27_DENSE_BANK is missing"},
            prov,
            session,
        )
        return
    ordered = sorted(
        enumerate(shape["classes"]),
        key=lambda item: item[1]["M"] * item[1]["N"] * item[1]["K"],
    )
    classes = []
    invalid = []
    pin_comparison = None
    for _position, (class_index, row) in enumerate(ordered):
        detail = {"class_index": class_index, "status": "VOID", "error": "none"}
        dense_path = dense_bank / ("class_%d_timed_timed_unpinned.json" % class_index)  # noqa: UP031
        quant_path = out / ("class_%d_quantized_q4.json" % class_index)  # noqa: UP031
        try:
            dense_data = json.loads(dense_path.read_text())
            quant_data = json.loads(quant_path.read_text())
        except (OSError, ValueError) as exc:
            invalid.append("class %d read error: %s" % (class_index, exc))  # noqa: UP031
            classes.append(detail)
            continue
        failed = valid_data(dense_data, row, shape, "timed_unpinned", "0")
        failed += valid_data(quant_data, row, shape, "quantized_q4", "0")
        if failed:
            invalid.extend("class %d %s" % (class_index, name) for name in failed)  # noqa: UP031
            detail["error"] = ",".join(failed)
            classes.append(detail)
            continue
        dense = summary(dense_data)
        quant = summary(quant_data)
        dense["per_launch_ms"] = (
            dense_data["steady"]["median_ms"] / row["launches_per_rep"]
        )
        quant["per_launch_ms"] = (
            quant_data["steady"]["median_ms"] / row["launches_per_rep"]
        )
        detail.update(status="OK", error="none", dense_ref=dense, quantized_q4=quant)
        flops = 2 * row["M"] * row["N"] * row["K"]
        detail.update(
            quantized_over_dense=quant["median_full_list_ms"]
            / dense["median_full_list_ms"],
            quantized_weighted_per_layer_ms=quant["per_launch_ms"]
            * row["launches_per_layer"],
            dense_weighted_per_layer_ms=dense["per_launch_ms"]
            * row["launches_per_layer"],
            flops_per_launch_gflops=flops / 1e9,
            dense_implied_tflops_per_s=flops / (dense["per_launch_ms"] * 1e-3) / 1e12,
            quantized_implied_tflops_per_s=flops
            / (quant["per_launch_ms"] * 1e-3)
            / 1e12,
        )
        if class_index == 3:
            default_path = out / "class_3_quantized_q4_default.json"
            try:
                default_data = json.loads(default_path.read_text())
            except (OSError, ValueError) as exc:
                invalid.append(f"class 3 default arm read error: {exc}")
                detail["status"] = "VOID"
                detail["error"] = str(exc)
                classes.append(detail)
                continue
            default_failed = valid_data(
                default_data, row, shape, "quantized_q4_default", "default"
            )
            if default_failed:
                invalid.extend(f"class 3 default {name}" for name in default_failed)
                detail["status"] = "VOID"
                detail["error"] = ",".join(default_failed)
                classes.append(detail)
                continue
            default = summary(default_data)
            default["per_launch_ms"] = (
                default_data["steady"]["median_ms"] / row["launches_per_rep"]
            )
            detail["quantized_q4_default"] = default
            fraction = (
                default["median_full_list_ms"] - quant["median_full_list_ms"]
            ) / quant["median_full_list_ms"]
            pin_comparison = {
                "default_over_pin0": default["median_full_list_ms"]
                / quant["median_full_list_ms"],
                "slower_fraction": fraction,
                "status": (
                    "PIN_CANONICALIZATION_LIVE_CANDIDATE"
                    if fraction > 0.10
                    else "PIN_QUESTION_CLOSED"
                ),
                "action": (
                    "re-open paired test with numerical caveat priced in"
                    if fraction > 0.10
                    else "within 10 percent; pin question closed for this campaign"
                ),
            }
        classes.append(detail)
    if invalid or any(row["status"] != "OK" for row in classes):
        write_outputs(
            out,
            {
                "status": "INSTRUMENT_VOID",
                "shape_list_digest_sha256": shape["shape_list_digest_sha256"],
                "classes": classes,
                "error": ";".join(invalid) or "one or more classes invalid",
            },
            prov,
            session,
        )
        return
    dense_sum = sum(row["dense_weighted_per_layer_ms"] for row in classes)
    quant_sum = sum(row["quantized_weighted_per_layer_ms"] for row in classes)
    dense_full = sum(row["dense_ref"]["median_full_list_ms"] for row in classes) / 32
    quant_full = sum(row["quantized_q4"]["median_full_list_ms"] for row in classes) / 32
    unit_ok = abs(dense_sum - dense_full) < 1e-6 and abs(quant_sum - quant_full) < 1e-6
    result = {
        "status": "INSTRUMENT_VOID",
        "shape_list_digest_sha256": shape["shape_list_digest_sha256"],
        "classes": classes,
        "dense_weighted_per_layer_ms": dense_sum,
        "quantized_weighted_per_layer_ms": quant_sum,
        "unit_crosscheck_ok": unit_ok,
        "pin_comparison": pin_comparison,
    }
    if not unit_ok:
        result["error"] = "weighted sum does not cross-check full-list sum / 32"
    elif quant_sum > LAYER_COST_MS:
        result.update(
            status="INSTRUMENT_NOT_COMPARABLE",
            read="READ_C_INSTRUMENT_NOT_COMPARABLE",
            action="instruments are not comparable; name the differing state before interpretation",
            state_difference="quantized packed-weight allocation and dequant-cache state versus the accepted dense bank; per-arm active, peak, and cache bytes are banked",
        )
    elif 3.4 <= quant_sum <= 4.5:
        result.update(
            status="READ_A",
            read="QUANTIZED_PATH_IS_LAYER_WALL",
            action="campaign is the quantized path overhead; price against 0.84 ms/layer",
        )
    elif quant_sum < 2.6:
        result.update(
            status="READ_B",
            read="NON_MATMUL_RESIDUE",
            action="next round splits attention, norms, rope, and cache-write residue",
        )
    else:
        result["error"] = "quantized per-layer sum is in an unruled band"
    write_outputs(out, result, prov, session)


if __name__ == "__main__":
    main()
