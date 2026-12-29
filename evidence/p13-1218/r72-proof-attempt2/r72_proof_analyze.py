#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path


def load_arm(root, face, arm):
    directory = root / f"{face}-{arm}-process1-raw"
    payloads = list(directory.glob("*.json"))
    if not payloads:
        raise RuntimeError(f"missing payload for {face} {arm}")
    payload = json.loads(payloads[0].read_text())
    log_path = root / f"{face}-{arm}-process1-run.log"
    log = log_path.read_text(errors="replace") if log_path.exists() else ""
    rc_path = root / f"{face}-{arm}-process1-run.rc"
    rc = int(rc_path.read_text().strip()) if rc_path.exists() else None
    return {"payload": payload, "log": log, "rc": rc}


def output(payload):
    gate = payload.get("output_gate", {})
    one = gate.get("identity_1token", {})
    eight = gate.get("identity_8token", {})
    return {
        "tokens": gate.get("generated_token_ids") or eight.get("generated_token_ids"),
        "stream": gate.get("stream_sha") or eight.get("stream_sha"),
        "logits": gate.get("logits_sha256") or eight.get("logits_sha256"),
        "one_stream": one.get("stream_sha"),
    }


def steady(payload):
    return [
        r for r in payload.get("reps", []) if not r.get("cold") and not r.get("error")
    ]


def main():
    root = Path(sys.argv[1]).resolve()
    face = sys.argv[2]
    board = load_arm(root, face, "board")
    candidate = load_arm(root, face, "candidate")
    bp = board["payload"]
    cp = candidate["payload"]
    bo = output(bp)
    co = output(cp)
    errors = []
    for arm, item in (("board", board), ("candidate", candidate)):
        payload = item["payload"]
        if item["rc"] != 0:
            errors.append(f"{arm}_rc={item['rc']}")
        if payload.get("valid") is not True:
            errors.append(f"{arm}_valid=false")
        if payload.get("complete") is not True:
            errors.append(f"{arm}_complete=false")
        if payload.get("counter_layout_valid") is not True:
            errors.append(f"{arm}_counter_layout=false")
    for field in ("tokens", "stream", "logits", "one_stream"):
        if bo[field] is None or co[field] is None or bo[field] != co[field]:
            errors.append(f"output_mismatch_{field}")
    result = {
        "face": face,
        "status": "R72_G1_G2_PASS" if not errors else "R72_G1_G2_FAIL",
        "wall_scored": False,
        "errors": errors,
        "board": {"rc": board["rc"], "output": bo, "wheel_md5": bp.get("wheel_so_md5")},
        "candidate": {
            "rc": candidate["rc"],
            "output": co,
            "wheel_md5": cp.get("wheel_so_md5"),
        },
    }
    if face == "phi4-mini":
        for arm, payload in (("board", bp), ("candidate", cp)):
            records = steady(payload)
            good = bool(records) and all(
                r.get("hits") == 125
                and r.get("inserts") == 0
                and r.get("cache_peak") == 6272581632
                for r in records
            )
            result[f"{arm}_phi4_counters"] = {
                "steady_reps": len(records),
                "pass": good,
                "hits": sorted({r.get("hits") for r in records}),
                "inserts": sorted({r.get("inserts") for r in records}),
                "cache_peak": sorted({r.get("cache_peak") for r in records}),
            }
            if not good:
                errors.append(f"{arm}_phi4_counters")
    elif face == "mistral-7b":
        records = steady(cp)
        resident_zero = bool(records) and all(
            r.get("resident_entries") == 0 and r.get("resident_bytes") == 0
            for r in records
        )
        tile = re.search(
            r"\[qmm-packed-read\] tile=64x64 bits=4 packed_input_bytes=2048 f16_output_bytes=8192",
            candidate["log"],
        )
        final_buffer = re.search(
            r"\[qmm-packed-read\] final_buffer_count=(\d+)", candidate["log"]
        )
        tiles = re.search(r"packed_read_tiles=(\d+)", candidate["log"])
        packed_bytes = cp.get("packed_model_file_bytes")
        result["over_cap_proof"] = {
            "steady_reps": len(records),
            "resident_zero": resident_zero,
            "resident_entries": sorted({r.get("resident_entries") for r in records}),
            "resident_bytes": sorted({r.get("resident_bytes") for r in records}),
            "cache_peak_historical": sorted({r.get("cache_peak") for r in records}),
            "scratch_uses": sorted({r.get("scratch_uses") for r in records}),
            "scratch_pool_bytes": sorted(
                {r.get("scratch_pool_bytes") for r in records}
            ),
            "scratch_bytes_peak": sorted(
                {r.get("scratch_bytes_peak") for r in records}
            ),
            "tile_proof": bool(tile),
            "final_buffer_count": int(final_buffer.group(1)) if final_buffer else None,
            "packed_read_tiles": int(tiles.group(1)) if tiles else None,
            "packed_model_file_bytes": packed_bytes,
        }
        if not resident_zero:
            errors.append("over_cap_residency_nonzero")
        if not tile:
            errors.append("tile_proof_missing")
        if not final_buffer or final_buffer.group(1) != "3":
            errors.append("final_buffer_proof_missing")
        if not tiles or int(tiles.group(1)) <= 0:
            errors.append("packed_read_tiles_missing")
        if packed_bytes != 4077395968:
            errors.append("packed_model_file_bytes_mismatch")
        if any(r.get("scratch_uses", 0) <= 0 for r in records):
            errors.append("scratch_uses_missing")
    result["status"] = "R72_G1_G2_PASS" if not errors else "R72_G1_G2_FAIL"
    result["errors"] = errors
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        print(
            json.dumps(
                {
                    "status": "R72_G1_G2_FAIL",
                    "errors": [f"{type(exc).__name__}: {exc}"],
                },
                indent=2,
            )
        )
        sys.exit(1)
