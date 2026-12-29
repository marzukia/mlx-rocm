#!/usr/bin/env python3
"""Compare R427/R426 face medians with the accepted R309 3-SEM bands."""

import json
import os
import statistics
import sys
from pathlib import Path

FACES = (
    "phi4-mini",
    "gemma-4-e4b",
    "llama31-8b",
    "nemotron-e4b",
    "qwen35-4b",
    "llama32-3b",
    "mistral-7b",
)
EXPECTED_LOGITS = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
EXPECTED_STREAM_PREFIX = "adc48af7"


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r427_finalize.py BOARD_OUT ACCEPTED_RAW_DIR")
    out = Path(sys.argv[1])
    accepted_dir = Path(sys.argv[2])
    raw = out / "raw"
    expected_wheel = os.environ["R427_EXPECTED_WHEEL"]
    reference_wheel = os.environ.get(
        "R427_REFERENCE_WHEEL", "30e465268d539206082cfb8a48d07702"
    )
    digest_event = os.environ.get("R427_DIGEST_EVENT") == "1"
    rows = []
    for face in FACES:
        accepted = json.loads((accepted_dir / f"{face}.json").read_text())
        current = json.loads((raw / f"{face}.json").read_text())
        walls = accepted["steady"]["walls_ms"]
        sem = statistics.stdev(walls) / (len(walls) ** 0.5)
        accepted_median = accepted["steady"]["median_ms"]
        low = accepted_median - 3 * sem
        high = accepted_median + 3 * sem
        current_median = current["steady"]["median_ms"]
        inside = low <= current_median <= high
        prompt_digest = current.get("prompt_sha256")
        gate = current.get("output_gate", {})
        phi_gate = face != "phi4-mini" or (
            gate.get("logits_sha256") == EXPECTED_LOGITS
            and gate.get("stream_sha", "").startswith(EXPECTED_STREAM_PREFIX)
        )
        wheel_ok = current.get("wheel_so_md5") == expected_wheel
        row = {
            "face": face,
            "accepted_median_ms": accepted_median,
            "accepted_sem_ms": sem,
            "band_low_ms": low,
            "band_high_ms": high,
            "current_median_ms": current_median,
            "delta_ms": current_median - accepted_median,
            "inside_band": inside,
            "prompt_tokens": current.get("prompt_tokens"),
            "prompt_sha256": prompt_digest,
            "prompt_digest_present": isinstance(prompt_digest, str)
            and len(prompt_digest) == 64,
            "wheel_so_md5": current.get("wheel_so_md5"),
            "wheel_matches_expected": wheel_ok,
            "wheel_matches_reference": current.get("wheel_so_md5") == reference_wheel,
            "phi4_output_gate_pass": phi_gate,
            "current_valid": current.get("valid"),
            "current_complete": current.get("complete"),
        }
        rows.append(row)
    band_failures = [row["face"] for row in rows if not row["inside_band"]]
    gate_failures = [
        row["face"]
        for row in rows
        if not row["prompt_digest_present"]
        or not row["wheel_matches_expected"]
        or not row["phi4_output_gate_pass"]
        or not row["current_valid"]
        or not row["current_complete"]
    ]
    digest_mismatch = digest_event and any(
        not row["wheel_matches_reference"] for row in rows
    )
    if digest_mismatch:
        status = "RECORD_EVENT"
    elif band_failures:
        status = "MOVED"
    elif gate_failures:
        status = "GATE_FAIL"
    else:
        status = "PASS"
    payload = {
        "status": status,
        "expected_wheel": expected_wheel,
        "reference_wheel": reference_wheel,
        "digest_event": digest_event,
        "band_formula": "accepted median +/- 3 * sample SEM of accepted steady walls",
        "band_failures": band_failures,
        "gate_failures": gate_failures,
        "digest_mismatch": digest_mismatch,
        "rows": rows,
    }
    (out / "BAND-CHECK.json").write_text(json.dumps(payload, indent=2) + "\n")
    lines = [
        f"{row['face']} accepted_median_ms={row['accepted_median_ms']} accepted_sem_ms={row['accepted_sem_ms']} band_low_ms={row['band_low_ms']} band_high_ms={row['band_high_ms']} current_median_ms={row['current_median_ms']} delta_ms={row['delta_ms']} inside_band={row['inside_band']} prompt_tokens={row['prompt_tokens']} prompt_sha256={row['prompt_sha256']} wheel_so_md5={row['wheel_so_md5']} phi4_output_gate_pass={row['phi4_output_gate_pass']}"
        for row in rows
    ]
    lines.append(
        f"STATUS={status} BAND_FAILURES={band_failures} GATE_FAILURES={gate_failures} DIGEST_MISMATCH={digest_mismatch}"
    )
    (out / "BAND-CHECK.txt").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "status": status,
                "band_failures": band_failures,
                "gate_failures": gate_failures,
                "digest_mismatch": digest_mismatch,
            },
            sort_keys=True,
        )
    )
    return 0 if status == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
