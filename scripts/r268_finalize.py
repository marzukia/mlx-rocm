#!/usr/bin/env python3
"""Finalize the R268 shipping-build board without a percentage or memory claim."""

import hashlib
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SPECS = [
    ("phi4", "phi4-mini", 0),
    ("gemma", "gemma-4-e4b", 0),
    ("llama31", "llama31-8b", 0),
    ("llama32", "llama32-3b", 0),
    ("mistral", "mistral-7b", 0),
    ("nemotron", "nemotron-e4b", 0),
    ("qwen35", "qwen35-4b", 0),
    ("phi4gen8", "phi4-mini", 8),
]


def md5(path):
    h = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fmt(value):
    return f"{value:.6f}" if isinstance(value, (int, float)) else "missing"


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r268_finalize.py OUT RUN_RC")
    out = Path(sys.argv[1])
    run_rc = int(sys.argv[2])
    session_path = out / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    host_line = next(
        (line for line in session.splitlines() if line.startswith("R268-HOST ")),
        "R268-HOST missing",
    )
    device_line = next(
        (line for line in session.splitlines() if line.startswith("R268-DEVICE ")),
        "R268-DEVICE missing",
    )
    checksum_line = next(
        (
            line
            for line in session.splitlines()
            if line.startswith("R268-DEVICE-CHECKSUM ")
        ),
        "R268-DEVICE-CHECKSUM missing",
    )
    match = re.search(r"R268-DONE .*active_card_elapsed_s=(\d+)", session)
    elapsed = match.group(1) if match else "missing"
    rows = {}
    for pid, face, gen in SPECS:
        path = out / f"{pid}.json"
        data = json.loads(path.read_text()) if path.exists() else {}
        steady = data.get("steady", {}) or {}
        reps = data.get("reps", []) or []
        rc_match = re.search(
            r"R268-PROCESS-DONE pid=" + re.escape(pid) + r" .*rc=(\d+)", session
        )
        digests = sorted({r.get("stream_sha") for r in reps if r.get("stream_sha")})
        rows[pid] = {
            "pid": pid,
            "face": face,
            "gen_tokens": gen,
            "data": data,
            "median": steady.get("median_ms"),
            "spread": steady.get("spread_ms"),
            "prompt_tokens": data.get("prompt_tokens"),
            "evictions": data.get("evictions", []),
            "wheel": data.get("wheel_so_md5", "missing"),
            "generate": data.get("generate_py_md5", "missing"),
            "cache": data.get("cache_py_md5", "missing"),
            "release": data.get("release_knob", "missing"),
            "generation_digest": digests[0] if len(digests) == 1 else "not_available",
            "valid": bool(data.get("valid")),
            "counter_layout_valid": bool(data.get("counter_layout_valid")),
            "rc": rc_match.group(1) if rc_match else "missing",
        }
    lines = [
        "# R268 shipping-board terminal",
        "",
        host_line,
        device_line,
        checksum_line,
        "CONFIGURATION brief_md5="
        + md5(REPO / "evidence/p13-1218/briefs/r268-shipping-board.md")
        + "; wheel_so_md5=2c9dfd4e5611b5defd39e3d745d4c95d; release=0; cold_excluded=1.",
        f"SESSION active_card_elapsed_s={elapsed} run_rc={run_rc}.",
        "HARNESS=R267 wrapper; WINDOW=ten repetitions with cold excluded; percentages=not_computed.",
        "",
    ]
    for pid, face, gen in SPECS:
        row = rows[pid]
        lines.append(
            "PROCESS pid={} face={} wheel_so_md5={} generate_py_md5={} cache_py_md5={} release={} gen_tokens={} prompt_tokens={} median_ms={} spread_ms={} evictions={} cache_peak=not_measured generation_digest={} valid={} counter_layout_valid={} rc={}.".format(
                pid,
                face,
                row["wheel"],
                row["generate"],
                row["cache"],
                row["release"],
                gen,
                row["prompt_tokens"],
                fmt(row["median"]),
                fmt(row["spread"]),
                json.dumps(row["evictions"], separators=(",", ":")),
                row["generation_digest"],
                str(row["valid"]).lower(),
                str(row["counter_layout_valid"]).lower(),
                row["rc"],
            )
        )
    all_present = all((out / f"{pid}.json").exists() for pid, _face, _gen in SPECS)
    effective_rc = run_rc or (0 if all_present else 2)
    lines.append(
        f"TERMINAL run_rc={effective_rc}; milliseconds_primary=true; percentages=not_computed."
    )
    (out / "terminal.md").write_text("\n".join(lines) + "\n")
    (out / "analysis.json").write_text(
        json.dumps(
            {"active_card_elapsed_s": elapsed, "run_rc": run_rc, "processes": rows},
            indent=2,
            default=str,
        )
        + "\n"
    )
    print(f"R268-FINALIZE run_rc={effective_rc}")
    return effective_rc


if __name__ == "__main__":
    sys.exit(main())
