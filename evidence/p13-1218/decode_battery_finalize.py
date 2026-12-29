#!/usr/bin/env python3
"""Scrub, summarize, and manifest the seven-face decode battery."""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

FACES = [
    "llama32-3b",
    "phi4-mini",
    "mistral-7b",
    "llama31-8b",
    "gemma-4-e4b",
    "qwen35-4b",
    "nemotron-e4b",
]


def md5(path):
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scrub(text, home, box):
    text = text.replace(home, "<HOME>")
    text = re.sub(r"/" + "home/[A-Za-z0-9_.-]+", "<HOME>", text)
    text = re.sub("mar" + "zuki-[A-Za-z0-9_.-]+", "<HOST>", text)
    text = re.sub(r"100\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}", "<TAILNET>", text)
    text = re.sub(r"192\.168\.122\.[0-9]{1,3}", "<LAN>", text)
    text = re.sub("and" + "ryo@", "<OPERATOR>@", text)
    text = re.sub("and" + "ryo", "<OPERATOR>", text)
    text = text.replace("ne" + "onvm@", "<GUEST>@")
    text = text.replace("/mnt/" + "models", "<GUEST_MODELS>")
    text = text.replace("junk" + "yard.sh", "<DROP>")
    text = text.replace("ag" + ".mrzk.io", "<MAIL>")
    return text.replace(box, "<BOX>")


def seconds(value):
    h, m, s = (int(x) for x in value.split(":"))
    return h * 3600 + m * 60 + s


def face_timing(session):
    starts = {}
    timing = {}
    for line in session.splitlines():
        start = re.match(r"DECODE-FACE-START (\d{2}:\d{2}:\d{2}) face=(\S+)", line)
        if start:
            starts[start.group(2)] = start.group(1)
            continue
        done = re.match(
            r"DECODE-FACE-DONE (\d{2}:\d{2}:\d{2}) face=(\S+) rc=(\d+)", line
        )
        if done and done.group(2) in starts:
            elapsed = seconds(done.group(1)) - seconds(starts[done.group(2)])
            if elapsed < 0:
                elapsed += 24 * 3600
            timing[done.group(2)] = {"rc": int(done.group(3)), "elapsed_s": elapsed}
    return timing


def main():
    if len(sys.argv) != 8:
        raise SystemExit(
            "usage: decode_battery_finalize.py OUT HOME BOX TOOL SO PROMPT RUN_RC"
        )
    out, home, box, tool, so, prompt, run_rc = sys.argv[1:]
    out = Path(out)
    raw = out / "raw"
    session_path = raw / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    timing = face_timing(session)
    lines = ["# SEVEN-FACE DECODE BATTERY terminal", ""]
    for face in FACES:
        face_time = timing.get(face, {})
        rc = face_time.get("rc", "missing")
        elapsed = face_time.get("elapsed_s", "missing")
        path = raw / (face + ".json")
        if not path.exists():
            lines.append(f"FACE {face} status=MISSING rc={rc} elapsed_s={elapsed}.")
            continue
        data = json.loads(path.read_text())
        steady = data.get("steady", {})
        status = (
            "INSTRUMENT_COMPLETE_PENDING_CLOUDY_PERCENTAGE"
            if data.get("valid")
            else "ERROR"
        )
        lines.append(
            "FACE {} status={} decode_median_tok_s={} decode_spread_tok_s={} decode_median_ms={} decode_spread_ms={} prefill_median_tok_s={} prefill_spread_tok_s={} steady_n={} evictions={} churn_state_label={} malloc_deaths={} wheel_so_md5={} model={} rc={} elapsed_s={}.".format(
                face,
                status,
                steady.get("decode_median_tok_s"),
                steady.get("decode_spread_tok_s"),
                steady.get("decode_median_ms"),
                steady.get("decode_spread_ms"),
                steady.get("prefill_median_tok_s"),
                steady.get("prefill_spread_tok_s"),
                steady.get("n"),
                data.get("evictions"),
                data.get("churn_state_label"),
                data.get("malloc_deaths"),
                data.get("wheel_so_md5", "missing"),
                data.get("model_src", "missing"),
                rc,
                elapsed,
            )
        )
    lines.append(
        f"BOARD run_rc={run_rc}; no anchor percentage is computed here; Cloudy computes percentages against the frozen pins."
    )
    (raw / "terminal.md").write_text("\n".join(lines) + "\n")
    names = sorted(
        p.name for p in raw.iterdir() if p.is_file() and p.name != "finalize.log"
    )
    for name in names:
        (out / name).write_text(
            scrub((raw / name).read_text(errors="replace"), home, box)
        )
    lines = [
        "# SEVEN-FACE DECODE BATTERY attempt {} manifest".format(
            os.environ.get("ATTEMPT", "1")
        ),
        "# Tracked-copy digests:",
    ]
    lines += [f"{md5(out / name)}  {name}" for name in sorted(names)]
    lines += [
        "# Provenance (hashes only):",
        f"tool_md5={md5(tool)}",
        f"finalize_md5={md5(__file__)}",
        f"wheel_so_md5={md5(so)}",
        f"prompt_md5={md5(prompt)}",
        f"run_rc={run_rc}",
    ]
    manifest = out / "MANIFEST.md"
    manifest.write_text("\n".join(lines) + "\n")
    patterns = [
        "/home/" + "and" + "ryo",
        "mar" + "zuki-",
        r"100\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}",
        "and" + "ryo@",
        "ne" + "on" + "vm@",
        r"192\.168\.122\.",
        "/mnt/" + "models",
        "junk" + "yard.sh",
        "ag" + ".mrzk.io",
    ]
    hits = []
    broad = []
    for path in [out / name for name in names] + [manifest]:
        for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if any(re.search(pattern, line) for pattern in patterns):
                hits.append(f"{path}:{number}:{line}")
            if re.search(r"/" + "home/[A-Za-z0-9_.-]+", line):
                broad.append(f"{path}:{number}:{line}")
    print(
        "DECODE-LEAK-SCAN operator_six_hits=%d broad_home_hits=%d"  # noqa: UP031
        % (len(hits), len(broad))
    )
    if hits or broad:
        print("\n".join(hits + broad))
        return 2
    print("DECODE-PATH-CLEAN 0 hits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
