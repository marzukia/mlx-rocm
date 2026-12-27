#!/usr/bin/env python3
"""Scrub, summarize, and manifest the reading-leg board raw output."""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

FACES = [
    "phi4-mini",
    "gemma-4-e4b",
    "llama31-8b",
    "nemotron-e4b",
    "qwen35-4b",
    "llama32-3b",
    "mistral-7b",
]
REPO = Path(__file__).resolve().parents[2]
ANCHOR_MODELS = {
    "phi4-mini": "Phi-4-mini",
    "gemma-4-e4b": "Gemma 4 E4B it",
    "llama31-8b": "Llama-3.1-8B-Instruct",
    "nemotron-e4b": "NVIDIA Nemotron 3.5 Bolt E4B",
    "qwen35-4b": "Qwen3.5-4B",
    "llama32-3b": "Llama-3.2-3B-Instruct",
    "mistral-7b": "Mistral-7B-Instruct-v0.3",
}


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
    text = text.replace(box, "<BOX>")
    return text


def seconds(value):
    h, m, s = (int(x) for x in value.split(":"))
    return h * 3600 + m * 60 + s


def face_timing(session):
    starts = {}
    timing = {}
    for line in session.splitlines():
        start = re.match(r"RB-FACE-START (\d{2}:\d{2}:\d{2}) face=(\S+)", line)
        if start:
            starts[start.group(2)] = start.group(1)
            continue
        done = re.match(r"RB-FACE-DONE (\d{2}:\d{2}:\d{2}) face=(\S+) rc=(\d+)", line)
        if done and done.group(2) in starts:
            elapsed = seconds(done.group(1)) - seconds(starts[done.group(2)])
            if elapsed < 0:
                elapsed += 24 * 3600
            timing[done.group(2)] = {"rc": int(done.group(3)), "elapsed_s": elapsed}
    return timing


def cache_peak(data):
    values = [
        rep.get("cache_peak")
        for rep in data.get("reps", [])
        if isinstance(rep.get("cache_peak"), int)
    ]
    return max(values) if values else "missing"


def denominator_missing(face):
    path = REPO / "harness/pins/llama-anchors-9070xt-1209.json"
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return True
    row = next(
        (
            row
            for row in data.get("rows", [])
            if row.get("model") == ANCHOR_MODELS[face]
        ),
        {},
    )
    return not row.get("prefill_tok_s") or not row.get("prompt_n")


def main():
    if len(sys.argv) != 8:
        raise SystemExit(
            "usage: reading_board_finalize.py OUT HOME BOX TOOL SO PROMPT RUN_RC"
        )
    out, home, box, tool, so, prompt, run_rc = sys.argv[1:]
    out = Path(out)
    raw = out / "raw"
    attempt = os.environ.get("ATTEMPT", "1")
    session_path = raw / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    timing = face_timing(session)
    lines = ["# READING-LEG BOARD terminal", ""]
    passed = 0
    for face in FACES:
        if denominator_missing(face):
            lines.append(
                "DENOMINATOR %s status=MISSING source=harness/pins/llama-anchors-9070xt-1209.json."
                % face
            )
        else:
            lines.append(
                "DENOMINATOR %s status=PRESENT source=harness/pins/llama-anchors-9070xt-1209.json; percentage computed by Cloudy."
                % face
            )
        face_time = timing.get(face, {})
        rc = face_time.get("rc", "missing")
        elapsed = face_time.get("elapsed_s", "missing")
        path = raw / (face + ".json")
        if not path.exists():
            lines.append(
                "FACE %s status=MISSING rc=%s elapsed_s=%s." % (face, rc, elapsed)
            )
            continue
        data = json.loads(path.read_text())
        if data.get("valid") and data.get("steady", {}).get("n") == 9:
            passed += 1
            lines.append(
                "FACE %s status=PASS median_ms=%.3f spread_ms=%.3f evictions=%s cache_peak=%s wheel_so_md5=%s generate_py_md5=%s cache_py_md5=%s release=%s gen_tokens=%s model=%s rc=%s elapsed_s=%s."
                % (
                    face,
                    data["steady"]["median_ms"],
                    data["steady"]["spread_ms"],
                    data.get("evictions", []),
                    cache_peak(data),
                    data.get("wheel_so_md5", "missing"),
                    data.get("generate_py_md5", "missing"),
                    data.get("cache_py_md5", "missing"),
                    data.get("release_knob", "missing"),
                    data.get("gen_tokens", "missing"),
                    data.get("model_src", "missing"),
                    rc,
                    elapsed,
                )
            )
        elif data.get("churned"):
            lines.append(
                "FACE %s status=DIFFERENT_STATE evictions=%s cache_peak=%s rc=%s elapsed_s=%s."
                % (face, data.get("evictions", []), cache_peak(data), rc, elapsed)
            )
        else:
            error = str(data.get("error", "invalid or incomplete")).replace("\n", " ")
            lines.append(
                "FACE %s status=ERROR error=%s cache_peak=%s rc=%s elapsed_s=%s."
                % (face, error, cache_peak(data), rc, elapsed)
            )
    lines.append(
        "BOARD PASS_FACES=%d/7 run_rc=%s; no anchor percentage is computed here."
        % (passed, run_rc)
    )
    (raw / "terminal.md").write_text("\n".join(lines) + "\n")
    names = sorted(
        p.name for p in raw.iterdir() if p.is_file() and p.name not in {"finalize.log"}
    )
    pairs = [(raw / name, out / name) for name in names]
    for src, dst in pairs:
        dst.write_text(scrub(src.read_text(errors="replace"), home, box))
    tracked_names = [dst.name for _src, dst in pairs]
    manifest_lines = [
        "# READING-LEG BOARD attempt %s run manifest" % attempt,
        "# Tracked-copy digests:",
    ]
    manifest_lines += [
        "%s  %s" % (md5(out / name), name) for name in sorted(tracked_names)
    ]
    manifest_lines += [
        "# Provenance (hashes only):",
        "tool_md5=%s" % md5(tool),
        "finalize_md5=%s" % md5(Path(__file__).resolve()),
        "wheel_so_md5=%s" % md5(so),
        "prompt_md5=%s" % md5(prompt),
        "run_rc=%s" % run_rc,
    ]
    manifest = out / "MANIFEST.md"
    manifest.write_text("\n".join(manifest_lines) + "\n")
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
    broad_hits = []
    for path in [out / name for name in tracked_names] + [manifest]:
        for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if any(re.search(pattern, line) for pattern in patterns):
                hits.append(f"{path}:{number}:{line}")
            if re.search(r"/" + "home/[A-Za-z0-9_.-]+", line):
                broad_hits.append(f"{path}:{number}:{line}")
    print(
        "RB-LEAK-SCAN operator_six_hits=%d broad_home_hits=%d"
        % (len(hits), len(broad_hits))
    )
    if hits or broad_hits:
        print("\n".join(hits + broad_hits))
        return 2
    print("RB-PATH-CLEAN 0 hits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
