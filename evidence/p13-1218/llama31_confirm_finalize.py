#!/usr/bin/env python3
"""Scrub, summarize, and manifest the llama31 20-rep confirmation."""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

FACE = "llama31-8b"
ANCHOR_MODEL = "Llama-3.1-8B-Instruct"
REPO = Path(__file__).resolve().parents[2]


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
    start = re.search(
        r"LLAMA31-FACE-START (\d{2}:\d{2}:\d{2}) face=llama31-8b", session
    )
    done = re.search(
        r"LLAMA31-FACE-DONE (\d{2}:\d{2}:\d{2}) face=llama31-8b rc=(\d+)", session
    )
    if not start or not done:
        return "missing", "missing"
    elapsed = seconds(done.group(1)) - seconds(start.group(1))
    if elapsed < 0:
        elapsed += 24 * 3600
    return done.group(2), elapsed


def denominator():
    path = REPO / "harness/pins/llama-anchors-9070xt-1209.json"
    try:
        data = json.loads(path.read_text())
        row = next(
            row for row in data.get("rows", []) if row.get("model") == ANCHOR_MODEL
        )
        return row.get("prefill_tok_s"), row.get("prompt_n")
    except (OSError, ValueError, StopIteration):
        return None, None


def main():
    if len(sys.argv) != 8:
        raise SystemExit(
            "usage: llama31_confirm_finalize.py OUT HOME BOX TOOL SO PROMPT RUN_RC"
        )
    out, home, box, tool, so, prompt, run_rc = sys.argv[1:]
    out = Path(out)
    raw = out / "raw"
    session_path = raw / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    rc, elapsed = face_timing(session)
    lines = ["# LLAMA31 20-REP CONFIRMATION terminal", ""]
    result_path = raw / (FACE + ".json")
    if not result_path.exists():
        lines.append("FACE %s status=MISSING rc=%s elapsed_s=%s." % (FACE, rc, elapsed))
        data = {}
    else:
        data = json.loads(result_path.read_text())
        steady = data.get("steady", {})
        n = steady.get("n", 0)
        if not data.get("valid"):
            status = "ERROR"
        elif n < 12:
            status = "PASS-UNVERIFIED_LT_12_STEADY_REPS"
        else:
            status = "INSTRUMENT_COMPLETE_PENDING_CLOUDY_PERCENTAGE"
        lines.append(
            "FACE %s status=%s attempts=%d cold_excluded=1 surviving_steady_reps=%d median_ms=%s spread_ms=%s worst_steady_ms=%s evictions=%s churn_state_label=%s wheel_so_md5=%s model=%s rc=%s elapsed_s=%s."
            % (
                FACE,
                status,
                data.get("n_reps", 20),
                n,
                steady.get("median_ms", "missing"),
                steady.get("spread_ms", "missing"),
                max(steady.get("walls_ms", [0])),
                data.get("evictions", []),
                data.get("churn_state_label", False),
                data.get("wheel_so_md5", "missing"),
                data.get("model_src", "missing"),
                rc,
                elapsed,
            )
        )
    prefill_tok_s, prompt_n = denominator()
    if prefill_tok_s is None or prompt_n is None:
        lines.append(
            "DENOMINATOR %s status=MISSING source=harness/pins/llama-anchors-9070xt-1209.json."
            % FACE
        )
    else:
        lines.append(
            "DENOMINATOR %s status=PRESENT source=harness/pins/llama-anchors-9070xt-1209.json; prefill_tok_s=%s prompt_n=%s; percentage computed by Cloudy."
            % (FACE, prefill_tok_s, prompt_n)
        )
    lines.append(
        "CONFIRMATION run_rc=%s; no anchor percentage is computed here." % run_rc
    )
    (raw / "terminal.md").write_text("\n".join(lines) + "\n")
    names = sorted(
        p.name for p in raw.iterdir() if p.is_file() and p.name != "finalize.log"
    )
    pairs = [(raw / name, out / name) for name in names]
    for src, dst in pairs:
        dst.write_text(scrub(src.read_text(errors="replace"), home, box))
    tracked = [dst.name for _src, dst in pairs]
    manifest_lines = [
        "# LLAMA31 20-REP CONFIRMATION attempt %s manifest"
        % os.environ.get("ATTEMPT", "1"),
        "# Tracked-copy digests:",
    ]
    manifest_lines += ["%s  %s" % (md5(out / name), name) for name in sorted(tracked)]
    manifest_lines += [
        "# Provenance (hashes only):",
        "tool_md5=%s" % md5(tool),
        "finalize_md5=%s" % md5(__file__),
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
    broad = []
    for path in [out / name for name in tracked] + [manifest]:
        for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if any(re.search(pattern, line) for pattern in patterns):
                hits.append(f"{path}:{number}:{line}")
            if re.search(r"/" + "home/[A-Za-z0-9_.-]+", line):
                broad.append(f"{path}:{number}:{line}")
    print(
        "LLAMA31-LEAK-SCAN operator_six_hits=%d broad_home_hits=%d"
        % (len(hits), len(broad))
    )
    if hits or broad:
        print("\n".join(hits + broad))
        return 2
    print("LLAMA31-PATH-CLEAN 0 hits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
