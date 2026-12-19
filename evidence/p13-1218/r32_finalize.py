#!/usr/bin/env python3
"""Scrub and manifest the Round 32 prompt-length run."""

import hashlib
import os
import re
import sys
from pathlib import Path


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


def main():
    if len(sys.argv) != 9:
        raise SystemExit(
            "usage: r29_finalize.py OUT HOME BOX PROBE ANALYZE SO PROMPT RUN_RC"
        )
    out, home, box, probe, analyze, so, prompt, run_rc = sys.argv[1:]
    out = Path(out)
    raw = out / "raw"
    if not (raw / "terminal.md").exists():
        (raw / "terminal.md").write_text(
            "# ROUND 32 terminal\n\nRun failed rc=%s; no fit published.\n" % run_rc
        )
    names = sorted(
        p.name for p in raw.iterdir() if p.is_file() and p.name != "finalize.log"
    )
    for name in names:
        (out / name).write_text(
            scrub((raw / name).read_text(errors="replace"), home, box)
        )
    lines = [
        "# ROUND 32 attempt %s manifest" % os.environ.get("ATTEMPT", "1"),
        "# Tracked-copy digests:",
    ]
    lines += ["%s  %s" % (md5(out / name), name) for name in sorted(names)]
    lines += [
        "# Provenance (hashes only):",
        "probe_md5=%s" % md5(probe),
        "analyze_md5=%s" % md5(analyze),
        "finalize_md5=%s" % md5(__file__),
        "wheel_so_md5=%s" % md5(so),
        "prompt_md5=%s" % md5(prompt),
        "run_rc=%s" % run_rc,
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
        "R32-LEAK-SCAN operator_six_hits=%d broad_home_hits=%d"
        % (len(hits), len(broad))
    )
    if hits or broad:
        print("\n".join(hits + broad))
        return 2
    print("R32-PATH-CLEAN 0 hits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
