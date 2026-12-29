#!/usr/bin/env python3
"""Scrub and manifest the Round 28 pin paired run."""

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
    if len(sys.argv) != 8:
        raise SystemExit("usage: r28_finalize.py OUT HOME BOX PROBE ANALYZE SO RUN_RC")
    out, home, box, probe, analyze, so, run_rc = sys.argv[1:]
    out = Path(out)
    raw = out / "raw"
    if not (raw / "terminal.md").exists():
        (raw / "terminal.md").write_text(
            f"# ROUND 28 terminal\n\nRun failed rc={run_rc}; no read published.\n"
        )
    names = sorted(
        p.name for p in raw.iterdir() if p.is_file() and p.name != "finalize.log"
    )
    for name in names:
        (out / name).write_text(
            scrub((raw / name).read_text(errors="replace"), home, box)
        )
    tracked = [name for name in names]
    lines = [
        "# ROUND 28 attempt {} manifest".format(os.environ.get("ATTEMPT", "1")),
        "# Tracked-copy digests:",
    ]
    lines += [f"{md5(out / name)}  {name}" for name in sorted(tracked)]
    lines += [
        "# Provenance (hashes only):",
        f"probe_md5={md5(probe)}",
        f"analyze_md5={md5(analyze)}",
        f"wheel_so_md5={md5(so)}",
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
    for path in [out / name for name in tracked] + [manifest]:
        for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if any(re.search(pattern, line) for pattern in patterns):
                hits.append(f"{path}:{number}:{line}")
            if re.search(r"/" + "home/[A-Za-z0-9_.-]+", line):
                broad.append(f"{path}:{number}:{line}")
    print(
        "R28-LEAK-SCAN operator_six_hits=%d broad_home_hits=%d"  # noqa: UP031
        % (len(hits), len(broad))
    )
    if hits or broad:
        print("\n".join(hits + broad))
        return 2
    print("R28-PATH-CLEAN 0 hits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
