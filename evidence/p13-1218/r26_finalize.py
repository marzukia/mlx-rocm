#!/usr/bin/env python3
"""Scrub and manifest the corrected Round 26 run."""

import hashlib
import json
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
    text = text.replace(box, "<BOX>")
    return text


def main():
    if len(sys.argv) != 10:
        raise SystemExit(
            "usage: r26_finalize.py OUT HOME BOX EXTRACT REPLAY ANALYZE SO SHAPE_SOURCE RUN_RC"
        )
    out, home, box, extract, replay, analyze, so, shape_source, run_rc = sys.argv[1:]
    out = Path(out)
    raw = out / "raw"
    if not (raw / "terminal.md").exists():
        (raw / "terminal.md").write_text(
            f"# ROUND 26 terminal\n\nRun failed rc={run_rc}; see session.log and arm logs. No read published.\n"
        )
    names = sorted(
        p.name for p in raw.iterdir() if p.is_file() and p.name != "finalize.log"
    )
    pairs = [(raw / name, out / name) for name in names]
    for src, dst in pairs:
        dst.write_text(scrub(src.read_text(errors="replace"), home, box))
    tracked = [dst.name for _src, dst in pairs]
    lines = [
        "# ROUND 26 attempt {} corrected run manifest".format(
            os.environ.get("ATTEMPT", "2")
        ),
        "# Tracked-copy digests:",
    ]
    lines += [f"{md5(out / name)}  {name}" for name in sorted(tracked)]
    shape_path = raw / "shape_list.json"
    if shape_path.exists():
        shape = json.loads(shape_path.read_text())
        lines.append(
            "shape_list_digest_sha256={}".format(shape["shape_list_digest_sha256"])
        )
    lines += [
        "# Provenance (hashes only):",
        f"extract_md5={md5(extract)}",
        f"replay_md5={md5(replay)}",
        f"analyze_md5={md5(analyze)}",
        f"wheel_so_md5={md5(so)}",
        f"shape_source_md5={md5(shape_source)}",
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
        "R26-LEAK-SCAN operator_six_hits=%d broad_home_hits=%d"  # noqa: UP031
        % (len(hits), len(broad))
    )
    if hits or broad:
        print("\n".join(hits + broad))
        return 2
    print("R26-PATH-CLEAN 0 hits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
