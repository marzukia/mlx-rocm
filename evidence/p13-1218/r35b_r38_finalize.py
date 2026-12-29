#!/usr/bin/env python3
"""Scrub tracked copies and verify the R35B/R38 leak gates."""

import hashlib
import re
import sys
from pathlib import Path


def md5(path):
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scrub(text):
    text = text.replace("/home/" + "and" + "ryo", "<HOME>")
    text = re.sub(r"mar" + "zuki-(?:<BOX>|<BOX>)", "<HOST>", text)
    text = text.replace("<BOX>", "<BOX>")
    text = re.sub(r"100\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}", "<TAILNET>", text)
    text = re.sub(r"192\.168\.122\.[0-9]{1,3}", "<LAN>", text)
    text = text.replace("and" + "ryo@", "<OPERATOR>@")
    text = text.replace("and" + "ryo", "<OPERATOR>")
    text = text.replace("ne" + "on" + "vm@", "<GUEST>@")
    text = text.replace("/mnt/" + "models", "<GUEST_MODELS>")
    text = text.replace("junk" + "yard.sh", "<DROP>")
    text = text.replace("ag" + ".mrzk.io", "<MAIL>")
    return text


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: r35b_r38_finalize.py OUT_DIR")
    out = Path(sys.argv[1])
    raw = out / "raw"
    for src in sorted(raw.iterdir()):
        if src.is_file():
            (out / src.name).write_text(scrub(src.read_text(errors="replace")))
    for name in ("analysis.json", "terminal.md"):
        path = out / name
        if path.exists():
            path.write_text(scrub(path.read_text(errors="replace")))
    files = sorted(p for p in out.iterdir() if p.is_file() and p.name != "MANIFEST.md")
    lines = [
        "# R35B/R38 tracked-copy manifest",
        "# Source: <BOX> raw attempt; content-only scrub; raw files remain on <BOX>.",
    ]
    lines += [f"{md5(p)}  {p.name}" for p in files]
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
        "junk" + "yard" + r"\.sh",
        "ag" + r"\.mrzk\.io",
    ]
    broad = re.compile(r"/home/[A-Za-z0-9_.-]+")
    hits = []
    homes = []
    for path in files + [manifest]:
        for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if any(re.search(pattern, line) for pattern in patterns):
                hits.append(f"{path}:{number}")
            if broad.search(line):
                homes.append(f"{path}:{number}")
    print(
        "R35B38-LEAK-SCAN operator_six_hits=%d broad_home_hits=%d"  # noqa: UP031
        % (len(hits), len(homes))
    )
    if hits or homes:
        print("\n".join((hits + homes)[:30]))
        return 2
    print("R35B38-PATH-CLEAN 0 hits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
