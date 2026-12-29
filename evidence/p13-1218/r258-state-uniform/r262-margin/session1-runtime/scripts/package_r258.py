#!/usr/bin/env python3
"""Write the R258 evidence manifest and payload digests."""

import hashlib
import sys
from pathlib import Path

META = {
    "FILE-COUNT.txt",
    "MANIFEST.md",
    "MD5SUMS",
    "line-wrap.json",
    "path-scan.json",
    "reference-commit.json",
    "scrub-manifest.json",
    "verification.env",
}


def main():
    root = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).resolve().parent.parent
    )
    payload = sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.name not in META
        and "__pycache__" not in path.parts
        and path.suffix != ".pyc"
    )
    names = [str(path.relative_to(root)) for path in payload]
    (root / "MANIFEST.md").write_text(
        "# Evidence manifest\n\n"
        f"PAYLOAD_FILES={len(payload)}\n"
        f"META_EXCLUDED={sorted(META)!r}\n\n" + "".join(f"- {name}\n" for name in names)
    )
    lines = []
    for path, name in zip(payload, names):
        digest = hashlib.md5(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {name}")
    (root / "MD5SUMS").write_text("\n".join(lines) + ("\n" if lines else ""))
    (root / "FILE-COUNT.txt").write_text(
        f"payload_files={len(payload)}\nmeta_files={len(META)}\n"
    )
    print(f"payload_files={len(payload)} meta_files={len(META)}")


if __name__ == "__main__":
    main()
