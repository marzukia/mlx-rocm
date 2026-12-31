#!/usr/bin/env python3
"""R4946 raw-payload manifest: md5 + size for every file under out/,
with the windowA/battery/mtp JSON counts against the requested n."""

import hashlib
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
MANIFEST = Path(sys.argv[2])


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


files = []
total_bytes = 0
for path in sorted(OUT.rglob("*")):
    if not path.is_file():
        continue
    rel = str(path.relative_to(OUT))
    size = path.stat().st_size
    total_bytes += size
    files.append({"file": rel, "md5": md5_file(path), "size": size})

wa = sum(1 for f in files if "-wa/" in f["file"] and f["file"].endswith(".json"))
bat = sum(1 for f in files if "-bat/raw/" in f["file"] and f["file"].endswith(".json"))
mtp = sum(1 for f in files if "-mtp-k" in f["file"] and f["file"].endswith(".json"))

manifest = {
    "run": "r4946",
    "total_files": len(files),
    "total_bytes": total_bytes,
    "counts": {"windowA": wa, "battery": bat, "mtp": mtp},
    "files": files,
}
MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
print(
    "MANIFEST-WRITTEN",
    MANIFEST,
    "files",
    len(files),
    "bytes",
    total_bytes,
    "windowA",
    wa,
    "battery",
    bat,
    "mtp",
    mtp,
)
