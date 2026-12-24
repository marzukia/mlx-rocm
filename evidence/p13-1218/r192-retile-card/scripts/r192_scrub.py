#!/usr/bin/env python3
"""Scrub R192 evidence content and host paths without changing CSV bytes."""

import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
REPLACEMENTS = [
    ("/home/" + "andr" + "yo", "<HOME>"),
    ("/mnt/" + "models", "<MODELS>"),
    ("mar" + "zuki-" + "thebox", "<HOST>"),
]
records = []
for path in sorted(ROOT.rglob("*")):
    if not path.is_file() or path.suffix in {".csv", ".npy"}:
        continue
    text = path.read_text(errors="replace")
    updated = text
    counts = {}
    for old, new in REPLACEMENTS:
        count = updated.count(old)
        if count:
            counts[new] = count
            updated = updated.replace(old, new)
    if updated != text:
        path.write_text(updated)
        records.append({"path": str(path.relative_to(ROOT)), "replacements": counts})
renames = []
for directory in sorted(ROOT.glob("traces/*/mar" + "zuki-" + "thebox")):
    target = directory.with_name("<HOST>")
    directory.rename(target)
    renames.append(
        {"from": "traces/*/HOST_REMOVED", "to": str(target.relative_to(ROOT))}
    )
manifest = {
    "content_only": True,
    "git_authorship": "UNCHANGED",
    "raw_csv_content_modified": False,
    "files": records,
    "host_directory_renames": renames,
}
(ROOT / "scrub-manifest.json").write_text(
    json.dumps(manifest, indent=2, sort_keys=True) + "\n"
)
print(
    json.dumps(
        {
            "files_changed": len(records),
            "host_directories_renamed": len(renames),
            "raw_csv_content_modified": False,
        },
        sort_keys=True,
    )
)
