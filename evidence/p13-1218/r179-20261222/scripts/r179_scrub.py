#!/usr/bin/env python3
"""Content-only identifier scrub for the R179 bank."""

import json
import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path.cwd()
OPERATOR = "andr" + "yo"
HOST = "marz" + "uki-thebox"
MODELS = "/mnt/" + "models"
TAILNET = r"100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+"
EMAIL = re.compile(r"[A-Za-z0-9_.-]+@ag\.mrzk\.io")
DOMAIN = re.compile("junk" + "yard\\.sh", re.IGNORECASE)
REPLACEMENTS = [
    ("/home/" + OPERATOR, "<HOME>"),
    (OPERATOR, "<OPERATOR>"),
    (HOST, "<HOST>"),
    (MODELS, "<MODELS>"),
]
manifest_path = ROOT / "scrub-manifest.json"
prior = {}
if manifest_path.exists():
    prior = json.loads(manifest_path.read_text())
manifest = {
    "content_only": True,
    "git_authorship": "UNCHANGED",
    "raw_csv_content_modified": prior.get("raw_csv_content_modified", False),
    "files": prior.get("files", []),
}
for path in sorted(ROOT.rglob("*")):
    if not path.is_file() or path.suffix == ".npy":
        continue
    text = path.read_text(errors="replace")
    original = text
    counts = {}
    for old, new in REPLACEMENTS:
        count = text.count(old)
        if count:
            counts[old] = count
            text = text.replace(old, new)
    text = re.sub(TAILNET, "<TAILNET>", text)
    text = EMAIL.sub("<EMAIL>", text)
    text = DOMAIN.sub("<WEBDROP>", text)
    if text != original:
        if path.suffix == ".csv":
            manifest["raw_csv_content_modified"] = True
        path.write_text(text)
        relative = str(path.relative_to(ROOT))
        for entry in manifest["files"]:
            if entry["path"] == relative:
                for old, count in counts.items():
                    entry["replacements"][old] = (
                        entry["replacements"].get(old, 0) + count
                    )
                break
        else:
            manifest["files"].append({"path": relative, "replacements": counts})
for path in sorted(ROOT.rglob("*"), reverse=True):
    if path.is_dir() and HOST in path.name:
        path.rename(path.with_name(path.name.replace(HOST, "<HOST>")))
manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
for old, new in REPLACEMENTS:
    manifest_text = manifest_text.replace(old, new)
manifest_text = re.sub(TAILNET, "<TAILNET>", manifest_text)
manifest_text = EMAIL.sub("<EMAIL>", manifest_text)
manifest_text = DOMAIN.sub("<WEBDROP>", manifest_text)
(ROOT / "scrub-manifest.json").write_text(manifest_text)
print(
    json.dumps(
        {
            "files_changed": len(manifest["files"]),
            "raw_csv_content_modified": manifest["raw_csv_content_modified"],
        },
        sort_keys=True,
    )
)
