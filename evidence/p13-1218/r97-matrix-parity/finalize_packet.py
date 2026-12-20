#!/usr/bin/env python3
"""Refresh affected evidence manifests, the evidence index, and the branch scope."""

import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "evidence"
TARGETS = [
    "p13-1218/r87-attempt1",
    "p13-1218/r88-zero-card",
    "p13-1218/r94-attempt1",
    "p13-1218/r95-zero-card",
    "p13-1218/r96-control",
    "p13-1218/r97-matrix-parity",
    "p13-1218/r99-matrix-clean-basis",
    "p13-1218/r100-layout-fused",
    "p13-1218/r101-host-tail",
    "p13-1218/r102-shipped-grade",
    "p13-1218/r103-register-attention",
    "p13-1218/r104-copes-4172",
    "p13-1218/r105-shipped-table",
    "p13-1218/r106-register-resident",
    "p13-1218/r107-candidate-defect",
    "p13-1218/r72-pr",
]
ACTIVE = re.compile(r"^([0-9a-f]{32})  (\./)?(.+)$")


def git_files(relative):
    raw = subprocess.check_output(
        [
            "git",
            "-C",
            str(ROOT),
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "-z",
            "--",
            relative,
        ]
    )
    return [ROOT / name for name in raw.decode().split("\0") if name]


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def update_manifest(path, files, evidence_form):
    text = path.read_text() if path.exists() else ""
    if not text:
        title = path.parent.name
        if evidence_form:
            text = f"# {title} tracked-copy evidence manifest\n\n# Self-entry is excluded; verify with md5sum -c from this directory.\n\n"
        else:
            text = f"# {title} tracked-copy manifest\n\n# Self-entries are excluded; verify with md5sum -c from this directory.\n\n"
    allowed = set()
    for file in files:
        rel = str(file.relative_to(path.parent))
        if rel == "EVIDENCE-MANIFEST.md":
            continue
        if not evidence_form and rel == "MANIFEST.md":
            continue
        allowed.add(rel)
    lines = text.splitlines()
    lines = [
        line
        for line in lines
        if not (ACTIVE.match(line) and ACTIVE.match(line).group(3) not in allowed)
    ]
    seen = set()
    for index, line in enumerate(lines):
        match = ACTIVE.match(line)
        if not match:
            continue
        rel = match.group(3)
        if rel not in allowed:
            continue
        file = path.parent / rel
        if not file.exists():
            continue
        prefix = match.group(2) or ("./" if evidence_form else "")
        lines[index] = f"{md5(file)}  {prefix}{rel}"
        seen.add(rel)
    missing = sorted(allowed - seen)
    if missing:
        prefix = "./" if evidence_form else ""
        addition = [f"{md5(path.parent / rel)}  {prefix}{rel}" for rel in missing]
        text = "\n".join(lines).rstrip() + "\n\n" + "\n".join(addition) + "\n"
    else:
        text = "\n".join(lines).rstrip() + "\n"
    path.write_text(text)


def update_global_manifest():
    path = EVIDENCE / "EVIDENCE-MANIFEST.md"
    files = [
        file
        for file in git_files("evidence")
        if file != path and file.name != "EVIDENCE-INDEX.md"
    ]
    allowed = {str(file.relative_to(EVIDENCE)) for file in files}
    lines = path.read_text().splitlines()
    lines = [
        line
        for line in lines
        if not (ACTIVE.match(line) and ACTIVE.match(line).group(3) not in allowed)
    ]
    seen = set()
    for index, line in enumerate(lines):
        match = ACTIVE.match(line)
        if not match:
            continue
        rel = match.group(3)
        if rel not in allowed:
            continue
        file = EVIDENCE / rel
        if not file.exists():
            continue
        lines[index] = f"{md5(file)}  ./{rel}"
        seen.add(rel)
    missing = sorted(allowed - seen)
    if missing:
        addition = [f"{md5(EVIDENCE / rel)}  ./{rel}" for rel in missing]
        text = "\n".join(lines).rstrip() + "\n\n" + "\n".join(addition) + "\n"
    else:
        text = "\n".join(lines).rstrip() + "\n"
    path.write_text(text)


def update_index(counts):
    path = EVIDENCE / "EVIDENCE-INDEX.md"
    lines = [
        line
        for line in path.read_text().splitlines()
        if not any(line.startswith(relative + " | files=") for relative in TARGETS)
    ]
    seen = set()
    for index, line in enumerate(lines):
        for relative, (count, nested) in counts.items():
            prefix = relative.rsplit("/", 1)[-1] + " | files="
            if line.startswith(prefix):
                suffix = line.split("nested_md5=", 1)[1]
                suffix = suffix.split(" ", 1)[1] if " " in suffix else ""
                lines[index] = (
                    f"{relative.rsplit('/', 1)[-1]} | files={count} | nested_md5={nested}"
                    + ((" " + suffix) if suffix else "")
                )
                seen.add(relative)
    missing = sorted(set(counts) - seen)
    if missing:
        lines.extend(
            f"{relative.rsplit('/', 1)[-1]} | files={counts[relative][0]} | nested_md5={counts[relative][1]}"
            for relative in missing
        )
    path.write_text("\n".join(lines).rstrip() + "\n")


def write_scope():
    changed = set(
        subprocess.check_output(
            ["git", "-C", str(ROOT), "diff", "--name-only", "gdn-fused"], text=True
        ).splitlines()
    )
    changed.update(
        subprocess.check_output(
            ["git", "-C", str(ROOT), "ls-files", "--others", "--exclude-standard"],
            text=True,
        ).splitlines()
    )
    changed.add("evidence/p13-1218/r96-r97-scope.json")
    changed = sorted(name for name in changed if name)
    non_evidence = [name for name in changed if not name.startswith("evidence/")]
    numstat = subprocess.check_output(
        ["git", "-C", str(ROOT), "diff", "--numstat", "gdn-fused"], text=True
    ).splitlines()
    patch_files = [name for name in changed if name.endswith(".patch")]
    payload = {
        "base": "gdn-fused",
        "total_changed_files": len(changed),
        "non_evidence_files": non_evidence,
        "non_evidence_numstat": [
            line for line in numstat if line.split("\t")[-1] in non_evidence
        ],
        "patch_files": patch_files,
        "note": "Current working-tree scope; historical R94 scope remains in r94-scope.json.",
    }
    (EVIDENCE / "p13-1218/r96-r97-scope.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )


def main():
    counts = {}
    for relative in TARGETS:
        directory = EVIDENCE / relative
        (directory / "FILE-COUNT.txt").write_text("Tracked files at tip: 0\n")
        files = git_files("evidence/" + relative)
        (directory / "FILE-COUNT.txt").write_text(
            f"Tracked files at tip: {len(files)}\n"
        )
        update_manifest(directory / "MANIFEST.md", files, evidence_form=False)
        update_manifest(directory / "EVIDENCE-MANIFEST.md", files, evidence_form=True)
        counts[relative] = (len(files), md5(directory / "EVIDENCE-MANIFEST.md"))
    write_scope()
    update_global_manifest()
    update_index(counts)
    print(
        json.dumps(
            {"status": "PACKET_MANIFESTS_REFRESHED", "directories": len(counts)},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
