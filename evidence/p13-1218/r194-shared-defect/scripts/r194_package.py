#!/usr/bin/env python3
"""Run R194 evidence gates and write deterministic package metadata."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

LOCAL_REL = "evidence/p13-1218/r194-shared-defect"
META = {"MANIFEST.md", "MD5SUMS", "FILE-COUNT.txt"}


def digest(path):
    md5 = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            md5.update(chunk)
    return md5.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r194_package.py REPO_ROOT REPO_FOR_TOOLS")
    root = Path(sys.argv[1]).resolve()
    tools = Path(sys.argv[2]).resolve()
    local = root / LOCAL_REL
    scan = subprocess.run(
        [
            sys.executable,
            str(tools / "scripts/evidence_path_scan.py"),
            str(local),
            "--output",
            str(local / "path-scan.json"),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    wrap = subprocess.run(
        [sys.executable, str(tools / "scripts/line_wrap_check.py"), str(local)],
        text=True,
        capture_output=True,
        check=False,
    )
    write_json(
        local / "line-wrap.json",
        {
            "exit_code": wrap.returncode,
            "output": wrap.stdout + wrap.stderr,
            "verdict": "PASS" if wrap.returncode == 0 else "FAIL",
        },
    )
    if scan.returncode or wrap.returncode:
        raise RuntimeError(
            f"evidence gate failed: path={scan.returncode} wrap={wrap.returncode}\n{scan.stdout}\n{wrap.stdout}\n{wrap.stderr}"
        )
    write_json(
        local / "scrub-manifest.json",
        {
            "content_only": True,
            "git_authorship": "UNCHANGED",
            "raw_array_content_modified": False,
            "kernel_source_modified": False,
        },
    )
    files = sorted(path for path in local.rglob("*") if path.is_file())
    payload = [path for path in files if path.name not in META]
    manifest = [
        "# R194 evidence manifest",
        "",
        "RECORD_BASIS=evidence/p13-1218/r193-exactness-read/RULING-4269.md",
        "DECODE=FROZEN BUILD=NOT_RUN GPU_RUN=NOT_RUN PR=NOT_RUN MERGE=NOT_RUN",
        "VERDICT=INDEPENDENT_DEFECTS READ_B=FIRED PRIMARY_CAMPAIGN=K_8192",
        "",
        "MD5SUMS covers every file except MD5SUMS itself. FILE-COUNT.txt records total and coverage.",
        "",
        "## Payload",
        "",
    ]
    manifest.extend(f"- `{path.relative_to(local)}`" for path in payload)
    manifest.extend(
        [
            "",
            "## Metadata",
            "",
            "- `FILE-COUNT.txt`",
            "- `MANIFEST.md`",
            "- `MD5SUMS`",
            "",
        ]
    )
    (local / "MANIFEST.md").write_text("\n".join(manifest))
    (local / "FILE-COUNT.txt").write_text("")
    files = sorted(path for path in local.rglob("*") if path.is_file())
    md5_files = [path for path in files if path.name != "MD5SUMS"]
    payload_count = len([path for path in md5_files if path.name not in META])
    (local / "FILE-COUNT.txt").write_text(
        f"FILES_TOTAL={len(md5_files) + 1}\nMD5SUMS_COVERAGE={len(md5_files)}\nMANIFEST_PAYLOAD={payload_count}\n"
        "META_FILES=FILE-COUNT.txt,MANIFEST.md,MD5SUMS\nMD5SUMS_SELF_EXCLUSION=MD5SUMS\n"
    )
    files = sorted(path for path in local.rglob("*") if path.is_file())
    lines = [
        f"{digest(path)}  {path.relative_to(local)}"
        for path in files
        if path.name != "MD5SUMS"
    ]
    (local / "MD5SUMS").write_text("\n".join(lines) + "\n")
    files = sorted(path for path in local.rglob("*") if path.is_file())
    print(
        json.dumps(
            {
                "files_total": len(files),
                "md5_lines": len(lines),
                "path_scan": "PASS",
                "line_wrap": "PASS",
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
