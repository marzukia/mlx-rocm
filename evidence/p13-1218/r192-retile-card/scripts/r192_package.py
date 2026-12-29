#!/usr/bin/env python3
"""Run R192 evidence gates and write deterministic package metadata."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
REPO = Path(sys.argv[2]).resolve()
LOCAL = ROOT / "evidence/p13-1218/r192-retile-card"
META = {"MANIFEST.md", "MD5SUMS", "FILE-COUNT.txt"}


def digest(path):
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            md5.update(chunk)
            sha.update(chunk)
    return {"md5": md5.hexdigest(), "sha256": sha.hexdigest()}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def input_digests():
    paths = {path for path in (LOCAL / "attempt1").rglob("*") if path.is_file()}
    paths.update(
        [
            ROOT / "mlx/backend/rocm/flash_attention_wmma.hip",
            ROOT / "evidence/p13-1218/r190-work-equivalence/RULING-4267.md",
        ]
    )
    result = {
        str(path.relative_to(ROOT)): digest(path)
        for path in sorted(paths)
        if path.is_file()
    }
    write_json(LOCAL / "input-digests.json", result)


def run_gates():
    scan = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts/evidence_path_scan.py"),
            str(LOCAL),
            "--output",
            str(LOCAL / "path-scan.json"),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    wrap = subprocess.run(
        [sys.executable, str(REPO / "scripts/line_wrap_check.py"), str(LOCAL)],
        text=True,
        capture_output=True,
        check=False,
    )
    write_json(
        LOCAL / "line-wrap.json",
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


def main():
    input_digests()
    write_json(
        LOCAL / "scrub-manifest.json",
        {
            "content_only": True,
            "git_authorship": "UNCHANGED",
            "raw_csv_content_modified": False,
            "attempt_manifest": "attempt1/scrub-manifest.json",
        },
    )
    run_gates()
    files = sorted(path for path in LOCAL.rglob("*") if path.is_file())
    payload = [path for path in files if path.name not in META]
    manifest = [
        "# R192 evidence manifest",
        "",
        "RECORD_BASIS=65197e4aef98e5bc12a34f0aa94b35133755fa0b",
        "DECODE=FROZEN BUILD=NOT_RUN PR=NOT_RUN BOARD_RELABEL=NOT_RUN",
        "ATTEMPT=attempt1 STATUS=NUMERICAL_DEFECT ROUTE=ROUTE_NOT_TAKEN",
        "",
        "MD5SUMS covers every file except MD5SUMS itself. FILE-COUNT.txt records total and coverage.",
        "",
        "## Payload",
        "",
    ]
    manifest.extend(f"- `{path.relative_to(LOCAL)}`" for path in payload)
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
    (LOCAL / "MANIFEST.md").write_text("\n".join(manifest))
    (LOCAL / "FILE-COUNT.txt").write_text("")
    files = sorted(path for path in LOCAL.rglob("*") if path.is_file())
    md5_files = [path for path in files if path.name != "MD5SUMS"]
    payload_count = len([path for path in md5_files if path.name not in META])
    (LOCAL / "FILE-COUNT.txt").write_text(
        f"FILES_TOTAL={len(md5_files) + 1}\nMD5SUMS_COVERAGE={len(md5_files)}\nMANIFEST_PAYLOAD={payload_count}\n"
        "META_FILES=FILE-COUNT.txt,MANIFEST.md,MD5SUMS\nMD5SUMS_SELF_EXCLUSION=MD5SUMS\n"
    )
    files = sorted(path for path in LOCAL.rglob("*") if path.is_file())
    lines = [
        f"{digest(path)['md5']}  {path.relative_to(LOCAL)}"
        for path in files
        if path.name != "MD5SUMS"
    ]
    (LOCAL / "MD5SUMS").write_text("\n".join(lines) + "\n")
    files = sorted(path for path in LOCAL.rglob("*") if path.is_file())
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
