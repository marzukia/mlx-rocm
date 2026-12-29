#!/usr/bin/env python3
"""Run the R179 evidence gates and write deterministic package metadata."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path.cwd()
REPO = (
    Path(sys.argv[2]).resolve()
    if len(sys.argv) > 2
    else Path(__file__).resolve().parents[4]
)
META = {"MANIFEST.md", "MD5SUMS", "FILE-COUNT.txt"}


def md5(path):
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_gates():
    scan = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts/evidence_path_scan.py"),
            str(ROOT),
            "--output",
            str(ROOT / "path-scan.json"),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    wrap = subprocess.run(
        [sys.executable, str(REPO / "scripts/line_wrap_check.py"), str(ROOT)],
        text=True,
        capture_output=True,
        check=False,
    )
    (ROOT / "line-wrap.json").write_text(
        json.dumps(
            {
                "exit_code": wrap.returncode,
                "output": wrap.stdout + wrap.stderr,
                "verdict": "PASS" if wrap.returncode == 0 else "FAIL",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    if scan.returncode or wrap.returncode:
        raise RuntimeError(
            f"evidence gate failed: path={scan.returncode} wrap={wrap.returncode}"
        )


def main():
    run_gates()
    files = sorted(path for path in ROOT.rglob("*") if path.is_file())
    payload = [path for path in files if path.name not in META]
    manifest_lines = [
        "# R181 evidence manifest",
        "",
        "BASE=21751aa4d3d639127e615e79f7ba07ef188c2474",
        "DECODE=FROZEN BUILD=COMPLETED PR=NOT_RUN BOARD_RELABEL=NOT_RUN",
        "",
        "MD5SUMS covers every file except MD5SUMS itself. FILE-COUNT.txt records total and coverage.",
        "",
        "## Payload",
        "",
    ]
    manifest_lines.extend(f"- `{path.relative_to(ROOT)}`" for path in payload)
    manifest_lines.extend(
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
    (ROOT / "MANIFEST.md").write_text("\n".join(manifest_lines))
    files = sorted(path for path in ROOT.rglob("*") if path.is_file())
    md5_files = [path for path in files if path.name != "MD5SUMS"]
    payload_count = len([path for path in md5_files if path.name not in META])
    (ROOT / "FILE-COUNT.txt").write_text(
        f"FILES_TOTAL={len(md5_files) + 1}\n"
        f"MD5SUMS_COVERAGE={len(md5_files)}\n"
        f"MANIFEST_PAYLOAD={payload_count}\n"
        "META_FILES=FILE-COUNT.txt,MANIFEST.md,MD5SUMS\n"
        "MD5SUMS_SELF_EXCLUSION=MD5SUMS\n"
    )
    files = sorted(path for path in ROOT.rglob("*") if path.is_file())
    lines = [
        f"{md5(path)}  {path.relative_to(ROOT)}"
        for path in files
        if path.name != "MD5SUMS"
    ]
    (ROOT / "MD5SUMS").write_text("\n".join(lines) + "\n")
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
