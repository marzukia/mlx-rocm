#!/usr/bin/env python3
"""Bank the preserved final R40i session with the record gates."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path("/tmp/r116-record-consolidation")
RAW = Path("/tmp/r40i-final-raw")
ROOT = REPO / "evidence/p13-1218/r40i-c9-restore"


def md5(path):
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(command, **kwargs):
    return subprocess.run(command, check=True, text=True, **kwargs)


def main():
    if not RAW.is_dir():
        raise SystemExit(f"missing raw capture: {RAW}")
    if ROOT.exists():
        raise SystemExit(f"bank already exists: {ROOT}")
    shutil.copytree(RAW, ROOT)
    scripts = ROOT / "scripts"
    scripts.mkdir(exist_ok=True)
    shutil.copy2("/tmp/r40i_final_driver.py", scripts / "r40i_final_driver.py")
    shutil.copy2("/tmp/r40i_final_analyze.py", scripts / "r40i_final_analyze.py")
    shutil.copy2(
        REPO / "evidence/p13-1218/r40h-pristine-board/scripts/r40e_scrub.py",
        scripts / "r40e_scrub.py",
    )
    run([sys.executable, str(scripts / "r40i_final_analyze.py")], cwd=REPO)
    capture_files = sorted(
        path
        for path in ROOT.rglob("*")
        if path.is_file() and path.name != "capture-md5sums.txt"
    )
    (ROOT / "capture-md5sums.txt").write_text(
        "".join(f"{md5(path)}  {path.relative_to(ROOT)}\n" for path in capture_files)
    )
    run([sys.executable, str(scripts / "r40e_scrub.py")], cwd=REPO)
    relative_root = str(ROOT.relative_to(REPO))
    run(
        [
            sys.executable,
            str(REPO / "scripts/evidence_path_scan.py"),
            relative_root,
            "--output",
            str(ROOT / "path-scan.json"),
        ],
        cwd=REPO,
        stdout=subprocess.DEVNULL,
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
    if wrap.returncode != 0:
        print(wrap.stdout, wrap.stderr)
        raise SystemExit("line-wrap gate failed")
    files = sorted(
        path
        for path in ROOT.rglob("*")
        if path.is_file()
        and path.name not in {"MANIFEST.md", "FILE-COUNT.txt", "MD5SUMS"}
    )
    sums = "".join(f"{md5(path)}  {path.relative_to(ROOT)}\n" for path in files)
    (ROOT / "MD5SUMS").write_text(sums)
    (ROOT / "MANIFEST.md").write_text(
        "# R40i final evidence manifest\n\nMD5SUMS contains the pre-publication digests. Raw originals remain on the host.\n\n"
        + sums
    )
    (ROOT / "FILE-COUNT.txt").write_text(
        "0 files including FILE-COUNT.txt, MANIFEST.md, and MD5SUMS\n"
    )
    actual = sum(1 for path in ROOT.rglob("*") if path.is_file())
    (ROOT / "FILE-COUNT.txt").write_text(
        f"{actual} files including FILE-COUNT.txt, MANIFEST.md, and MD5SUMS\n"
    )
    stated = int((ROOT / "FILE-COUNT.txt").read_text().split()[0])
    if actual != stated:
        raise SystemExit(f"file count mismatch: {actual} != {stated}")
    for line in sums.splitlines():
        digest, relative = line.split("  ", 1)
        if md5(ROOT / relative) != digest:
            raise SystemExit(f"digest mismatch: {relative}")
    print(
        json.dumps(
            {
                "bank": str(ROOT),
                "files": actual,
                "digested": len(files),
                "path_scan": "PASS",
                "line_wrap": "PASS",
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
