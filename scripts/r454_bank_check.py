#!/usr/bin/env python3
"""Check R454 evidence-bank MD5 entries against files at a Git head."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def git_output(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True)


def md5(path):
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tracked_paths(repo, head, bank):
    try:
        relative = bank.resolve().relative_to(repo.resolve())
    except ValueError:
        relative = None
    args = ["ls-tree", "-r", "--name-only", head]
    if relative is not None:
        args += ["--", relative.as_posix()]
    paths = set(git_output(repo, *args).splitlines())
    if relative is not None:
        prefix = relative.as_posix().rstrip("/") + "/"
        paths = {path[len(prefix) :] for path in paths if path.startswith(prefix)}
    return paths


def check_bank(repo, head, bank):
    result = {
        "bank": str(bank),
        "head": head,
        "entries": 0,
        "missing_from_head": [],
        "md5_failures": [],
        "untracked_artifacts": [],
    }
    sums = bank / "MD5SUMS"
    if not sums.is_file():
        result["status"] = "FAIL"
        result["error"] = "MD5SUMS missing"
        return result
    tracked = tracked_paths(repo, head, bank)
    for line in sums.read_text().splitlines():
        if not line.strip():
            continue
        expected, relative = line.split("  ", 1)
        result["entries"] += 1
        path = bank / relative
        if relative not in tracked:
            result["missing_from_head"].append(relative)
        if not path.is_file():
            result["md5_failures"].append({"path": relative, "error": "file missing"})
        elif md5(path) != expected:
            result["md5_failures"].append(
                {"path": relative, "error": "digest mismatch"}
            )
    artifacts = bank / "UNTRACKED-ARTIFACTS.txt"
    if artifacts.exists():
        result["untracked_artifacts"] = artifacts.read_text().splitlines()
    result["status"] = (
        "PASS"
        if not (
            result["missing_from_head"]
            or result["md5_failures"]
            or result["untracked_artifacts"]
        )
        else "FAIL"
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("banks", nargs="+")
    args = parser.parse_args()
    banks = [Path(item).resolve() for item in args.banks]
    repo = Path(args.repo).resolve() if args.repo else banks[0].parent
    if not args.repo:
        try:
            repo = Path(
                git_output(banks[0], "rev-parse", "--show-toplevel").strip()
            ).resolve()
        except subprocess.CalledProcessError:
            parser.error("--repo is required for banks outside a Git worktree")
    results = [check_bank(repo, args.head, bank) for bank in banks]
    for result in results:
        print(json.dumps(result, sort_keys=True))
    return 0 if all(result["status"] == "PASS" for result in results) else 1


if __name__ == "__main__":
    sys.exit(main())
