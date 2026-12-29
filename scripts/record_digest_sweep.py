#!/usr/bin/env python3
"""Sweep evidence digests with RULING-4471 classes and forward bank coverage.

The forward bank exemption set is exactly MD5SUMS and MANIFEST.md. Present-but-unlisted
files are printed state, never a pass/fail gate. Dropped entries between paired previous
and active lists are gated at zero; unreadable entries remain named with reasons.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

LINE_RE = re.compile(r"^([0-9a-fA-F]{32})\s+\*?(.+)$")
PAIRED_RE = re.compile(r"^(.*)\.pre-r419(?:-\d+)?$")
FORWARD_EXEMPTIONS = {"MD5SUMS", "MANIFEST.md"}


def md5(path):
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative(path, root):
    return path.relative_to(root).as_posix()


def normalize(path):
    return path.removeprefix("./")


def git_lines(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).splitlines()


def digest_entries(path):
    for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        if not line or line.startswith("#"):
            continue
        match = LINE_RE.match(line)
        if match:
            yield number, match.group(1), match.group(2)


def check_list(list_path, base, root, display=None):
    result = {
        "list": display or relative(list_path, root),
        "ok": 0,
        "mismatch": [],
        "unreadable": [],
        "listed": set(),
    }
    for number, expected, rel in digest_entries(list_path):
        result["listed"].add(normalize(rel))
        target = base / rel
        try:
            if not target.is_file():
                raise FileNotFoundError("not a file")
            actual = md5(target)
        except (OSError, FileNotFoundError) as exc:
            result["unreadable"].append(
                {"line": number, "path": rel, "reason": str(exc)}
            )
            continue
        if actual.lower() != expected.lower():
            result["mismatch"].append(
                {"line": number, "path": rel, "expected": expected, "actual": actual}
            )
        else:
            result["ok"] += 1
    return result


def active_lists(root):
    evidence = root / "evidence"
    lists = [(path, path.parent) for path in sorted(evidence.rglob("MD5SUMS"))]
    lists.append((evidence / "EVIDENCE-MANIFEST.md", evidence))
    return lists


def paired_lists(root):
    evidence = root / "evidence"
    paths = set(evidence.rglob("MD5SUMS.pre-r419*"))
    paths.update(evidence.glob("EVIDENCE-MANIFEST.md.pre-r419*"))
    result = []
    for path in sorted(paths):
        match = PAIRED_RE.match(path.name)
        if not match:
            continue
        active = path.with_name(match.group(1))
        base = path.parent if active.name == "MD5SUMS" else root / "evidence"
        result.append((path, active, base))
    return result


def present_unlisted(list_path, base, recursive):
    listed = {normalize(rel) for _, _, rel in digest_entries(list_path)}
    present = set()
    paths = base.rglob("*") if recursive else base.iterdir()
    for path in paths:
        if not path.is_file():
            continue
        if (
            path.name in FORWARD_EXEMPTIONS
            or "__pycache__" in path.parts
            or path.suffix == ".pyc"
        ):
            continue
        present.add(path.relative_to(base).as_posix())
    return sorted(present - listed)


def top_present_unlisted(root, top_list):
    evidence = root / "evidence"
    listed = {normalize(rel) for _, _, rel in digest_entries(top_list)}
    present = set()
    for path in evidence.rglob("*"):
        if not path.is_file():
            continue
        if path.name.startswith("MD5SUMS") or path.name.startswith(
            "EVIDENCE-MANIFEST.md"
        ):
            continue
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        present.add(path.relative_to(evidence).as_posix())
    return sorted(present - listed)


def unreadable_comment_paths(active):
    prefix = "# UNREADABLE-R419 "
    result = set()
    for line in active.read_text(errors="replace").splitlines():
        if not line.startswith(prefix):
            continue
        payload = line[len(prefix) :].split(" reason=", 1)[0]
        match = LINE_RE.match(payload)
        if match:
            result.add(normalize(match.group(2)))
    return result


def added_since(root, base_ref):
    result = subprocess.run(
        [
            "git",
            "diff",
            "--name-only",
            "--diff-filter=A",
            f"{base_ref}..HEAD",
            "--",
            "evidence",
        ],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "git diff failed")
    added = {line for line in result.stdout.splitlines() if line}
    added.update(
        git_lines(root, "ls-files", "--others", "--exclude-standard", "evidence")
    )
    return added


def forward_coverage(root, base_ref):
    added = added_since(root, base_ref)
    evidence = root / "evidence"
    banks = set()
    for rel in added:
        path = root / rel
        if path.name == "MD5SUMS":
            banks.add(path.parent)
            continue
        for parent in path.parents:
            if parent == evidence:
                break
            if (parent / "MD5SUMS").exists():
                banks.add(parent)
                break
    new_banks = set()
    for bank in banks:
        list_rel = relative(bank / "MD5SUMS", root)
        result = subprocess.run(
            ["git", "cat-file", "-e", f"{base_ref}:{list_rel}"],
            cwd=root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if result.returncode != 0:
            new_banks.add(bank)
    records = []
    for bank in sorted(new_banks):
        bank_rel = relative(bank, root)
        tracked = set(git_lines(root, "ls-files", bank_rel))
        tracked.update(
            git_lines(root, "ls-files", "--others", "--exclude-standard", bank_rel)
        )
        tracked_rel = {Path(item).relative_to(bank_rel).as_posix() for item in tracked}
        list_path = bank / "MD5SUMS"
        listed = {normalize(rel) for _, _, rel in digest_entries(list_path)}
        missing = sorted(tracked_rel - listed - FORWARD_EXEMPTIONS)
        records.append(
            {
                "bank": bank_rel,
                "tracked": len(tracked_rel),
                "listed": len(listed),
                "missing": missing,
            }
        )
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--base-ref", default="HEAD^")
    parser.add_argument("--json", dest="json_out")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    exceptions = json.loads(
        (root / "scripts/record_digest_sweep_exceptions.json").read_text()
    )
    expected_mismatch = {
        (x["list"], x["path"]) for x in exceptions["preexisting_mismatch"]
    }
    expected_unreadable = {
        (x["list"], x["path"]) for x in exceptions["preexisting_unreadable"]
    }
    lists = active_lists(root)
    results = [check_list(path, base, root) for path, base in lists]
    recursive_absent = {}
    top_level_absent = {}
    for (path, base), result in zip(lists[:-1], results[:-1]):
        recursive_absent[result["list"]] = present_unlisted(path, base, recursive=True)
        top_level_absent[result["list"]] = present_unlisted(path, base, recursive=False)
    top_manifest_absent = top_present_unlisted(root, lists[-1][0])
    paired_results = []
    dropped = set()
    dropped_by_bank = {}
    for paired, active, base in paired_lists(root):
        display = relative(active, root)
        result = check_list(paired, base, root, display=display)
        paired_results.append(result)
        previous = {normalize(rel) for _, _, rel in digest_entries(paired)}
        current = {normalize(rel) for _, _, rel in digest_entries(active)}
        preserved = current | unreadable_comment_paths(active)
        bank_dropped = previous - preserved
        dropped_by_bank[display] = sorted(bank_dropped)
        dropped.update((display, rel) for rel in bank_dropped)
    actual_mismatch = {
        (result["list"], item["path"])
        for result in results
        for item in result["mismatch"]
    }
    actual_unreadable = {
        (result["list"], item["path"])
        for result in results + paired_results
        for item in result["unreadable"]
    }
    unexpected_mismatch = actual_mismatch - expected_mismatch
    missing_mismatch = expected_mismatch - actual_mismatch
    unexpected_unreadable = actual_unreadable - expected_unreadable
    missing_unreadable = expected_unreadable - actual_unreadable
    git_ok = True
    try:
        forward_banks = forward_coverage(root, args.base_ref)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        git_ok = False
        forward_banks = []
        print(f"GIT_BASE=FAIL {exc}")
    forward_ok = git_ok and all(not item["missing"] for item in forward_banks)
    checks = {
        "checksum_mismatch": not unexpected_mismatch and not missing_mismatch,
        "dropped_entries": not dropped,
        "unreadable_entries": not unexpected_unreadable and not missing_unreadable,
        "forward_bank_coverage": forward_ok,
    }
    for (path, base), result in zip(lists, results):
        print(
            f"LIST {result['list']} OK={result['ok']} MISMATCH={len(result['mismatch'])} "
            f"UNREADABLE={len(result['unreadable'])} RECURSIVE_UNLISTED={len(recursive_absent.get(result['list'], []))} "
            f"TOP_LEVEL_ONLY_UNLISTED={len(top_level_absent.get(result['list'], []))}"
        )
    for result in paired_results:
        print(f"PAIRED {result['list']} UNREADABLE={len(result['unreadable'])}")
    for bank, paths in sorted(dropped_by_bank.items()):
        print(f"DROPPED {bank} COUNT={len(paths)}")
    for item in forward_banks:
        print(
            f"FORWARD_BANK {item['bank']} TRACKED={item['tracked']} LISTED={item['listed']} MISSING={len(item['missing'])}"
        )
        for path in item["missing"]:
            print(f"FORWARD_MISSING {item['bank']} {path}")
    for item in exceptions["preexisting_mismatch"]:
        print(
            f"NAMED_MISMATCH {item['list']} {item['path']} SOURCE_TIP={exceptions['source_tip']}"
        )
    for item in exceptions["preexisting_unreadable"]:
        print(
            f"NAMED_UNREADABLE {item['list']} {item['path']} REASON={item.get('reason', 'unreadable')}"
        )
    for label, mapping in (
        ("RECURSIVE", recursive_absent),
        ("TOP_LEVEL_ONLY", top_level_absent),
    ):
        largest = sorted(mapping.items(), key=lambda item: (-len(item[1]), item[0]))[
            :10
        ]
        for bank, paths in largest:
            print(f"LARGEST_{label} {bank} COUNT={len(paths)}")
    recursive_total = sum(len(x) for x in recursive_absent.values())
    top_level_total = sum(len(x) for x in top_level_absent.values())
    print(
        f"TOTAL OK={sum(x['ok'] for x in results)} MISMATCH={len(actual_mismatch)} "
        f"UNREADABLE={len(actual_unreadable)} DROPPED={len(dropped)} "
        f"RECURSIVE_UNLISTED={recursive_total} TOP_LEVEL_ONLY_UNLISTED={top_level_total} "
        f"TOP_MANIFEST_UNLISTED={len(top_manifest_absent)}"
    )
    print(
        f"UNEXPECTED MISMATCH={len(unexpected_mismatch)} MISSING_MISMATCH={len(missing_mismatch)} "
        f"UNEXPECTED_UNREADABLE={len(unexpected_unreadable)} MISSING_UNREADABLE={len(missing_unreadable)} "
        f"FORWARD_MISSING={sum(len(x['missing']) for x in forward_banks)}"
    )
    print(
        f"PRESENT_UNLISTED=PRINTED_STATE RECURSIVE={recursive_total} "
        f"TOP_LEVEL_ONLY={top_level_total} TOP_MANIFEST={len(top_manifest_absent)}"
    )
    for name, passed in checks.items():
        print(f"ACCEPTANCE_{name}={'PASS' if passed else 'FAIL'}")
    overall = all(checks.values())
    print(
        f"ACCEPTANCE={'PASS' if overall else 'FAIL'} BASE_REF={args.base_ref} SOURCE_TIP={exceptions['source_tip']}"
    )
    if args.json_out:
        payload = {
            "root": str(root),
            "base_ref": args.base_ref,
            "source_tip": exceptions["source_tip"],
            "results": results,
            "paired_results": paired_results,
            "recursive_absent_from_list": recursive_absent,
            "top_level_only_absent_from_list": top_level_absent,
            "top_manifest_absent_from_list": top_manifest_absent,
            "dropped_by_bank": dropped_by_bank,
            "forward_banks": forward_banks,
            "unexpected": {
                "mismatch": sorted(unexpected_mismatch),
                "missing_mismatch": sorted(missing_mismatch),
                "unreadable": sorted(unexpected_unreadable),
                "missing_unreadable": sorted(missing_unreadable),
                "dropped": sorted(dropped),
            },
            "checks": checks,
            "acceptance": overall,
        }
        Path(args.json_out).write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=list) + "\n"
        )
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
