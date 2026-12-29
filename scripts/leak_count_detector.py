#!/usr/bin/env python3
"""Reproducible fleet-identifier counts for a Git tree and an optional diff."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

PATTERNS = {
    "hostname": re.compile(r"marzuki-[A-Za-z0-9_-]+", re.IGNORECASE),
    "tailnet": re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b"),
    "operator": re.compile(r"andryo", re.IGNORECASE),
    "operator_home": re.compile(r"/home/andryo", re.IGNORECASE),
    "guest_user": re.compile(r"neonvm@", re.IGNORECASE),
    "guest_lan": re.compile(r"192\.168\.122\.\d+"),
    "guest_models": re.compile(r"/mnt/models", re.IGNORECASE),
    "personal_domain": re.compile(r"junkyard\.sh", re.IGNORECASE),
    "personal_email": re.compile(r"[A-Za-z0-9_.-]+@ag\.mrzk\.io", re.IGNORECASE),
}
for persona in (
    "cloudy",
    "monky",
    "franky",
    "frank",
    "piboy",
    "warden",
    "polly",
    "janky",
):
    PATTERNS[f"persona_{persona}"] = re.compile(rf"\b{persona}\b", re.IGNORECASE)


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True)


def new_scope():
    return {"classes": {}, "total_lines": 0, "total_occurrences": 0, "files": set()}


def add_text(scope, relative, text, include_path=True):
    lines = text.splitlines()
    for name, pattern in PATTERNS.items():
        content_lines = sum(1 for line in lines if pattern.search(line))
        content_occurrences = len(pattern.findall(text))
        path_lines = int(bool(pattern.search(relative))) if include_path else 0
        path_occurrences = len(pattern.findall(relative)) if include_path else 0
        if not content_lines and not path_lines:
            continue
        item = scope["classes"].setdefault(
            name,
            {
                "content_lines": 0,
                "path_lines": 0,
                "content_occurrences": 0,
                "path_occurrences": 0,
                "files": set(),
            },
        )
        item["content_lines"] += content_lines
        item["path_lines"] += path_lines
        item["content_occurrences"] += content_occurrences
        item["path_occurrences"] += path_occurrences
        item["files"].add(relative)
        scope["files"].add(relative)
        scope["total_lines"] += content_lines + path_lines
        scope["total_occurrences"] += content_occurrences + path_occurrences


def finish_scope(scope):
    classes = {}
    for name, item in scope["classes"].items():
        classes[name] = {
            "content_lines": item["content_lines"],
            "path_lines": item["path_lines"],
            "content_occurrences": item["content_occurrences"],
            "path_occurrences": item["path_occurrences"],
            "total_lines": item["content_lines"] + item["path_lines"],
            "total_occurrences": item["content_occurrences"] + item["path_occurrences"],
            "files": sorted(item["files"]),
        }
    return {
        "classes": classes,
        "total_lines": scope["total_lines"],
        "total_occurrences": scope["total_occurrences"],
        "files": sorted(scope["files"]),
    }


def tracked_files(root):
    output = git(root, "ls-files", "-z")
    return [item for item in output.split("\0") if item]


def scan_tree(root, engine_only=False):
    scope = new_scope()
    for relative in tracked_files(root):
        if engine_only and not relative.startswith(("mlx/", "python/")):
            continue
        path = root / relative
        if path.resolve() == Path(__file__).resolve():
            continue
        add_text(scope, relative, path.read_text(errors="replace"))
    return finish_scope(scope)


def added_by_file(root, base, head, engine_only=False):
    args = ["diff", "--unified=0", base, head, "--"]
    if engine_only:
        args += ["mlx", "python"]
    lines = git(root, *args).splitlines()
    result = {}
    current = None
    for line in lines:
        if line.startswith("+++ b/"):
            current = line[6:]
            result.setdefault(current, [])
        elif (
            line.startswith("+") and not line.startswith("+++") and current is not None
        ):
            result[current].append(line[1:])
    try:
        script_relative = Path(__file__).resolve().relative_to(root).as_posix()
    except ValueError:
        script_relative = None
    if script_relative is not None:
        result.pop(script_relative, None)
    return result


def scan_diff(root, base, head, engine_only=False):
    scope = new_scope()
    for relative, lines in added_by_file(root, base, head, engine_only).items():
        add_text(scope, relative, "\n".join(lines))
    return finish_scope(scope)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--base")
    parser.add_argument("--label", default="scan")
    parser.add_argument("--output")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    head = git(root, "rev-parse", "HEAD").strip()
    result = {
        "label": args.label,
        "root": str(root),
        "head": head,
        "script": "scripts/leak_count_detector.py",
        "script_md5": md5_file(__file__),
        "counting": "line hits and regex occurrences in tracked file contents and relative paths; diff scopes count added lines and their file paths",
        "self_excluded": True,
        "scopes": {
            "tree": scan_tree(root),
            "engine_tree": scan_tree(root, engine_only=True),
        },
    }
    if args.base:
        base = git(root, "rev-parse", args.base).strip()
        result["base"] = base
        result["scopes"]["diff"] = scan_diff(root, base, head)
        result["scopes"]["engine_diff"] = scan_diff(root, base, head, engine_only=True)
    result["verdict"] = "FAIL" if result["scopes"]["tree"]["total_lines"] else "PASS"
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        Path(args.output).write_text(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
