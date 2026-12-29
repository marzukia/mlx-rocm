#!/usr/bin/env python3
"""Environment-driven R93 identifier scan with three reported scopes."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
REGISTER = OUT / "r91-identifier-families.txt"
SCAN_OUTPUT = OUT / "r91-identifier-scan.json"


def load_patterns():
    raw = os.environ.get("PERSONA_PATTERNS_JSON")
    if not raw:
        raise RuntimeError("PERSONA_PATTERNS_JSON is required")
    if not os.environ.get("PERSONA_PATTERN_SOURCE"):
        raise RuntimeError("PERSONA_PATTERN_SOURCE is required")
    return json.loads(raw)


def tracked_files():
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
        ]
    )
    excluded = {str(REGISTER.relative_to(ROOT)), str(SCAN_OUTPUT.relative_to(ROOT))}
    return [
        ROOT / name
        for name in raw.decode().split("\0")
        if name and name not in excluded
    ]


def text(path):
    data = path.read_bytes()
    if b"\0" in data[:8192]:
        return None
    return data.decode("utf-8", "replace")


def documents(files):
    result = []
    for path in files:
        content = text(path)
        if content is not None:
            result.append((path, content))
    return result


def line_number(content, match):
    return content.count("\n", 0, match.start())


def direct_scan(docs, patterns):
    families = {}
    actionable_files = set()
    actionable_occurrences = 0
    actionable = set(patterns["actionable"])
    for family, literals in patterns["direct"].items():
        regexes = patterns.get("direct_regex", {}).get(family, [])
        sources = regexes if regexes else [re.escape(literal) for literal in literals]
        matchers = [re.compile(source, re.IGNORECASE) for source in sources]
        occurrences = 0
        lines = 0
        hit_files = set()
        for path, content in docs:
            file_occurrences = 0
            file_lines = set()
            for matcher in matchers:
                for match in matcher.finditer(content):
                    file_occurrences += 1
                    file_lines.add(line_number(content, match))
            if file_occurrences:
                hit_files.add(str(path.relative_to(ROOT)))
                occurrences += file_occurrences
                lines += len(file_lines)
        families[family] = {
            "occurrences": occurrences,
            "lines": lines,
            "files": len(hit_files),
        }
        if family in actionable:
            actionable_occurrences += occurrences
            actionable_files.update(hit_files)
    return {
        "families": families,
        "actionable_occurrences": actionable_occurrences,
        "actionable_files": sorted(actionable_files),
        "expected_reference_families": sorted(set(patterns["direct"]) - actionable),
    }


def fragment_regex(fragments):
    parts = [r"[\"']" + re.escape(fragment) + r"[\"']" for fragment in fragments]
    return re.compile(r"\s*\+\s*".join(parts))


def constructed_scan(docs, patterns):
    compiled = {
        name: [fragment_regex(fragments) for fragments in fragment_lists]
        for name, fragment_lists in patterns["constructed"].items()
    }
    forms = {}
    for name, matchers in compiled.items():
        lines = 0
        occurrences = 0
        hit_files = set()
        for path, content in docs:
            file_occurrences = 0
            file_lines = set()
            for matcher in matchers:
                for match in matcher.finditer(content):
                    file_occurrences += 1
                    file_lines.add(line_number(content, match))
            if file_occurrences:
                hit_files.add(str(path.relative_to(ROOT)))
                occurrences += file_occurrences
                lines += len(file_lines)
        forms[name] = {
            "lines": lines,
            "occurrences": occurrences,
            "files": len(hit_files),
        }
    known = patterns["counted_not_actionable"]
    known_doc = next(
        content
        for path, content in docs
        if str(path.relative_to(ROOT)) == known["file"]
    )
    instances = 0
    matched_lines = set()
    for name in known["classes"]:
        for matcher in compiled[name]:
            for match in matcher.finditer(known_doc):
                instances += 1
                matched_lines.add(line_number(known_doc, match))
    if instances != known["expected_instances"]:
        raise RuntimeError(
            f"counted-not-actionable instances={instances}, expected={known['expected_instances']}"
        )
    return {
        "forms": forms,
        "counted_not_actionable": {
            "file": known["file"],
            "classes": known["classes"],
            "instances": instances,
            "lines": len(matched_lines),
            "class_line_hits": instances,
        },
    }


def register_self_reference(patterns):
    content = text(REGISTER) or ""
    direct = 0
    for literals in patterns["direct"].values():
        direct += sum(content.lower().count(literal.lower()) for literal in literals)
    constructed = 0
    for fragment_lists in patterns["constructed"].values():
        for fragments in fragment_lists:
            constructed += len(fragment_regex(fragments).findall(content))
    return {
        "file": str(REGISTER.relative_to(ROOT)),
        "direct_occurrences": direct,
        "constructed_occurrences": constructed,
        "files": 1,
    }


def main():
    patterns = load_patterns()
    files = tracked_files()
    docs = documents(files)
    result = {
        "status": "R93_IDENTIFIER_SCAN",
        "pattern_source": "environment: PERSONA_PATTERNS_JSON; private source selected by PERSONA_PATTERN_SOURCE",
        "tracked_paths_seen": len(files),
        "text_files_scanned": len(docs),
        "direct": direct_scan(docs, patterns),
        "constructed": constructed_scan(docs, patterns),
        "register_self_reference": register_self_reference(patterns),
    }
    SCAN_OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "text_files_scanned": len(docs),
                "direct_actionable": result["direct"]["actionable_occurrences"],
                "register_direct": result["register_self_reference"][
                    "direct_occurrences"
                ],
                "register_constructed": result["register_self_reference"][
                    "constructed_occurrences"
                ],
                "counted_not_actionable": result["constructed"][
                    "counted_not_actionable"
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
