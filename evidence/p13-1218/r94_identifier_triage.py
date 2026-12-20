#!/usr/bin/env python3
"""Triages the constructed operator surface without publishing pattern literals."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "r94-identifier-triage.json"
SELF = {str(Path(__file__).relative_to(ROOT)), str(OUT.relative_to(ROOT))}


def fragment_regex(fragments):
    return re.compile(
        r"\s*\+\s*".join(r"[\"']" + re.escape(x) + r"[\"']" for x in fragments)
    )


def main():
    patterns = json.loads(os.environ["PERSONA_PATTERNS_JSON"])
    if not os.environ.get("PERSONA_PATTERN_SOURCE"):
        raise RuntimeError("PERSONA_PATTERN_SOURCE is required")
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
    ).decode()
    documents = []
    for name in raw.split("\0"):
        if not name or name in SELF:
            continue
        path = ROOT / name
        try:
            data = path.read_bytes()
        except OSError:
            continue
        if b"\0" in data[:8192]:
            continue
        documents.append((name, data.decode("utf-8", "replace")))

    compiled = {
        family: [fragment_regex(x) for x in patterns["constructed"][family]]
        for family in ("operator_name", "operator_home_path")
    }
    matches = {family: [] for family in compiled}
    for family, matchers in compiled.items():
        for name, content in documents:
            for matcher in matchers:
                for match in matcher.finditer(content):
                    matches[family].append(
                        {
                            "file": name,
                            "line": content.count("\n", 0, match.start()) + 1,
                            "start": match.start(),
                            "end": match.end(),
                        }
                    )

    home_by_line = {(x["file"], x["line"]) for x in matches["operator_home_path"]}
    classes = {
        "true_constructed_identifiers": [],
        "concatenation_false_positives": [],
    }
    for match in matches["operator_name"]:
        key = (match["file"], match["line"])
        branch = (
            "concatenation_false_positives"
            if key in home_by_line
            else "true_constructed_identifiers"
        )
        classes[branch].append(match)

    def summary(items):
        return {
            "lines": len({(x["file"], x["line"]) for x in items}),
            "files": len({x["file"] for x in items}),
            "occurrences": len(items),
            "samples": [{"file": x["file"], "line": x["line"]} for x in items[:3]],
        }

    known = patterns["counted_not_actionable"]
    known_doc = next(content for name, content in documents if name == known["file"])
    known_matches = []
    for family in known["classes"]:
        for matcher in [fragment_regex(x) for x in patterns["constructed"][family]]:
            known_matches.extend(matcher.finditer(known_doc))
    if len(known_matches) != known["expected_instances"]:
        raise RuntimeError("counted-not-actionable instance mismatch")

    result = {
        "status": "R94_IDENTIFIER_TRIAGE",
        "classification": "operator-name matches nested in a constructed operator-home-path match are concatenation false positives for the operator-name class; the home-path match itself remains real",
        "true_constructed_identifiers": summary(
            classes["true_constructed_identifiers"]
        ),
        "concatenation_false_positives": summary(
            classes["concatenation_false_positives"]
        ),
        "counted_not_actionable": {
            "instances": len(known_matches),
            "lines": len(
                {known_doc.count("\n", 0, x.start()) + 1 for x in known_matches}
            ),
            "classes": known["classes"],
        },
        "body_triaged_number": summary(classes["true_constructed_identifiers"])[
            "lines"
        ],
        "pattern_source": "environment: PERSONA_PATTERNS_JSON; private source selected by PERSONA_PATTERN_SOURCE",
    }
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
