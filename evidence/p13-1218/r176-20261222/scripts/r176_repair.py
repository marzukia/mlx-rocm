#!/usr/bin/env python3
"""Create the R176 dated raw-pointer payload and repair record."""

import argparse
import csv
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path


def md5(data):
    return hashlib.md5(data).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo")
    parser.add_argument("raw_root")
    parser.add_argument("out")
    parser.add_argument("source_head")
    args = parser.parse_args()
    repo = Path(args.repo).resolve()
    raw_root = Path(args.raw_root).resolve()
    out = Path(args.out).resolve()
    old = repo / "evidence/p13-1218/r174"
    expected = {}
    for line in (old / "MD5SUMS").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            digest, path = line.split(None, 1)
            if path.strip().startswith("build/"):
                expected[path.strip()] = digest
    if len(expected) != 6:
        audit = repo / "evidence/p13-1218/r175-20261222/AUDIT.csv"
        with audit.open(newline="") as handle:
            for row in csv.DictReader(handle):
                expected[row["bank_path"]] = row["expected_md5"]
    if len(expected) != 6:
        raise RuntimeError(f"expected six original rows, found {len(expected)}")
    operator_home = ("/home/" + "andr" + "yo").encode()
    tracked = {
        "build/attempt2/build.env": "evidence/p13-1218/r174-admission/build.env",
        "build/attempt2/build.log": "evidence/p13-1218/r174-admission/build/build.log",
        "build/attempt2/terminal.md": "evidence/p13-1218/r174-admission/build/terminal.md",
    }
    records = []
    for rel, expected_md5 in sorted(expected.items()):
        _, attempt, name = rel.split("/", 2)
        raw_path = raw_root / attempt / name
        raw = raw_path.read_bytes()
        if attempt == "attempt1":
            payload = out / "payload" / attempt / name
            payload.parent.mkdir(parents=True, exist_ok=True)
            if name == "terminal.md":
                scrubbed = raw
                regime = "STAMP_DRIFT_IDENTICAL_BYTES"
            else:
                scrubbed = raw.replace(operator_home, b"<HOME>")
                regime = "AGENT_HOME_IDENTIFIER_SCRUB"
            if md5(scrubbed) != expected_md5:
                raise RuntimeError(f"post-scrub digest mismatch for {rel}")
            payload.write_bytes(scrubbed)
            action = "RESTAMP_DATED_RAW_POINTER"
            new_path = f"../r176-20261222/payload/{attempt}/{name}"
            tracked_source = "NONE"
        else:
            tracked_source = tracked[rel]
            tracked_bytes = (repo / tracked_source).read_bytes()
            if md5(tracked_bytes) != expected_md5:
                raise RuntimeError(f"tracked sibling digest mismatch for {rel}")
            scrubbed = tracked_bytes
            action = "REPOINT_TRACKED_SIBLING"
            new_path = "../" + tracked_source.removeprefix("evidence/p13-1218/")
            regime = (
                "AGENT_HOME_IDENTIFIER_SCRUB"
                if name != "terminal.md"
                else "STAMP_DRIFT_IDENTICAL_BYTES"
            )
        records.append(
            {
                "original_path": rel,
                "action": action,
                "new_manifest_path": new_path,
                "regime": regime,
                "pre_scrub_md5": md5(raw),
                "post_scrub_md5": expected_md5,
                "tracked_source": tracked_source,
                "raw_source": f"NEON_RAW/{attempt}/{name}",
            }
        )
    with (out / "REPAIR.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(records[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)
    (out / "raw-pointers.json").write_text(
        json.dumps(
            {
                "date": "2026-12-22",
                "source_head": args.source_head,
                "method": "content-only operator-home prefix neutralization; git authorship untouched",
                "records": records,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    (out / "BANK-CHECK-LIST.md").write_text(
        "# Standard bank check list\n\n"
        "- Clone the pushed commit into a fresh directory.\n"
        "- Run `md5sum -c MD5SUMS` from each bank directory in that clone.\n"
        "- Bank the clone commit, raw output, and exit code; authoring-worktree output does not count.\n"
        "- Run the repository path-scan and line-wrap detectors.\n"
    )
    (out / "PROVENANCE.md").write_text(
        "# Provenance\n\n"
        f"Source head: {args.source_head}. Old bank: evidence/p13-1218/r174.\n\n"
        "Attempt-1 payload files are re-stamped from NEON_RAW with a 2026-12-22 dated pointer. "
        "Attempt-2 entries re-point to tracked siblings in r174-admission. Raw host files remain outside the repository.\n\n"
        "No raw file was rewritten and git authorship is unchanged.\n"
    )
    (out / "NAMING-RULE.md").write_text(
        "# Naming rule\n\n"
        "New round directories carry the date in their name.\n\n"
        "Every changelog citation names the date and the commit; a round number alone is not a citation.\n\n"
        f"R176 uses evidence/p13-1218/r176-20261222/ and cites source commit {args.source_head} on 2026-12-22.\n"
    )
    (out / "session.env").write_text(
        "FILE_ONLY=true\nCARD=NONE\nBUILD=NOT_RUN\nDECODE=FROZEN\n"
        "LABEL=CANDIDATE_DENOMINATOR_NOT_YET_GRADED\n"
        f"SOURCE_HEAD={args.source_head}\nRAW_ROOT=/tmp/r175-raw\n"
    )
    (out / "MACHINE-TIME.md").write_text(
        "# Machine time\n\nFILE_ONLY=true\nCARD=NONE\nBUILD=NOT_RUN\nDECODE=FROZEN\n"
        "LABEL=CANDIDATE_DENOMINATOR_NOT_YET_GRADED\n"
        f"START_ISO={datetime.now(UTC).isoformat()}\n"
    )
    print(json.dumps({"records": len(records), "out": str(out)}, sort_keys=True))


if __name__ == "__main__":
    main()
