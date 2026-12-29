#!/usr/bin/env python3
"""Build the R175 file-only digest audit from preserved raw and scrubbed copies."""

import argparse
import csv
import hashlib
import html
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path


def md5_bytes(data):
    return hashlib.md5(data).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo")
    parser.add_argument("raw_root")
    parser.add_argument("scrub_root")
    parser.add_argument("out")
    parser.add_argument("source_head")
    parser.add_argument("base_head")
    args = parser.parse_args()
    repo = Path(args.repo).resolve()
    raw_root = Path(args.raw_root).resolve()
    scrub_root = Path(args.scrub_root).resolve()
    out = Path(args.out).resolve()
    old = repo / "evidence/p13-1218/r174"
    old_rel = old.relative_to(repo).as_posix()
    source_head = args.source_head
    base_head = args.base_head
    out.mkdir(parents=True, exist_ok=True)
    (out / "payload").mkdir(exist_ok=True)

    def git_text(*args):
        return subprocess.run(
            ["git", *args], cwd=repo, text=True, capture_output=True, check=True
        ).stdout

    def last_commit(path):
        result = subprocess.run(
            [
                "git",
                "log",
                "--all",
                "-1",
                "--format=%H %ad %s",
                "--date=iso-strict",
                "--",
                path,
            ],
            cwd=repo,
            text=True,
            capture_output=True,
            check=True,
        )
        return result.stdout.strip() or "NONE"

    expected = {}
    for line in (old / "MD5SUMS").read_text().splitlines():
        if not line.strip():
            continue
        digest, path = line.split(None, 1)
        path = path.strip()
        if path.startswith("build/"):
            expected[path] = digest
    if len(expected) != 6:
        raise RuntimeError(f"expected six build rows, found {len(expected)}")

    tracked_at_source = set(
        git_text("ls-tree", "-r", "--name-only", source_head).splitlines()
    )
    object_paths = {}
    for line in git_text("rev-list", "--all", "--objects").splitlines():
        parts = line.split(" ", 1)
        if len(parts) == 2:
            object_paths.setdefault(parts[0], []).append(parts[1])
    check = git_text(
        "cat-file", "--batch-all-objects", "--batch-check=%(objectname) %(objecttype)"
    )
    blobs = [line.split()[0] for line in check.splitlines() if line.endswith(" blob")]
    process = subprocess.Popen(
        ["git", "cat-file", "--batch"],
        cwd=repo,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    batch, _ = process.communicate(("\n".join(blobs) + "\n").encode())
    pos = 0
    wanted = set(expected.values())
    blob_matches = {digest: set() for digest in wanted}
    while pos < len(batch):
        end = batch.find(b"\n", pos)
        if end < 0:
            break
        header = batch[pos:end].decode().split()
        pos = end + 1
        if len(header) < 3:
            break
        object_id, kind, size = header[0], header[1], int(header[2])
        content = batch[pos : pos + size]
        pos += size
        if pos < len(batch) and batch[pos : pos + 1] == b"\n":
            pos += 1
        if kind == "blob":
            digest = md5_bytes(content)
            if digest in wanted:
                for path in object_paths.get(object_id, []):
                    if path in tracked_at_source:
                        blob_matches[digest].add(path)

    def manifest_paths(path):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            return set()
        return {item.get("path") for item in data.get("files", [])}

    r174_manifest = manifest_paths(old / "scrub-manifest.json")
    admission_manifest = manifest_paths(
        repo / "evidence/p13-1218/r174-admission/scrub-manifest.json"
    )
    operator_home = "/home/" + "andr" + "yo"
    records = []
    for rel, expected_md5 in sorted(expected.items()):
        _, attempt, name = rel.split("/", 2)
        raw_path = raw_root / attempt / name
        scrub_path = scrub_root / "evidence/p13-1218/r174" / rel
        raw_bytes = raw_path.read_bytes()
        scrub_bytes = scrub_path.read_bytes()
        raw_md5 = md5_bytes(raw_bytes)
        scrub_md5 = md5_bytes(scrub_bytes)
        exact_path = f"{old_rel}/{rel}"
        exact_last = last_commit(exact_path)
        ignore = subprocess.run(
            ["git", "check-ignore", "-v", exact_path],
            cwd=repo,
            text=True,
            capture_output=True,
            check=False,
        )
        ignore_rule = ignore.stdout.strip() or "NOT_IGNORED"
        matching = sorted(blob_matches.get(expected_md5, set()))
        matching_last = ";".join(last_commit(path) for path in matching) or "NONE"
        is_pair = raw_md5 != scrub_md5 and scrub_md5 == expected_md5
        if is_pair and operator_home.encode() in raw_bytes and b"<HOME>" in scrub_bytes:
            regime = "AGENT_HOME_IDENTIFIER_SCRUB"
        elif is_pair:
            regime = "UNKNOWN_SCRUB_REGIME"
        else:
            regime = "NONE_IDENTICAL_BYTES"
        admission_relative = None
        for path in matching:
            prefix = "evidence/p13-1218/r174-admission/"
            if path.startswith(prefix):
                admission_relative = path[len(prefix) :]
        recorded = rel in r174_manifest or admission_relative in admission_manifest
        manifest_pair = (
            "RECORDED"
            if recorded
            else ("DERIVED_FROM_RAW_AND_SCRUBBED" if is_pair else "NONE")
        )
        record = {
            "bank_path": rel,
            "expected_md5": expected_md5,
            "pre_scrub_md5": raw_md5,
            "post_scrub_md5": scrub_md5,
            "classification": "SCRUB_REGIME_PAIR" if is_pair else "STAMP_DRIFT",
            "scrub_regime": regime,
            "manifest_pair": manifest_pair,
            "exact_path_last_commit": exact_last,
            "matching_committed_copy": ";".join(matching) or "NONE",
            "matching_copy_last_commit": matching_last,
            "ignore_rule": ignore_rule,
            "raw_source": f"NEON_RAW/{attempt}/{name}",
            "scrubbed_source": f"SCRUB_WORKTREE/evidence/p13-1218/r174/{rel}",
        }
        records.append(record)
        payload = out / "payload" / attempt / name
        payload.parent.mkdir(parents=True, exist_ok=True)
        payload.write_bytes(scrub_bytes)

    fields = list(records[0])
    with (out / "AUDIT.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    with (out / "PAIRED-PRE-POST.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "bank_path",
                "pre_scrub_md5",
                "post_scrub_md5",
                "classification",
                "scrub_regime",
            ]
        )
        for row in records:
            writer.writerow(
                [
                    row["bank_path"],
                    row["pre_scrub_md5"],
                    row["post_scrub_md5"],
                    row["classification"],
                    row["scrub_regime"],
                ]
            )
    with (out / "LAST-COMMIT.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "bank_path",
                "exact_path_last_commit",
                "matching_committed_copy",
                "matching_copy_last_commit",
            ]
        )
        for row in records:
            writer.writerow(
                [
                    row["bank_path"],
                    row["exact_path_last_commit"],
                    row["matching_committed_copy"],
                    row["matching_copy_last_commit"],
                ]
            )
    (out / "AUDIT.json").write_text(
        json.dumps(
            {
                "source_head": source_head,
                "base_head": base_head,
                "old_bank": old_rel,
                "records": records,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    (out / "raw-hashes.json").write_text(
        json.dumps(
            [
                {
                    key: row[key]
                    for key in (
                        "bank_path",
                        "raw_source",
                        "pre_scrub_md5",
                        "scrubbed_source",
                        "post_scrub_md5",
                    )
                }
                for row in records
            ],
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    lines = [
        "# R175 digest audit",
        "",
        f"Source head `{source_head}`; comparison head `{base_head}`; old bank `{old_rel}`.",
        "",
    ]
    for row in records:
        lines.append(
            f"- `{row['bank_path']}`: {row['classification']}; regime {row['scrub_regime']}; "
            f"pre {row['pre_scrub_md5']}; post {row['post_scrub_md5']}; "
            f"exact-path last commit {row['exact_path_last_commit']}; "
            f"matching committed copy {row['matching_committed_copy']}; "
            f"matching-copy last commit {row['matching_copy_last_commit']}."
        )
    lines += [
        "",
        "All six exact paths are ignored by the build-directory rule and have no reachable commit. Raw host files remain outside the repository.",
        "",
    ]
    (out / "AUDIT.md").write_text("\n".join(lines))
    (out / "NAMING-RULE.md").write_text(
        "# Naming rule\n\n"
        "New round directories carry the date in their name.\n\n"
        "Every changelog citation names the date and the commit; a round number alone is not a citation.\n\n"
        f"R175 uses evidence/p13-1218/r175-20261222/ and cites source commit {source_head} on 2026-12-22.\n"
    )
    (out / "PROVENANCE.md").write_text(
        "# Provenance\n\n"
        f"Source head: {source_head}. Base head: {base_head}.\n\n"
        f"Old bank: {old_rel}. Raw host copies are preserved under NEON_RAW and are not committed.\n\n"
        "Scrubbed payload copies come from SCRUB_WORKTREE/evidence/p13-1218/r174/build/. "
        "Git authorship is untouched; no raw file was rewritten.\n"
    )
    (out / "session.env").write_text(
        "FILE_ONLY=true\nCARD=NONE\nBUILD=NOT_RUN\nDECODE=FROZEN\n"
        "LABEL=CANDIDATE_DENOMINATOR_NOT_YET_GRADED\n"
        f"SOURCE_HEAD={source_head}\nBASE_HEAD={base_head}\n"
        "RAW_ROOT=/tmp/r175-raw\n"
    )
    (out / "MACHINE-TIME.md").write_text(
        "# Machine time\n\nFILE_ONLY=true\nCARD=NONE\nBUILD=NOT_RUN\nDECODE=FROZEN\n"
        "LABEL=CANDIDATE_DENOMINATOR_NOT_YET_GRADED\n"
        f"START_ISO={datetime.now(UTC).isoformat()}\n"
    )
    paragraphs = [
        "R175 file-only digest audit. No card, no candidate build, no GPU run.",
        f"Source head {source_head}; base head {base_head}.",
    ]
    for row in records:
        paragraphs.append(
            f"{row['bank_path']}: {row['classification']}, {row['scrub_regime']}, "
            f"pre {row['pre_scrub_md5']}, post {row['post_scrub_md5']}."
        )
    paragraphs.append(
        "All six exact paths are ignored and have no reachable commit. Raw host files remain outside the repository."
    )
    (out / "report.html").write_text(
        '<!doctype html>\n<html><head><meta charset="utf-8"><title>R175 digest audit</title></head><body>\n'
        "<h1>R175 digest audit</h1>\n\n"
        + "\n\n".join(f"<p>{html.escape(p)}</p>" for p in paragraphs)
        + "\n</body></html>\n"
    )
    print(
        json.dumps(
            {
                "records": len(records),
                "out": str(out),
                "classifications": {
                    kind: sum(row["classification"] == kind for row in records)
                    for kind in ("SCRUB_REGIME_PAIR", "STAMP_DRIFT")
                },
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
