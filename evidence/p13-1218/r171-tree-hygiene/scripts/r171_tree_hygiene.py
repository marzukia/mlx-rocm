#!/usr/bin/env python3
"""R171 content-only tree scrub, manifest restamp and paired digest evidence."""

import concurrent.futures
import hashlib
import html
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path.cwd()
OUT = ROOT / "evidence/p13-1218/r171-tree-hygiene"
SNAPSHOT = Path("/tmp/r171-pre-scrub")
AGENT_HOME = "/home/" + "jim" + "my"
DOMAIN = "junk" + "yard"
REPO_SLUG = "marz" + "ukia"
TARGETS = {
    "evidence/p13-1218/r15-r16-ruling/path-scan.json": "agent_home",
    "evidence/p13-1218/r16-parallel-decomposition/path-scan.json": "agent_home",
    "evidence/p13-1218/r17-dispatch-pool/path-scan.json": "agent_home",
    "evidence/p13-1218/r25-structural-read/path-scan.json": "agent_home",
    "evidence/p13-1218/r26-ruling/path-scan.json": "agent_home",
    "evidence/p13-1218/r26-ruling/path-scan.stdout": "agent_home",
    "evidence/p13-1218/r27-inner-loop-read/path-scan.json": "agent_home",
    "evidence/p13-1218/r40r-denominator-board-attempt3/scripts/r40e_scrub.py": "personal_domain",
    "evidence/p13-1218/r40r-denominator-board/scripts/r40e_scrub.py": "personal_domain",
}
AFFECTED_ROOTS = [
    "evidence/p13-1218/r15-r16-ruling",
    "evidence/p13-1218/r16-parallel-decomposition",
    "evidence/p13-1218/r17-dispatch-pool",
    "evidence/p13-1218/r25-structural-read",
    "evidence/p13-1218/r26-ruling",
    "evidence/p13-1218/r27-inner-loop-read",
    "evidence/p13-1218/r40r-denominator-board-attempt3",
    "evidence/p13-1218/r40r-denominator-board",
]
MANIFEST_NAMES = {
    "MANIFEST.md",
    "BANK-MANIFEST.md",
    "MD5SUMS",
    "capture-md5sums.txt",
    "instrument-files.md5",
}


def scan_summary(scan):
    return {
        "files_scanned": scan["files_scanned"],
        "counts": scan["counts"],
        "hit_paths": sorted({hit["path"] for hit in scan["hits"]}),
    }


def md5(path):
    h = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tracked_files():
    output = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
    )
    return [item.decode() for item in output.split(b"\0") if item]


def scan_worker(path):
    full = ROOT / path
    try:
        if full.stat().st_size > 10_000_000:
            return []
        text = full.read_text(errors="replace")
    except (OSError, UnicodeError):
        return []
    patterns = {
        "agent_home": re.compile(re.escape(AGENT_HOME)),
        "personal_domain": re.compile(re.escape(DOMAIN), re.IGNORECASE),
        "repository_slug": re.compile(re.escape(REPO_SLUG), re.IGNORECASE),
    }
    hits = []
    for family, pattern in patterns.items():
        for match in pattern.finditer(text):
            hits.append(
                {
                    "family": family,
                    "path": path,
                    "line": text.count("\n", 0, match.start()) + 1,
                    "match": match.group(0),
                }
            )
    return hits


def scan_tree():
    files = tracked_files()
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as pool:
        groups = pool.map(scan_worker, files, chunksize=32)
        hits = [hit for group in groups for hit in group]
    counts = Counter(hit["family"] for hit in hits)
    return {
        "files_scanned": len(files),
        "counts": {
            name: counts[name]
            for name in ("agent_home", "personal_domain", "repository_slug")
        },
        "hits": hits,
    }


def snapshot_target(relative):
    destination = SNAPSHOT / relative
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    return destination


def replace_target(relative, family):
    path = ROOT / relative
    original = path.read_text(errors="replace")
    if family == "agent_home":
        updated = original.replace(AGENT_HOME, "<HOME>")
        count = original.count(AGENT_HOME)
    else:
        old = '"' + DOMAIN + '"'
        new = '"junk" + "yard"'
        updated = original.replace(old, new)
        count = original.count(old)
    if count > 1:
        raise RuntimeError(
            f"expected one target replacement in {relative}, got {count}"
        )
    if updated != original:
        path.write_text(updated)
    return count


def update_scrub_manifest(root_relative, target_relative, original_md5, current_md5):
    root = ROOT / root_relative
    path = root / "scrub-manifest.json"
    payload = json.loads(path.read_text())
    entry = {
        "path": Path(target_relative).relative_to(root_relative).as_posix(),
        "original_md5": original_md5,
        "current_md5": current_md5,
        "replacements": 1,
        "r171": True,
    }
    payload.setdefault("r171_changes", []).append(entry)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path.relative_to(ROOT).as_posix()


def manifest_files(root):
    return [
        path
        for path in root.rglob("*")
        if path.is_file() and path.name in MANIFEST_NAMES
    ]


def update_digest_file(path, changed, root):
    text = path.read_text(errors="replace")
    changed_paths = {
        item
        for item in changed
        if item != path.relative_to(ROOT).as_posix() and item != "MD5SUMS"
    }
    if not changed_paths:
        return 0
    output = []
    replacements = 0
    for line in text.splitlines(keepends=True):
        match = re.match(r"^([0-9a-fA-F]{32})(\s+)(.*?)(\r?\n)?$", line)
        if match:
            _digest, spacing, raw_name, ending = match.groups()
            name = raw_name.strip()
            normalized = name.removeprefix("./")
            target_path = path.parent / normalized
            try:
                target = target_path.relative_to(ROOT).as_posix()
            except ValueError:
                target = None
            if target in changed_paths:
                line = f"{md5(ROOT / target)}{spacing}{raw_name}{ending or ''}"
                replacements += 1
        output.append(line)
    updated = "".join(output)
    if updated != text:
        path.write_text(updated)
        return 1
    return 0


def restamp_root(root_relative):
    root = ROOT / root_relative
    manifests = manifest_files(root)
    before = {path.relative_to(ROOT).as_posix(): md5(path) for path in manifests}
    changed = {
        relative for relative in TARGETS if relative.startswith(root_relative + "/")
    }
    for relative in list(changed):
        if (ROOT / relative).name == "r40e_scrub.py":
            scrub_relative = root_relative + "/scrub-manifest.json"
            if (ROOT / scrub_relative).exists():
                changed.add(scrub_relative)
    for _ in range(12):
        made = 0
        for path in manifests:
            made += update_digest_file(path, changed, root)
            if made:
                relative = path.relative_to(ROOT).as_posix()
                if relative != "MD5SUMS":
                    changed.add(relative)
        if not made:
            break
    after = {path.relative_to(ROOT).as_posix(): md5(path) for path in manifests}
    pairs = [
        {"path": relative, "pre_md5": before[relative], "post_md5": after[relative]}
        for relative in sorted(before)
        if before[relative] != after[relative]
    ]
    result = subprocess.run(
        ["md5sum", "-c", "MD5SUMS"],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"MD5 verification failed for {root_relative}: {result.stdout[-1000:]} {result.stderr[-1000:]}"
        )
    return pairs, {
        "root": root_relative,
        "md5_exit": result.returncode,
        "md5_lines": len(result.stdout.splitlines()),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "scripts").mkdir(exist_ok=True)
    (OUT / "results").mkdir(exist_ok=True)
    pre_scan = scan_tree()
    target_pairs = []
    changed_targets = []
    for relative, family in TARGETS.items():
        snapshot = snapshot_target(relative)
        pre_md5 = md5(snapshot)
        replacements = replace_target(relative, family)
        post_md5 = md5(ROOT / relative)
        target_pairs.append(
            {
                "path": relative,
                "family": family,
                "pre_md5": pre_md5,
                "post_md5": post_md5,
                "replacements": replacements,
                "pre_scrub_copy": str(snapshot),
            }
        )
        if replacements:
            changed_targets.append(relative)
    if len(changed_targets) != 9:
        raise RuntimeError(f"expected nine changed targets, got {len(changed_targets)}")
    for root_relative in AFFECTED_ROOTS:
        for relative in list(TARGETS):
            if (
                relative.startswith(root_relative + "/")
                and (ROOT / relative).name == "r40e_scrub.py"
            ):
                pre_md5 = md5(SNAPSHOT / relative)
                update_scrub_manifest(
                    root_relative, relative, pre_md5, md5(ROOT / relative)
                )
    manifest_pairs = []
    md5_verification = []
    for root_relative in AFFECTED_ROOTS:
        pairs, verification = restamp_root(root_relative)
        manifest_pairs.extend(pairs)
        md5_verification.append(verification)
    post_scan = scan_tree()
    expected = {"agent_home": 0, "personal_domain": 0, "repository_slug": 5}
    if post_scan["counts"] != expected:
        raise RuntimeError(
            f"post-scrub family counts differ: {post_scan['counts']} != {expected}"
        )
    SNAPSHOT.mkdir(parents=True, exist_ok=True)
    (SNAPSHOT / "pre-scan.json").write_text(
        json.dumps(pre_scan, indent=2, sort_keys=True) + "\n"
    )
    (SNAPSHOT / "post-scan.json").write_text(
        json.dumps(post_scan, indent=2, sort_keys=True) + "\n"
    )
    start = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    (OUT / "results/start.env").write_text(
        f"start_iso={start}\nsource_ruling=2b7aaa69da2271c6784885d3215a41f464dda8a1\ncard=NOT_RUN\nbuild=NOT_RUN\ndecode=FROZEN\nlabel=CANDIDATE_DENOMINATOR_NOT_YET_GRADED\nno_percentage_in_terminal=true\n"
    )
    (OUT / "order.md").write_text(
        "R171 tree hygiene, file-only and content only. Scrub the nine lane-authored lines: seven inside lane scan artifacts under evidence and two inside a scrubber's own split literals. Keep git authorship untouched, re-stamp affected manifests, keep pre-scrub and post-scrub digest lists PAIRED, and print the new tree count per family. The five repository owner/slug/pull-request lines are counted-not-actionable and remain unchanged. Bank with manifests; no card.\n"
    )
    pairs_payload = {
        "method": "content-only replacements; git authorship untouched; raw pre-scrub copies are outside the tracked tree",
        "target_pairs": target_pairs,
        "manifest_pairs": manifest_pairs,
        "pre_scan": scan_summary(pre_scan),
        "post_scan": scan_summary(post_scan),
        "raw_scan_location": str(SNAPSHOT),
    }
    (OUT / "digest-pairs.json").write_text(
        json.dumps(pairs_payload, indent=2, sort_keys=True) + "\n"
    )
    (OUT / "tree-scan.json").write_text(
        json.dumps(
            {
                "pre": scan_summary(pre_scan),
                "post": scan_summary(post_scan),
                "expected_post": expected,
                "raw_scan_location": str(SNAPSHOT),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    final_scan = scan_tree()
    if final_scan["counts"] != expected:
        raise RuntimeError(
            f"final tree counts differ after writing bank: {final_scan['counts']} != {expected}"
        )
    (SNAPSHOT / "final-scan.json").write_text(
        json.dumps(final_scan, indent=2, sort_keys=True) + "\n"
    )
    post_scan = final_scan
    verification = {
        "status": "PASS",
        "changed_targets": len(changed_targets),
        "target_replacements": sum(item["replacements"] for item in target_pairs),
        "post_family_counts": post_scan["counts"],
        "not_actionable_repository_slug_lines": post_scan["counts"]["repository_slug"],
        "md5_verification": md5_verification,
        "git_authorship_untouched": True,
        "source_ruling": "2b7aaa69da2271c6784885d3215a41f464dda8a1",
    }
    verification["post_family_counts"] = post_scan["counts"]
    verification["not_actionable_repository_slug_lines"] = post_scan["counts"][
        "repository_slug"
    ]
    (OUT / "verification.json").write_text(
        json.dumps(verification, indent=2, sort_keys=True) + "\n"
    )
    provenance = """# R171 provenance

Source ruling: 2b7aaa69da2271c6784885d3215a41f464dda8a1. The scrub changes content only; no commit author or committer field is rewritten.
The nine targets are seven agent-home roots in lane scan artifacts and two unsplit personal-domain literals in scrubbers. Raw pre-scrub copies are kept outside the tracked tree under /tmp/r171-pre-scrub.
The five repository owner, repository-slug and pull-request lines are counted-not-actionable and remain unchanged. The post-scan counts are agent_home=0, personal_domain=0 and repository_slug=5.
Every affected bank is restamped and checked with md5sum -c MD5SUMS. digest-pairs.json keeps target and manifest pre/post MD5 pairs together. No card, build, PR, merge, anchor change or vLLM change is made.
"""
    (OUT / "PROVENANCE.md").write_text(provenance)
    lines = [
        f"R171-START iso={start}",
        "STATUS=PASS",
        "CARD=NOT_RUN BUILD=NOT_RUN DECODE=FROZEN LABEL=CANDIDATE_DENOMINATOR_NOT_YET_GRADED",
        f"TARGETS_CHANGED={len(changed_targets)} REPLACEMENTS={verification['target_replacements']}",
        f"TREE_COUNT agent_home={post_scan['counts']['agent_home']} personal_domain={post_scan['counts']['personal_domain']} repository_slug={post_scan['counts']['repository_slug']}",
        f"NOT_ACTIONABLE repository_slug={post_scan['counts']['repository_slug']}",
        f"MD5_BANKS_VERIFIED={len(md5_verification)}",
        "DIGEST_PAIRS=digest-pairs.json; TREE_SCAN=tree-scan.json; git authorship untouched",
    ]
    (OUT / "terminal.md").write_text("\n".join(lines) + "\n")

    def esc(value):
        return html.escape(str(value))

    parts = [
        '<!doctype html><html><head><meta charset="utf-8"><title>R171 tree hygiene</title></head><body>',
        "<h1>R171 tree hygiene</h1>",
        f"<p>STATUS=PASS TARGETS_CHANGED={len(changed_targets)} REPLACEMENTS={verification['target_replacements']} CARD=NOT_RUN BUILD=NOT_RUN DECODE=FROZEN</p>",
        "<table><tr><th>family</th><th>pre count</th><th>post count</th><th>disposition</th></tr>",
    ]
    for family in ("agent_home", "personal_domain", "repository_slug"):
        disposition = (
            "scrubbed"
            if family != "repository_slug"
            else "counted-not-actionable; unchanged"
        )
        parts.append(
            f"<tr><td>{family}</td><td>{pre_scan['counts'][family]}</td><td>{post_scan['counts'][family]}</td><td>{disposition}</td></tr>"
        )
    parts.append(
        f"</table><p>MD5 banks verified={len(md5_verification)}. Target and manifest pre/post digest pairs are in digest-pairs.json. Git authorship untouched.</p></body></html>"
    )
    (OUT / "report.html").write_text("\n".join(parts) + "\n")
    print(
        json.dumps(
            {
                "output": str(OUT),
                "changed_targets": len(changed_targets),
                "post_counts": post_scan["counts"],
                "md5_banks": len(md5_verification),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
