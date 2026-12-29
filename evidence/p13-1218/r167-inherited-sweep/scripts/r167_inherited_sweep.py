#!/usr/bin/env python3
"""Bank the R167 out-of-contract inherited-measurement sweep."""

import json
import re
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(
    sys.argv[1] if len(sys.argv) > 1 else "/tmp/r116-record-consolidation"
).resolve()
ROOT = REPO / "evidence" / "p13-1218"
OUT = ROOT / "r167-inherited-sweep"
SOURCE_FILE = "mlx/backend/rocm/flash_attention_wmma.hip"
R162_HEAD = "61b9b3f1d62fa8ec3e213259f033ae1e0ae1f4db"
PR_WHEEL = "637ff91e27b1ed966bec41335bd6e674"
R166_WHEEL = "c2fca377f178d8e453b35ba7d07487ff"
SKIP_NAMES = {
    "analysis.json",
    "run-plan.json",
    "resolved-commands.json",
    "provenance.json",
    "prompt-identity.json",
    "final-status.json",
    "answer-key-pin.json",
    "scrub-manifest.json",
    "path-scan.json",
    "line-wrap.json",
}
ROUTE_RE = re.compile(
    r"(?:MLX_ROCM_R159\s*=\s*1|flag=MLX_ROCM_R159\s+value=1|r159_value=1)\b"
)
ALLOC_RE = re.compile(r"(?:smem_bytes|dynamic_smem|smem)\s*=\s*16384\b")


def git(*args):
    return subprocess.check_output(
        ["git", "-C", str(REPO), *args], text=True
    ).splitlines()


def source_heads():
    selected = {R162_HEAD}
    commits = git("rev-list", "--all", "--", SOURCE_FILE)
    for commit in commits:
        try:
            text = subprocess.check_output(
                ["git", "-C", str(REPO), "show", f"{commit}:{SOURCE_FILE}"], text=True
            )
        except subprocess.CalledProcessError:
            continue
        if "const int dw_max = retile ? 64 : (r159 ? 64 : 128);" not in text:
            continue
        if "&rocm::kernel_sdpa_flash_wmma<DT, C, DD, BM, BN>," not in text:
            continue
        selected.add(commit)
    return selected


def head_of(payload):
    for key in (
        "repo_head",
        "source_head",
        "restored_source_head",
        "candidate_source_head",
    ):
        value = payload.get(key)
        if value:
            return value
    return None


def wheel_of(payload):
    for key in (
        "wheel_so_md5",
        "library_md5",
        "restored_wheel_md5",
        "candidate_library_md5",
        "candidate_wheel_md5",
        "control_wheel_md5",
    ):
        value = payload.get(key)
        if value:
            return value
    return None


def load_groups():
    groups = defaultdict(list)
    for path in ROOT.rglob("*.json"):
        if OUT in path.parents or path.name in SKIP_NAMES:
            continue
        try:
            payload = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        reps = payload.get("reps")
        if not isinstance(reps, list) or not reps:
            continue
        head = head_of(payload)
        wheel = wheel_of(payload)
        if not head or not wheel:
            continue
        rel = path.relative_to(ROOT)
        bank = rel.parts[0]
        first = reps[0] if isinstance(reps[0], dict) else {}
        signature = (
            bank,
            payload.get("binary_source") or str(path),
            head,
            wheel,
            first.get("start_ns"),
            len(reps),
        )
        groups[signature].append((path, payload))
    return groups


def canonical(group):
    group = sorted(
        group,
        key=lambda item: (
            0 if item[0].name.endswith("-unprofiled.json") else 1,
            len(item[0].parts),
            str(item[0]),
        ),
    )
    return group[0]


def log_index(bank):
    result = []
    for path in (ROOT / bank).rglob("*"):
        if not path.is_file() or not (path.suffix == ".log" or path.name == "log"):
            continue
        text = path.read_text(errors="replace")
        env = {}
        for line in text.splitlines():
            if "{" not in line or "binary_source" not in line:
                continue
            try:
                candidate = json.loads(line[line.index("{") :])
            except ValueError:
                continue
            if isinstance(candidate, dict) and candidate.get("binary_source"):
                env = candidate
                break
        result.append((path, text, env))
    return result


def find_log(path, payload, bank, index):
    names = {path.name.replace(".json", ".log")}
    for name in (
        path.name.replace("-unprofiled.json", ".log"),
        path.name.replace("-unprofiled.json", "-unprofiled.log"),
    ):
        if name != path.name:
            names.add(name)
    stem = path.name.replace("-unprofiled.json", "")
    names.add(stem + ".log")
    directories = []
    for directory in (
        path.parent,
        path.parent.parent,
        path.parent.parent.parent,
        ROOT / bank,
    ):
        if directory.is_dir() and directory not in directories:
            directories.append(directory)
    for directory in directories:
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                return candidate, candidate.read_text(errors="replace"), "path"
    extensionless = path.parent / "log"
    if extensionless.is_file():
        return extensionless, extensionless.read_text(errors="replace"), "path"
    parent_log = path.parent.parent / (path.parent.name + ".log")
    if parent_log.is_file():
        return parent_log, parent_log.read_text(errors="replace"), "path"
    binary = payload.get("binary_source")
    matches = [
        item for item in index if binary and item[2].get("binary_source") == binary
    ]
    if not matches and binary:
        for other_bank in ROOT.iterdir():
            if not other_bank.is_dir() or other_bank.name == bank:
                continue
            for candidate in other_bank.rglob("*"):
                if not candidate.is_file() or not (
                    candidate.suffix == ".log" or candidate.name == "log"
                ):
                    continue
                text = candidate.read_text(errors="replace")
                if f'"binary_source": "{binary}"' in text:
                    matches.append((candidate, text, {"binary_source": binary}))
    if len(matches) == 1:
        return matches[0][0], matches[0][1], "binary_source"
    return None, "", "missing"


def session_text(path, bank, payload):
    directories = []
    for directory in (
        path.parent,
        path.parent.parent,
        path.parent.parent.parent,
        ROOT / bank,
    ):
        if directory.is_dir() and directory not in directories:
            directories.append(directory)
    binary = payload.get("binary_source") or ""
    prefix = binary.split("_", 1)[0] if "_" in binary else binary
    token = binary.split("_", 1)[-1] if "_" in binary else binary
    session_logs = [directory / "session.log" for directory in directories]
    session_logs.extend((ROOT / bank).rglob("session.log"))
    seen_logs = set()
    for candidate in session_logs:
        if candidate in seen_logs or not candidate.is_file():
            continue
        seen_logs.add(candidate)
        for line in candidate.read_text(errors="replace").splitlines():
            if not ROUTE_RE.search(line) and "route=" not in line:
                continue
            if (binary and binary in line) or (
                prefix and prefix in line and token and token in line
            ):
                return candidate, line + "\n"
    for directory in directories:
        for relative in ("session.env", "results/session.env"):
            candidate = directory / relative
            if candidate.is_file():
                return candidate, candidate.read_text(errors="replace")
    return None, ""


def median_steady(payload):
    steady = payload.get("steady") or {}
    if steady.get("median_ms") is not None:
        return steady["median_ms"]
    walls = [
        row.get("wall_ms")
        for row in payload.get("reps", [])
        if isinstance(row, dict)
        and not row.get("cold")
        and not row.get("error")
        and isinstance(row.get("wall_ms"), (int, float))
    ]
    return statistics.median(walls) if walls else None


def scan():
    heads = source_heads()
    groups = load_groups()
    wheels = {
        wheel_of(payload)
        for group in groups.values()
        for _, payload in group
        if head_of(payload) in heads and wheel_of(payload) not in {PR_WHEEL, R166_WHEEL}
    }
    included = []
    unverified = []
    not_inherited = []
    indexes = {}
    for signature, group in sorted(groups.items(), key=lambda item: str(item[0])):
        path, payload = canonical(group)
        head = head_of(payload)
        wheel = wheel_of(payload)
        if head not in heads and wheel not in wheels:
            continue
        if wheel in {PR_WHEEL, R166_WHEEL} and head not in heads:
            continue
        bank = path.relative_to(ROOT).parts[0]
        if bank not in indexes:
            indexes[bank] = log_index(bank)
        log_path, log_text, log_method = find_log(path, payload, bank, indexes[bank])
        env_path, env_text = session_text(path, bank, payload)
        combined = log_text + "\n" + env_text
        route = bool(ROUTE_RE.search(combined))
        allocation = bool(ALLOC_RE.search(combined))
        rel = str(path.relative_to(ROOT))
        record = {
            "label": "OUT_OF_CONTRACT_INHERITED",
            "path": rel,
            "duplicate_paths": [
                str(item[0].relative_to(ROOT)) for item in group if item[0] != path
            ],
            "bank": bank,
            "binary_source": payload.get("binary_source"),
            "face": payload.get("face"),
            "arm": payload.get("arm"),
            "repo_head": head,
            "wheel_so_md5": wheel,
            "rep_count": len(payload.get("reps", [])),
            "steady_rep_count": sum(
                1
                for row in payload.get("reps", [])
                if isinstance(row, dict)
                and not row.get("cold")
                and not row.get("error")
            ),
            "median_ms": median_steady(payload),
            "route_evidence": route,
            "allocation_evidence": allocation,
            "log_path": str(log_path.relative_to(ROOT)) if log_path else None,
            "log_match": log_method,
            "session_evidence": str(env_path.relative_to(ROOT)) if env_path else None,
        }
        if not log_path and not env_path:
            record["label"] = "ROUTE_UNVERIFIED"
            unverified.append(record)
            continue
        if not route and not allocation:
            not_inherited.append(rel)
            continue
        included.append(record)
    return heads, wheels, included, unverified, not_inherited


def changelog_rows(included):
    path = REPO / "GATE-CHANGELOG.md"
    lines = path.read_text().splitlines()
    banks = {row["bank"] for row in included}
    heads = {row["repo_head"] for row in included}
    wheels = {row["wheel_so_md5"] for row in included}
    direct_terms = set(banks)
    for value in heads | wheels:
        direct_terms.add(value)
        direct_terms.add(value[:12])
    contract_terms = {
        "OUT_OF_CONTRACT_INHERITED",
        "dw_max=64",
        "five-argument instantiation",
        "16,384-against-32,768",
        "123.3-123.7",
        "120.3515",
        "124.3741",
    }
    quoted = []
    related = []
    for number, line in enumerate(lines, 1):
        hits = sorted(term for term in direct_terms if term and term in line)
        contract_hits = sorted(term for term in contract_terms if term in line)
        if hits:
            quoted.append({"row": number, "hits": hits, "text": line})
        if contract_hits:
            related.append({"row": number, "hits": contract_hits, "text": line})
    return quoted, related


def write_outputs(heads, wheels, included, unverified, not_inherited):
    OUT.mkdir(parents=True, exist_ok=True)
    quoted, related = changelog_rows(included)
    analysis = {
        "status": "BANKED_FOR_CLOUDY_REVIEW",
        "label": "OUT_OF_CONTRACT_INHERITED",
        "method": "deduplicated per-arm JSON measurements; source-contract provenance plus per-arm route or allocation evidence",
        "source_commit_count": len(heads),
        "source_commits": sorted(heads),
        "observed_wheel_count": len(wheels),
        "observed_wheels": sorted(wheels),
        "inherited_measurement_count": len(included),
        "steady_inherited_measurement_count": sum(
            row["steady_rep_count"] > 0 for row in included
        ),
        "route_unverified_count": len(unverified),
        "not_inherited_count": len(not_inherited),
        "quoted_gate_changelog_row_count": len(quoted),
        "contract_reference_row_count": len(related),
        "measurements": included,
        "route_unverified": unverified,
        "not_inherited_paths": not_inherited,
        "quoted_gate_changelog_rows": quoted,
        "contract_reference_rows": related,
        "scope": "evidence/p13-1218 existing banks; no raw files copied or modified",
    }
    (OUT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    (OUT / "out-of-contract-commits.txt").write_text("\n".join(sorted(heads)) + "\n")
    (OUT / "unverified.json").write_text(
        json.dumps(unverified, indent=2, sort_keys=True) + "\n"
    )
    summary = [
        "# R167 inherited-measurement sweep",
        "",
        f"STATUS: BANKED_FOR_CLOUDY_REVIEW; LABEL=OUT_OF_CONTRACT_INHERITED; COUNT={len(included)}",
        f"STEADY_INHERITED_MEASUREMENT_COUNT={sum(row['steady_rep_count'] > 0 for row in included)}; ROUTE_UNVERIFIED_COUNT={len(unverified)}; NOT_INHERITED_COUNT={len(not_inherited)}",
        f"QUOTED_GATE_CHANGELOG_ROW_COUNT={len(quoted)}; CONTRACT_REFERENCE_ROW_COUNT={len(related)}",
        "",
        "The count is deduplicated per-arm measurements, not raw/results copies. A measurement is included only when its provenance matches the source contract and its own log or session evidence shows the R159 route or the 16,384-byte allocation. Route-unverified records are preserved separately.",
        "",
        "Pointers: analysis.json, unverified.json, GATE-CHANGELOG-ROWS.md, out-of-contract-commits.txt. Existing raw banks are unchanged.",
        "",
    ]
    (OUT / "INHERITED-SWEEP.md").write_text("\n".join(summary))
    row_lines = [
        "# GATE-CHANGELOG rows quoting the inherited measurements",
        "",
        f"QUOTED_ROW_COUNT={len(quoted)}; CONTRACT_REFERENCE_ROW_COUNT={len(related)}",
        "",
        "## Direct bank, source, or wheel pointers",
        "",
    ]
    for row in quoted:
        row_lines.append(f"- Row {row['row']}: {row['text']}")
    row_lines.extend(["", "## Contract-reference rows", ""])
    for row in related:
        row_lines.append(f"- Row {row['row']}: {row['text']}")
    (OUT / "GATE-CHANGELOG-ROWS.md").write_text("\n".join(row_lines) + "\n")
    print(
        json.dumps(
            {
                "inherited_measurement_count": len(included),
                "route_unverified_count": len(unverified),
                "not_inherited_count": len(not_inherited),
                "quoted_gate_changelog_row_count": len(quoted),
                "contract_reference_row_count": len(related),
                "source_commit_count": len(heads),
                "output": str(OUT),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    write_outputs(*scan())
