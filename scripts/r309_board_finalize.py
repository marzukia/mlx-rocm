#!/usr/bin/env python3
"""Scrub, summarize, and manifest the R309 merged-wheel board."""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

FACES = [
    "phi4-mini",
    "gemma-4-e4b",
    "llama31-8b",
    "nemotron-e4b",
    "qwen35-4b",
    "llama32-3b",
    "mistral-7b",
]


def md5(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scrub(text, home, box):
    replacements = [
        (re.compile(re.escape(home)), "<HOME>"),
        (re.compile(r"/home/[A-Za-z0-9_.-]+"), "<HOME>"),
        (re.compile("mar" + "zuki-[A-Za-z0-9_.-]+", re.IGNORECASE), "<HOST>"),
        (
            re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b"),
            "<TAILNET>",
        ),
        (re.compile(r"192\.168\.122\.\d+"), "<GUEST_LAN>"),
        (re.compile(r"192\.168\.1\.\d+\b"), "<BOX_LAN>"),
        (re.compile("and" + "ryo", re.IGNORECASE), "<OPERATOR>"),
        (re.compile("ne" + "on" + "vm@"), "<GUEST_USER>@"),
        (re.compile("/mnt/" + "models"), "<MODELS>"),
        (re.compile("junk" + "yard\\.sh", re.IGNORECASE), "<DOMAIN>"),
        (re.compile(r"[A-Za-z0-9_.-]+@" + "ag" + r"\.mrzk\.io"), "<EMAIL>"),
    ]
    for pattern, replacement in replacements:
        text = pattern.sub(replacement, text)
    if box:
        text = text.replace(box, "<BOX>")
    return text


def face_timing(session):
    timing = {}
    pattern = re.compile(r"RB-FACE-DONE .* face=(\S+) rc=(\d+) elapsed_s=(\d+)")
    for line in session.splitlines():
        match = pattern.search(line)
        if match:
            timing[match.group(1)] = {
                "rc": int(match.group(2)),
                "elapsed_s": int(match.group(3)),
            }
    return timing


def cache_peak(data):
    values = [
        rep.get("cache_peak")
        for rep in data.get("reps", [])
        if isinstance(rep.get("cache_peak"), int)
    ]
    return max(values) if values else "missing"


def identifier_patterns():
    return [
        re.compile("mar" + "zuki-[A-Za-z0-9_.-]+", re.IGNORECASE),
        re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b"),
        re.compile("and" + "ryo", re.IGNORECASE),
        re.compile("ne" + "on" + "vm@"),
        re.compile(r"192\.168\.122\.\d+"),
        re.compile(r"192\.168\.1\.\d+\b"),
        re.compile("/mnt/" + "models"),
        re.compile("junk" + "yard\\.sh", re.IGNORECASE),
        re.compile(r"[A-Za-z0-9_.-]+@" + "ag" + r"\.mrzk\.io"),
    ]


def main():
    if len(sys.argv) != 8:
        raise SystemExit(
            "usage: r309_board_finalize.py OUT HOME BOX TOOL SO PROMPT RUN_RC"
        )
    out, home, box, tool, so, prompt, run_rc = sys.argv[1:]
    out = Path(out)
    raw = out / "raw"
    session_path = raw / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    timing = face_timing(session)
    lines = ["# R309 merged-wheel PREFILL board terminal", ""]
    for face in FACES:
        face_time = timing.get(face, {})
        rc = face_time.get("rc", "missing")
        elapsed = face_time.get("elapsed_s", "missing")
        path = raw / (face + ".json")
        if not path.exists():
            lines.append(
                f"FACE face={face} status=MISSING rc={rc} elapsed_s={elapsed}."
            )
            continue
        data = json.loads(path.read_text())
        steady = data.get("steady", {})
        lines.append(
            "FACE face={} status={} steady_n={} median_ms={} spread_ms={} evictions={} churned={} churn_state_label={} stream_stable={} valid={} cache_peak={} wheel_so_md5={} generate_py_md5={} cache_py_md5={} release={} gen_tokens={} prompt_tokens={} source_head={} record_head={} mlx_version={} model={} rc={} elapsed_s={}.".format(
                face,
                "COMPLETE" if data.get("complete") else "INCOMPLETE",
                steady.get("n"),
                steady.get("median_ms"),
                steady.get("spread_ms"),
                data.get("evictions", []),
                data.get("churned"),
                data.get("churn_state_label"),
                data.get("stream_stable"),
                data.get("valid"),
                cache_peak(data),
                data.get("wheel_so_md5", "missing"),
                data.get("generate_py_md5", "missing"),
                data.get("cache_py_md5", "missing"),
                data.get("release_knob", "missing"),
                data.get("gen_tokens", "missing"),
                data.get("prompt_tokens", "missing"),
                data.get("source_head", "missing"),
                data.get("record_head", "missing"),
                data.get("mlx_version", "missing"),
                data.get("model_src", "missing"),
                rc,
                elapsed,
            )
        )
    lines.append(
        f"BOARD run_rc={run_rc}; no anchor percentage or verdict is computed here."
    )
    (raw / "terminal.md").write_text("\n".join(lines) + "\n")
    names = sorted(path.name for path in raw.iterdir() if path.is_file())
    for name in names:
        (out / name).write_text(
            scrub((raw / name).read_text(errors="replace"), home, box)
        )
    tracked_names = list(names)
    source_head = os.environ.get("R309_SOURCE_HEAD", "unknown")
    record_head = os.environ.get("R309_RECORD_HEAD", "unknown")
    mlx_version = os.environ.get("R309_MLX_VERSION", "unknown")
    manifest_lines = [
        "# R309 merged-wheel board manifest",
        f"source_head={source_head}",
        f"record_head={record_head}",
        f"mlx_version={mlx_version}",
        f"tool_md5={md5(tool)}",
        f"finalize_md5={md5(Path(__file__).resolve())}",
        f"wheel_so_md5={md5(so)}",
        f"prompt_md5={md5(prompt)}",
        f"run_rc={run_rc}",
        "scrubbed_files=%d" % len(tracked_names),  # noqa: UP031
    ]
    manifest = out / "MANIFEST.md"
    manifest.write_text("\n".join(manifest_lines) + "\n")
    metadata = {
        "MD5SUMS",
        "FILE-COUNT.txt",
        "MANIFEST.md",
        "identifier-check.json",
        "scrub-manifest.json",
    }
    raw_list = []
    for path in sorted(raw.iterdir()):
        if path.is_file():
            raw_list.append(
                {
                    "raw_path": "raw/" + path.name,
                    "raw_md5": md5(path),
                    "bank_path": path.name,
                    "regime": "pre-scrub raw retained outside the bank; scrubbed copy banked",
                }
            )
    (out / "raw-file-list.json").write_text(
        json.dumps(raw_list, indent=2, sort_keys=True) + "\n"
    )
    (out / "REGIME.md").write_text(
        "# Bank regime\n\nThe raw/ directory is pre-scrub and is excluded from the bank. Root files are scrubbed copies. raw-file-list.json records each raw path and MD5 beside the scrubbed bank path.\n"
    )
    occurrences = 0
    files_with_hits = set()
    patterns = identifier_patterns()
    for path in sorted(out.rglob("*")):
        if not path.is_file() or path.name in metadata or raw in path.parents:
            continue
        text = path.read_text(errors="replace")
        for pattern in patterns:
            hits = len(pattern.findall(text))
            if hits:
                occurrences += hits
                files_with_hits.add(path.relative_to(out).as_posix())
    identifier = {
        "hit_count": occurrences,
        "file_count": len(files_with_hits),
        "files": sorted(files_with_hits),
    }
    (out / "identifier-check.json").write_text(
        json.dumps(identifier, indent=2, sort_keys=True) + "\n"
    )
    scrub_manifest = {
        "raw_to_scrubbed": tracked_names,
        "identifier_hit_count": occurrences,
        "raw_regime": "raw/ excluded; raw-file-list.json records raw MD5s",
    }
    (out / "scrub-manifest.json").write_text(
        json.dumps(scrub_manifest, indent=2, sort_keys=True) + "\n"
    )
    file_count_path = out / "FILE-COUNT.txt"
    files = {
        path
        for path in out.rglob("*")
        if path.is_file() and path.name != "MD5SUMS" and raw not in path.parents
    }
    files.add(file_count_path)
    files = sorted(files)
    (file_count_path).write_text(
        "tracked_files=%d\nmd5_verified_files=%d\nmanifest_listed_files=%d\nidentifier_hit_count=%d\n"  # noqa: UP031
        % (
            len([p for p in files if p.name not in metadata]),
            len(files),
            len(tracked_names),
            occurrences,
        )
    )
    checksum_lines = [
        f"{md5(path)}  {path.relative_to(out).as_posix()}" for path in files
    ]
    (out / "MD5SUMS").write_text("\n".join(checksum_lines) + "\n")
    print(
        "R309-FINALIZE identifier_hits=%d identifier_files=%d md5_files=%d"  # noqa: UP031
        % (occurrences, len(files_with_hits), len(checksum_lines))
    )
    return 2 if occurrences else 0


if __name__ == "__main__":
    sys.exit(main())
