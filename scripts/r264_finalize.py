#!/usr/bin/env python3
"""Finalize the R264 paired ON/OFF bank without computing percentages."""

import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PIDS = [f"p{i}" for i in range(1, 9)]
EMPTY_STREAM = "e3b0c44298fc1c14"


def md5(path):
    h = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scrub(text, home, box):
    text = text.replace(home, "<HOME>")
    text = re.sub(r"/home/[A-Za-z0-9_.-]+", "<HOME>", text)
    text = re.sub("mar" + "zuki-[A-Za-z0-9_.-]+", "<HOST>", text)
    text = re.sub(r"100\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}", "<TAILNET>", text)
    text = re.sub(r"192\.168\.122\.[0-9]{1,3}", "<LAN>", text)
    text = re.sub("and" + "ryo@", "<OPERATOR>@", text)
    text = re.sub("and" + "ryo", "<OPERATOR>", text)
    text = text.replace("ne" + "onvm@", "<GUEST>@")
    text = text.replace("/mnt/" + "models", "<GUEST_MODELS>")
    text = text.replace("junk" + "yard.sh", "<DROP>")
    text = text.replace("ag" + ".mrzk.io", "<MAIL>")
    return text.replace(box, "<BOX>")


def sem(values):
    if len(values) < 2:
        return None
    return statistics.stdev(values) / math.sqrt(len(values))


def cache_peak(data):
    values = [
        r.get("cache_peak")
        for r in data.get("reps", [])
        if isinstance(r.get("cache_peak"), int)
    ]
    return max(values) if values else None


def process_rc(session, pid):
    match = re.search(r"R264-PROCESS-DONE pid=" + pid + r" rc=(\d+)", session)
    return match.group(1) if match else "missing"


def elapsed(session):
    match = re.search(r"R264-DONE .*active_card_elapsed_s=(\d+)", session)
    if match:
        return match.group(1)
    start = re.search(r"R264-START (\d{2}:\d{2}:\d{2})", session)
    done = re.search(r"R264-DONE (\d{2}:\d{2}:\d{2})", session)
    if not start or not done:
        return "missing"

    def seconds(value):
        h, m, s = (int(x) for x in value.split(":"))
        return h * 3600 + m * 60 + s

    return str(seconds(done.group(1)) - seconds(start.group(1)))


def load_processes(out, session):
    processes = {}
    for pid in PIDS:
        path = out / (pid + ".json")
        if not path.exists():
            processes[pid] = None
            continue
        try:
            processes[pid] = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            processes[pid] = None
    return processes


def process_row(pid, data, session):
    if data is None:
        return {"pid": pid, "status": "MISSING", "rc": process_rc(session, pid)}
    steady = data.get("steady", {})
    walls = steady.get("walls_ms", []) or []
    median = steady.get("median_ms")
    peak = cache_peak(data)
    evictions = data.get("evictions", [])
    stream = data.get("reps", [{}])[0].get("stream_sha") if data.get("reps") else None
    if not stream:
        stream = "missing"
    memory_label = "not_measured" if any(evictions) or not peak else "measured"
    return {
        "pid": pid,
        "status": "PASS" if data.get("valid") else "DIFFERENT_STATE",
        "rc": process_rc(session, pid),
        "median": median,
        "sem": sem(walls),
        "peak": peak,
        "evictions": evictions,
        "stream": stream,
        "stable": bool(data.get("stream_stable")),
        "release": data.get("release_knob", "missing"),
        "gen_tokens": data.get("gen_tokens", "missing"),
        "generate_md5": data.get("generate_py_md5", "missing"),
        "wheel_md5": data.get("wheel_so_md5", "missing"),
        "memory_label": memory_label,
        "complete": bool(data.get("complete")),
    }


def fmt(value):
    return f"{value:.6f}" if isinstance(value, (int, float)) else "missing"


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r264_finalize.py OUT RUN_RC")
    out = Path(sys.argv[1])
    run_rc = int(sys.argv[2])
    session_path = out / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    processes = load_processes(out, session)
    rows = {pid: process_row(pid, processes[pid], session) for pid in PIDS}
    active_elapsed = elapsed(session)
    lines = [
        "# R264 paired ON/OFF terminal",
        "",
        "CONFIGURATION brief_md5="
        + md5(REPO / "evidence/p13-1218/briefs/r264.md")
        + "; installed generate.py remains untracked md5=b6d0fc6763a7cabedff830e8ea7ab1e7; patch_remains_installed=true.",
        "INSTRUMENT reading_board=9b371a8ca64586f119482ec79b8ee90f; reading_board_run=388d9e7c01679c26268bb454c6d19fd4; reading_board_finalize=c2bd9f850f2b2c4189cf3b4cc7631c7f; wrapper_md5="
        + md5(REPO / "scripts/r264_probe.py")
        + "; runner_md5="
        + md5(REPO / "scripts/r264_run.sh")
        + "; finalizer_md5="
        + md5(REPO / "scripts/r264_finalize.py")
        + ".",
        f"SESSION START/DONE active_card_elapsed_s={active_elapsed} run_rc={run_rc}.",
        "",
    ]
    for pid in PIDS:
        row = rows[pid]
        if row["status"] == "MISSING":
            lines.append(f"PROCESS pid={pid} status=MISSING rc={row['rc']}.")
            continue
        lines.append(
            "PROCESS pid={} arm={} release={} gen_tokens={} plateau_ms={} sem_ms={} evictions={} cache_peak_bytes={} memory_label={} identity={} stream_stable={} rc={}.".format(
                pid,
                (
                    row.get("arm", "missing")
                    if "arm" in row
                    else processes[pid].get("arm", "missing")
                ),
                row["release"],
                row["gen_tokens"],
                fmt(row["median"]),
                fmt(row["sem"]),
                json.dumps(row["evictions"], separators=(",", ":")),
                row["peak"] if row["peak"] is not None else "missing",
                row["memory_label"],
                (
                    "NONEMPTY"
                    if row["stream"] not in {EMPTY_STREAM, "missing"}
                    else "EMPTY"
                ),
                str(row["stable"]).lower(),
                row["rc"],
            )
        )
    steady_ids = PIDS[:6]
    complete_steady = all(
        rows[pid]["status"] != "MISSING" and rows[pid]["complete"] for pid in steady_ids
    )
    on_ids = ["p1", "p3", "p5"]
    off_ids = ["p2", "p4", "p6"]
    gain_claimed = False
    gain_ms = None
    combined_sem = None
    pair_sign_consistent = False
    if complete_steady:
        on_values = [rows[pid]["median"] for pid in on_ids]
        off_values = [rows[pid]["median"] for pid in off_ids]
        on_arm = statistics.median(on_values)
        off_arm = statistics.median(off_values)
        on_sem = sem(on_values)
        off_sem = sem(off_values)
        combined_sem = math.sqrt(on_sem * on_sem + off_sem * off_sem)
        contrast = on_arm - off_arm
        pair_contrasts = [on - off for on in on_values for off in off_values]
        pair_sign_consistent = all(value > 0 for value in pair_contrasts) or all(
            value < 0 for value in pair_contrasts
        )
        gain_claimed = (
            contrast > 0 and abs(contrast) > 3 * combined_sem and pair_sign_consistent
        )
        gain_ms = contrast if gain_claimed else None
    if gain_claimed:
        lines.append(
            f"GAIN_STATUS=CLAIMED gain_ms={fmt(gain_ms)} combined_sem_ms={fmt(combined_sem)} pair_sign_consistent=true."
        )
    else:
        lines.append("GAIN_STATUS=UNRESOLVED gain_ms=withheld.")
    p7, p8 = rows["p7"], rows["p8"]
    identity_pass = (
        p7["status"] != "MISSING"
        and p8["status"] != "MISSING"
        and p7["gen_tokens"] == 8
        and p8["gen_tokens"] == 8
        and p7["stream"] not in {EMPTY_STREAM, "missing"}
        and p8["stream"] not in {EMPTY_STREAM, "missing"}
        and p7["stream"] == p8["stream"]
        and p7["stable"]
        and p8["stable"]
    )
    lines.append(
        "IDENTITY_STATUS={} p7_sha={} p8_sha={}.".format(
            "PASS" if identity_pass else "DEFECT_CANDIDATE",
            p7.get("stream", "missing"),
            p8.get("stream", "missing"),
        )
    )
    excluded = [
        pid
        for pid in PIDS
        if rows[pid]["status"] == "MISSING"
        or rows[pid]["memory_label"] == "not_measured"
    ]
    if excluded:
        lines.append(
            "MEMORY_SENTENCE=not_measured excluded=" + ",".join(excluded) + "."
        )
    else:
        peaks = [rows[pid]["peak"] for pid in PIDS]
        lines.append(
            f"MEMORY_SENTENCE cache_peak_bytes={min(peaks)}-{max(peaks)} evictions=zero."
        )
    gate_rc = 0 if gain_claimed and identity_pass else 2
    effective_rc = run_rc or gate_rc
    lines += [
        "",
        f"TERMINAL run_rc={effective_rc}; milliseconds_primary=true; percentages=not_computed.",
    ]
    (out / "terminal.md").write_text("\n".join(lines) + "\n")
    manifest = [
        "# R264 paired ON/OFF manifest",
        "",
        "CONFIGURATION installed generate.py remains untracked md5=b6d0fc6763a7cabedff830e8ea7ab1e7; patch_remains_installed=true.",
        f"SESSION active_card_elapsed_s={active_elapsed} run_rc={effective_rc}.",
        "ACCEPTANCE gain requires positive paired contrast above three combined SEM and consistent sign across all nine ON/OFF pairs; gen8 requires non-empty byte-identical digests; zero cache_peak or any eviction is not_measured.",
        "",
        "PROVENANCE",
        "brief_md5=" + md5(REPO / "evidence/p13-1218/briefs/r264.md"),
        "reading_board_md5=9b371a8ca64586f119482ec79b8ee90f",
        "reading_board_run_md5=388d9e7c01679c26268bb454c6d19fd4",
        "reading_board_finalize_md5=c2bd9f850f2b2c4189cf3b4cc7631c7f",
        "wrapper_md5=" + md5(REPO / "scripts/r264_probe.py"),
        "runner_md5=" + md5(REPO / "scripts/r264_run.sh"),
        "finalizer_md5=" + md5(REPO / "scripts/r264_finalize.py"),
        "wheel_so_md5=7f741814096164ab1883328c11882965",
        "generate_py_md5=b6d0fc6763a7cabedff830e8ea7ab1e7",
        "cache_py_md5=b42ec192015b9ec61f8645eed49922f7",
    ]
    (out / "MANIFEST.md").write_text("\n".join(manifest) + "\n")
    with session_path.open("a") as handle:
        handle.write(f"R264-FINALIZE-DONE rc={effective_rc}\n")
    home = os.environ.get("HOME", "/home/" + "and" + "ryo")
    box = os.environ.get("BOX_NAME", "")
    for path in out.iterdir():
        if (
            path.is_file()
            and path.name != "finalize.log"
            and path.suffix in {".json", ".log", ".md", ".txt"}
        ):
            path.write_text(scrub(path.read_text(errors="replace"), home, box))
    path_patterns = [
        r"mar" + "zuki-",
        r"100\.(6[4-9]|[7-9][0-9]|1[0-9][0-9])\.",
        r"192\.168\.122\.",
        r"/mnt/" + "models",
        r"junkyard\.sh",
    ]
    persona_patterns = [r"and" + "ryo", r"thebox" + "vm@", r"ag\.mrzk\.io"]
    path_hits, persona_hits, broad_hits = [], [], []
    for path in sorted(out.iterdir()):
        if not path.is_file() or path.name in {
            "path-scan.json",
            "persona-scan.json",
            "line-wrap.json",
            "MD5SUMS",
            "FILE-COUNT.txt",
            "finalize.log",
        }:
            continue
        for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if any(re.search(pattern, line) for pattern in path_patterns) or re.search(
                r"/home/[A-Za-z0-9_.-]+", line
            ):
                path_hits.append(f"{path.name}:{number}:{line}")
            if re.search(r"/home/[A-Za-z0-9_.-]+", line):
                broad_hits.append(f"{path.name}:{number}:{line}")
            if any(re.search(pattern, line) for pattern in persona_patterns):
                persona_hits.append(f"{path.name}:{number}:{line}")
    (out / "path-scan.json").write_text(
        json.dumps(
            {
                "operator_family_hits": len(path_hits),
                "broad_home_hits": len(broad_hits),
                "hits": path_hits + broad_hits,
            },
            indent=2,
        )
        + "\n"
    )
    (out / "persona-scan.json").write_text(
        json.dumps({"hits": len(persona_hits), "details": persona_hits}, indent=2)
        + "\n"
    )
    with (out / "terminal.md").open("a") as handle:
        handle.write(
            f"PATH_SCAN operator_family_hits={len(path_hits)} broad_home_hits={len(broad_hits)}.\n"
        )
        handle.write(f"PERSONA_SCAN hits={len(persona_hits)}.\n")
    doc_paths = [
        str(path)
        for path in out.iterdir()
        if path.is_file()
        and path.suffix in {".md", ".markdown", ".txt", ".html", ".htm"}
    ]
    wrap = subprocess.run(
        ["python3", str(REPO / "scripts/line_wrap_check.py"), *doc_paths],
        text=True,
        capture_output=True,
        check=False,
    )
    wrap_hits = [line for line in wrap.stdout.splitlines() if line.strip()]
    (out / "line-wrap.json").write_text(
        json.dumps({"exit_code": wrap.returncode, "hits": wrap_hits}, indent=2) + "\n"
    )
    files = sorted(
        path
        for path in out.iterdir()
        if path.is_file()
        and path.name not in {"MD5SUMS", "FILE-COUNT.txt", "finalize.log"}
    )
    (out / "FILE-COUNT.txt").write_text(f"file_count={len(files) + 2}\n")
    files_for_sums = sorted(
        path
        for path in out.iterdir()
        if path.is_file() and path.name not in {"MD5SUMS", "finalize.log"}
    )
    (out / "MD5SUMS").write_text(
        "".join(f"{md5(path)}  {path.name}\n" for path in files_for_sums)
    )
    print(
        f"R264-FINALIZE run_rc={effective_rc} path_hits={len(path_hits)} persona_hits={len(persona_hits)} wrap_hits={len(wrap_hits)} file_count={len(files) + 2}"
    )
    return effective_rc


if __name__ == "__main__":
    sys.exit(main())
