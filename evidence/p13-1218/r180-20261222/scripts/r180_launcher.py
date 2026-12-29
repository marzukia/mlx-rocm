#!/usr/bin/env python3
import argparse
import hashlib
import html
import json
import os
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

ROOT_REL = "evidence/p13-1218/r180-20261222"
BASE = "9cedc895686f76560e075473667242cac0498bef"
META = {
    "FILE-COUNT.txt",
    "MANIFEST.md",
    "MD5SUMS",
    "path-scan.json",
    "line-wrap.json",
    "verification.json",
}
OPERATOR_QUOTE = "a crash cause read from a box-only file is said as a box reading and banked in the same round, or it does not reach the operator as a ruling."


def now():
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def digest_bytes(data):
    return {
        "md5": hashlib.md5(data).hexdigest(),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def digest_file(path):
    h = hashlib.md5()
    s = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
            s.update(block)
    return {"md5": h.hexdigest(), "sha256": s.hexdigest()}


def line_digests(text):
    raw = text.encode()
    return {
        "md5_no_lf": hashlib.md5(raw).hexdigest(),
        "md5_lf": hashlib.md5(raw + b"\n").hexdigest(),
    }


def find_line(path, needle, max_lines=100):
    with Path(path).open("rb") as fh:
        for number, raw in enumerate(fh, 1):
            if number > max_lines:
                break
            if needle.encode() in raw:
                return number, raw
    raise RuntimeError(f"bounded line search failed: {path} {needle}")


def pre(lines):
    return "<pre>" + html.escape("\n\n".join(lines)) + "</pre>"


def collect(repo, out, api_record):
    read_at = now()
    records = []
    report_parts = [
        '<!doctype html><html><head><meta charset="utf-8"><title>R180 crash-cause evidence</title></head><body>',
        "<h1>R180 crash-cause evidence</h1>",
        "<p>FILE-ONLY ONE_ITEM=1 RUN=ONE CARD=NONE DECODE=FROZEN BUILD=NOT_RUN MEASUREMENT=NOT_RUN</p>",
    ]
    for run in (4254, 4255):
        source = Path(f"/srv/fleetwork/work/{run}/.fleetwork/handoff.json")
        data = json.loads(source.read_bytes())
        trigger = "trigger=" + data["trigger"]
        lines = [
            {
                "text": trigger,
                "source_json_line": find_line(
                    source, '"trigger": "context-threshold"', 100
                )[0],
                **line_digests(trigger),
            }
        ]
        if run == 4254:
            triggers = "triggers=[" + ", ".join(data["triggers"]) + "]"
            lines.append(
                {
                    "text": triggers,
                    "source_json_line": find_line(source, '"triggers":', 100)[0],
                    **line_digests(triggers),
                }
            )
        record = {
            "run": run,
            "source": str(source),
            "extracted_at": data["extracted_at"],
            "bank_read_at": read_at,
            "source_digests": digest_file(source),
            "lines": lines,
        }
        records.append(record)
        report_parts.extend(
            [
                f"<h2>Run {run}</h2>",
                f"<p>run={run} source={html.escape(str(source))} extracted_at={data['extracted_at']} source_md5={record['source_digests']['md5']} source_sha256={record['source_digests']['sha256']}</p>",
                pre([line["text"] for line in lines]),
            ]
        )

    api_raw = Path(api_record).read_bytes()
    api_data = json.loads(api_raw)
    if api_data.get("ticket") != 4255:
        raise RuntimeError("API record is not run 4255")
    api_source = "http://<TAILNET>:8001/api/fleet/runs/4255"
    actual_api_source = (
        os.environ.get("FLEETWORK_FLEET_API", "").rstrip("/") + "/api/fleet/runs/4255"
    )
    api_line = '"memory_max": ' + json.dumps(api_data["memory_max"])
    api_record_data = {
        "run": 4255,
        "source": api_source,
        "source_sha256": hashlib.sha256(actual_api_source.encode()).hexdigest(),
        "retrieved_at": read_at,
        "response_digests": digest_bytes(api_raw),
        "field": "memory_max",
        "value": api_data["memory_max"],
        "copied_line": api_line,
        "copied_line_digests": line_digests(api_line),
    }
    report_parts.extend(
        [
            "<h2>Run 4255 API field</h2>",
            f"<p>api_source={html.escape(api_source)} retrieved_at={read_at} response_md5={api_record_data['response_digests']['md5']} response_sha256={api_record_data['response_digests']['sha256']}</p>",
            pre([api_line]),
        ]
    )

    brief = repo / ".fleetwork/brief"
    brief_line, brief_raw = find_line(brief, "Publication line for this round:", 1)
    brief_text = brief_raw.decode().rstrip("\r\n")
    publication = brief_text.split("Publication line for this round: ", 1)[1]
    publication_record = {
        "source": str(brief),
        "source_line": brief_line,
        "bank_read_at": read_at,
        "source_digests": digest_file(brief),
        "copied_line": brief_text,
        "copied_line_digests": line_digests(brief_text),
        "publication_line": publication,
        "publication_line_digests": line_digests(publication),
    }
    (out / "PUBLICATION-LINE.txt").write_bytes(brief_raw)
    report_parts.extend(
        [
            "<h2>Publication line</h2>",
            f"<p>source={html.escape(str(brief))} line={brief_line} source_md5={publication_record['source_digests']['md5']}</p>",
            pre([brief_text]),
        ]
    )

    gate = repo / "GATE-CHANGELOG.md"
    gate_line, gate_raw = find_line(
        gate, "A CRASH CAUSE MUST BE BANKED TO BE RULED:", 100
    )
    gate_text = gate_raw.decode().rstrip("\r\n")
    ruling = repo / "evidence/p13-1218/r179-20261222/RULING-4256.md"
    ruling_line, ruling_raw = find_line(
        ruling, "A CRASH CAUSE MUST BE BANKED TO BE RULED:", 100
    )
    ruling_text = ruling_raw.decode().rstrip("\r\n")
    controls = [
        {
            "source": "GATE-CHANGELOG.md",
            "line": gate_line,
            "text": gate_text,
            **line_digests(gate_text),
            "source_digests": digest_file(gate),
        },
        {
            "source": str(ruling.relative_to(repo)),
            "line": ruling_line,
            "text": ruling_text,
            **line_digests(ruling_text),
            "source_digests": digest_file(ruling),
        },
        {
            "source": "Cloudy R180 order (operator text)",
            "line": None,
            "text": OPERATOR_QUOTE,
            **line_digests(OPERATOR_QUOTE),
        },
    ]
    control_doc = [
        "# R180 control lines",
        "",
        f"GATE-CHANGELOG.md:{gate_line}",
        f"MD5(no LF)={controls[0]['md5_no_lf']} MD5(LF)={controls[0]['md5_lf']}",
        "",
        "```text",
        gate_text,
        "```",
        "",
        f"{controls[1]['source']}:{ruling_line}",
        f"MD5(no LF)={controls[1]['md5_no_lf']} MD5(LF)={controls[1]['md5_lf']}",
        "",
        "```text",
        ruling_text,
        "```",
        "",
        "Operator-quoted control sentence",
        f"MD5(no LF)={controls[2]['md5_no_lf']} MD5(LF)={controls[2]['md5_lf']}",
        "",
        "```text",
        OPERATOR_QUOTE,
        "```",
        "",
    ]
    (out / "CONTROL-LINE.md").write_text("\n".join(control_doc))
    report_parts.extend(
        [
            "<h2>Control lines</h2>",
            f"<p>GATE_CHANGELOG_PATH=GATE-CHANGELOG.md GATE_CHANGELOG_LINE={gate_line} GATE_CHANGELOG_MD5={controls[0]['md5_no_lf']}</p>",
            pre([gate_text]),
            f"<p>RULING_PATH={html.escape(controls[1]['source'])} RULING_LINE={ruling_line} RULING_MD5={controls[1]['md5_no_lf']}</p>",
            pre([ruling_text]),
            f"<p>OPERATOR_QUOTE_MD5={controls[2]['md5_no_lf']}</p>",
            pre([OPERATOR_QUOTE]),
        ]
    )
    report_parts.append("</body></html>")
    (out / "report.html").write_text("\n".join(report_parts) + "\n")

    source_document = {
        "schema": "fleetwork/r180-source-lines/1",
        "base": BASE,
        "bank_read_at": read_at,
        "runs": records,
        "api": api_record_data,
        "publication": publication_record,
        "controls": controls,
    }
    (out / "SOURCE-LINES.json").write_text(
        json.dumps(source_document, indent=2, sort_keys=True) + "\n"
    )
    (out / "session.env").write_text(
        "card=NONE\ncard_run=NOT_RUN\nbuild=NOT_RUN\ndecode=FROZEN\nmeasurement=NOT_RUN\ngpu=NOT_RUN\nvllm=UNTOUCHED\npr=NONE\nmerge=NONE\nmemory_max="
        + str(api_data["memory_max"])
        + "\n"
    )
    print(
        json.dumps(
            {
                "mode": "collect",
                "run": 4255,
                "memory_max": api_data["memory_max"],
                "output": str(out),
            },
            sort_keys=True,
        )
    )


def run_detector(repo, root_rel, out):
    with tempfile.NamedTemporaryFile(
        prefix="r180-path-", suffix=".json", delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
    try:
        for _ in range(2):
            proc = subprocess.run(
                [
                    sys.executable,
                    "scripts/evidence_path_scan.py",
                    root_rel,
                    "--output",
                    str(tmp_path),
                ],
                cwd=repo,
                text=True,
                capture_output=True,
                check=False,
            )
            if not tmp_path.exists():
                raise RuntimeError("path scan produced no output")
            (out / "path-scan.json").write_bytes(tmp_path.read_bytes())
        path_data = json.loads((out / "path-scan.json").read_text())
        wrap = subprocess.run(
            [sys.executable, "scripts/line_wrap_check.py", root_rel],
            cwd=repo,
            text=True,
            capture_output=True,
            check=False,
        )
        wrap_output = wrap.stdout + wrap.stderr
        (out / "line-wrap.json").write_text(
            json.dumps(
                {
                    "rc": wrap.returncode,
                    "output": wrap_output,
                    "hit_count": len(wrap_output.splitlines()),
                    "verdict": "PASS" if wrap.returncode == 0 else "FAIL",
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        return (
            proc.returncode,
            path_data,
            wrap.returncode,
            len(wrap_output.splitlines()),
        )
    finally:
        tmp_path.unlink(missing_ok=True)


def write_manifest(repo, out):
    payload = sorted(
        str(p.relative_to(out))
        for p in out.rglob("*")
        if p.is_file() and p.name not in META
    )
    lines = [
        "# R180 evidence manifest",
        "",
        f"BASE={BASE}",
        "DECODE=FROZEN BUILD=NOT_RUN CARD=NONE MEASUREMENT=NOT_RUN",
        "",
        "## Payload",
        "",
    ]
    lines.extend(f"- `{name}`" for name in payload)
    lines.extend(
        [
            "",
            "## Metadata",
            "",
            "- `FILE-COUNT.txt`",
            "- `MANIFEST.md`",
            "- `MD5SUMS`",
            "- `path-scan.json`",
            "- `line-wrap.json`",
            "- `verification.json`",
            "",
            "MD5SUMS covers payload files only; the metadata files are excluded.",
            "",
        ]
    )
    (out / "MANIFEST.md").write_text("\n".join(lines))


def finalize(repo, out):
    old = {}
    if (out / "verification.json").exists():
        old = json.loads((out / "verification.json").read_text())
    root_rel = out.relative_to(repo).as_posix()
    write_manifest(repo, out)
    path_rc, path_data, wrap_rc, wrap_hits = run_detector(repo, root_rel, out)

    payload = sorted(
        str(p.relative_to(out))
        for p in out.rglob("*")
        if p.is_file() and p.name not in META
    )
    md5_lines = []
    for name in payload:
        md5_lines.append(
            f"{hashlib.md5((out / name).read_bytes()).hexdigest()}  {name}"
        )
    (out / "MD5SUMS").write_text("\n".join(md5_lines) + "\n")
    check = subprocess.run(
        ["md5sum", "-c", "MD5SUMS"],
        cwd=out,
        text=True,
        capture_output=True,
        check=False,
    )
    failures = sum(
        1
        for line in (check.stdout + check.stderr).splitlines()
        if line.endswith(": FAILED")
    )

    verification = {
        "base": BASE,
        "branch": "candidate/r116-retile",
        "build": "NOT_RUN",
        "card": "NONE",
        "decode": "FROZEN",
        "file_count": 0,
        "line_wrap_hit_count": wrap_hits,
        "line_wrap_rc": wrap_rc,
        "md5_failures": failures,
        "md5_lines": len(md5_lines),
        "md5_rc": check.returncode,
        "path_scan_rc": path_rc,
        "path_scan_total_occurrences": path_data.get("total_occurrences"),
        "status": "BANKED_FOR_CLOUDY_REVIEW",
    }
    if old.get("fresh_clone") is not None:
        verification["fresh_clone"] = old["fresh_clone"]
    (out / "verification.json").write_text(
        json.dumps(verification, indent=2, sort_keys=True) + "\n"
    )
    (out / "FILE-COUNT.txt").write_text(
        "0 files including MANIFEST.md, MD5SUMS, and FILE-COUNT.txt; MD5_LINES=0\n"
    )
    file_count = sum(1 for p in out.rglob("*") if p.is_file())
    verification["file_count"] = file_count
    verification["path_scan_rc"] = path_rc
    verification["path_scan_total_occurrences"] = path_data.get("total_occurrences")
    (out / "verification.json").write_text(
        json.dumps(verification, indent=2, sort_keys=True) + "\n"
    )
    (out / "FILE-COUNT.txt").write_text(
        f"{file_count} files including MANIFEST.md, MD5SUMS, and FILE-COUNT.txt; MD5_LINES={len(md5_lines)}\n"
    )

    final_path_rc, final_path_data, _, _ = run_detector(repo, root_rel, out)
    verification["path_scan_rc"] = final_path_rc
    verification["path_scan_total_occurrences"] = final_path_data.get(
        "total_occurrences"
    )
    (out / "verification.json").write_text(
        json.dumps(verification, indent=2, sort_keys=True) + "\n"
    )
    result = {
        "mode": "finalize",
        "files": file_count,
        "md5_lines": len(md5_lines),
        "md5_rc": check.returncode,
        "path_scan_rc": final_path_rc,
        "line_wrap_rc": wrap_rc,
        "output": str(out),
    }
    print(json.dumps(result, sort_keys=True))
    return 0 if check.returncode == 0 and final_path_rc == 0 and wrap_rc == 0 else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("collect", "finalize"))
    parser.add_argument("--repo", default=".")
    parser.add_argument("--out", default=ROOT_REL)
    parser.add_argument("--api-record")
    args = parser.parse_args()
    repo = Path(args.repo).resolve()
    out = Path(args.out)
    if not out.is_absolute():
        out = repo / out
    out.mkdir(parents=True, exist_ok=True)
    if args.mode == "collect":
        if not args.api_record:
            parser.error("collect requires --api-record")
        collect(repo, out, args.api_record)
        return 0
    return finalize(repo, out)


if __name__ == "__main__":
    sys.exit(main())
