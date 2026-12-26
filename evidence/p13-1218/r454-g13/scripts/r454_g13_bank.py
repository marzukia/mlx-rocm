#!/usr/bin/env python3
"""Scrub and package the Gate 13 raw bank without changing measurement data."""

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def fmt(value):
    return "None" if value is None else f"{value:.6f}"


def main():
    if len(sys.argv) != 5:
        raise SystemExit("usage: r454_g13_bank.py RAW DRIVER BANK REPO")
    raw_source, driver_source, bank, repo = map(Path, sys.argv[1:])
    spec = importlib.util.spec_from_file_location(
        "bank_scrub", repo / "scripts/bank_scrub.py"
    )
    scrub = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scrub)

    def clean(text):
        for pattern, replacement in scrub.REPLACEMENTS:
            text = pattern.sub(replacement, text)
        return text.replace("/var/tmp", "<VAR_TMP>")

    bank_raw = bank / "raw"
    if bank_raw.exists():
        shutil.rmtree(bank_raw)
    shutil.copytree(raw_source, bank_raw)
    shutil.copy2(driver_source, bank_raw / "driver.log")
    scrub.scrub_bank(bank_raw)
    shutil.move(
        str(bank_raw / "scrub-manifest.json"), str(bank / "scrub-manifest.json")
    )

    raw_files = sorted(path for path in bank_raw.rglob("*") if path.is_file())
    sources = []
    for path in raw_files:
        relative = path.relative_to(bank_raw).as_posix()
        original = driver_source if relative == "driver.log" else raw_source / relative
        source_name = (
            "<VAR_TMP>/r454-g13-driver.log"
            if relative == "driver.log"
            else "<VAR_TMP>/r454-g13-output/" + relative
        )
        sources.append(
            {
                "source": source_name,
                "original_md5": md5_file(original),
                "banked_copy": "raw/" + relative,
            }
        )
    raw_list = {
        "regime": "scrubbed copies; original files retained outside the repository",
        "files": [path.relative_to(bank_raw).as_posix() for path in raw_files],
        "raw_sources": {
            "driver": "<VAR_TMP>/r454-g13-driver.log",
            "output": "<VAR_TMP>/r454-g13-output",
        },
    }
    write_json(bank / "RAW-FILE-LIST.json", raw_list)
    write_json(
        bank / "RAW-SOURCES.json",
        {
            "regime": raw_list["regime"],
            "raw_source_count": len(sources),
            "sources": sources,
        },
    )

    analysis = json.loads((bank / "analysis.json").read_text())
    counts = analysis["count_definitions"]
    done = analysis["session"]["done_stamps"][0]
    provenance = {
        "record_base": "017fdee03585611499722bc40884f552c97753bf",
        "fixbrief_head": "7c1b985c25aaa14381155b00d82715c4f9c05815",
        "engine": {
            "repo_head": "5708a0027ab31b2afe987d608d0153f8447451f5",
            "wheel_md5": "7561f76800808802b65e8e639e4d7b42",
            "harness_md5": "d671a0cee1edbd6e3c4f79e594760ac2",
            "engine_md5": "d1a645aba96488dc8d6a3e27fb393397",
            "qmm_md5": "86c83c51074720d41b086d3c4b5b257d",
            "packed_word_output": "0",
            "recipe_index": 0,
        },
        "build": "NOT_RUN",
        "gate_status": "FAIL_C13 / EXACTNESS_BLOCKED",
        "answer_key_repinned": False,
        "score_pass_claimed": False,
        "session_bound_s": 1800,
        "raw_sources": raw_list["raw_sources"],
        "launcher_digests": {
            name: {
                "file": "scripts/" + name,
                "launched_md5": launched,
                "banked_md5": md5_file(bank / "scripts" / name),
            }
            for name, launched in {
                "r454_g13.sh": "1829191a5f5e39532f4b83805a82b74c",
                "r454_g13_probe.py": "0a1527fd605583759477e30992147ff4",
                "r454_g11_probe.py": "6ecd3514d345cb2574e222e0d8b542fd",
                "r454_g13_finalize.py": "c77631f4582d95d23cb798e78103e08f",
                "r454_g13_analyze.py": "21123a15d2a5dc4b0ef46ab6bcbbfbeb",
            }.items()
        },
        "banking_tool": {
            "file": "scripts/r454_g13_bank.py",
            "banked_md5": md5_file(bank / "scripts/r454_g13_bank.py"),
        },
    }
    write_json(bank / "PROVENANCE.json", provenance)

    lines = [
        "# Gate 13 fixed-probe terminal",
        "",
        "- STATUS: COMPLETE_DIAGNOSTIC_SPEED_ROWS_ONLY",
        f"- SESSION: START={analysis['session']['start_stamps'][0]} DONE={done[0]} elapsed_s={done[1]} rc={done[2]} result_files={done[3]} expected_result_files={done[4]} stop={done[5]} bound_s=1800",
        "- PRE-FLIGHT: digest_match=true wheel=7561f76800808802b65e8e639e4d7b42 harness=d671a0cee1edbd6e3c4f79e594760ac2 engine=d1a645aba96488dc8d6a3e27fb393397 qmm=86c83c51074720d41b086d3c4b5b257d fixed_probe_md5=0a1527fd605583759477e30992147ff4",
        f"- COUNT: driver_processes={counts['driver_processes']} OS_probe_processes={counts['os_probe_processes']} samples={counts['samples']} retained_reps={counts['retained_reps']} steady_reps={counts['steady_reps']} cold_records_excluded={counts['cold_records_excluded']}",
        "- STREAM IDENTITY: all 35 processes have matching GRADED and FAST token streams; stream_defect_faces=none",
        f"- SPEED ROWS: {len(analysis['speed_rows'])}; candidate rows are diagnostic only and are not published",
        "- C13: FAIL_C13 / EXACTNESS_BLOCKED; answer_key_repinned=false; score_pass_claimed=false; logits_digest_change=NOT_MEASURED_IN_GATE13_SPEED_ROUND",
        "- SCOPE: no board row, chart, answer key, anchor, PR, merge, deploy, or vLLM change",
        "",
        "## Speed rows",
        "",
    ]
    for row in analysis["speed_rows"]:
        lines.append(
            f"- {row['face']}: n={row['n']} graded_decode_tok_s={fmt(row['graded_decode_tok_s'])} fast_decode_tok_s={fmt(row['fast_decode_tok_s'])} prefill_tok_s={fmt(row['prefill_tok_s'])} graded_spread={fmt(row['graded_decode_spread_tok_s'])} fast_spread={fmt(row['fast_decode_spread_tok_s'])} prefill_spread={fmt(row['prefill_spread_tok_s'])} graded_slow_rate={fmt(row['graded_decode_slow_mode_rate'])} fast_slow_rate={fmt(row['fast_decode_slow_mode_rate'])} prefill_slow_rate={fmt(row['prefill_slow_mode_rate'])} frozen_decode_pin={row['frozen_printed_decode_pin_tok_s']} frozen_prefill_pin={row['frozen_printed_prefill_pin_tok_s']} graded_pct={fmt(row['graded_decode_pct_of_pin'])} fast_pct={fmt(row['fast_decode_pct_of_pin'])} prefill_pct={fmt(row['prefill_pct_of_pin'])} prompt_tokens={row['prompt_tokens']} pin_prompt_n={row['pin_prompt_n']} stream_match=true C13=FAIL_C13 / EXACTNESS_BLOCKED"
        )
    lines.extend(
        [
            "",
            "## Integrity",
            "",
            "- MD5SUMS, IDENTIFIER-SCAN.json, LINE-WRAP.json, INTEGRITY.json, RAW-FILE-LIST.json, RAW-SOURCES.json, and PROVENANCE.json are banked beside this card.",
            "",
        ]
    )
    (bank / "TERMINAL.md").write_text("\n".join(lines))

    wrap = subprocess.run(
        ["python3", str(repo / "scripts/line_wrap_check.py"), str(bank)],
        check=False,
        text=True,
        capture_output=True,
    )
    wrap_output = (wrap.stdout + wrap.stderr).strip()
    wrap_hits = (
        0
        if wrap.returncode == 0
        else len([line for line in wrap_output.splitlines() if line.strip()])
    )
    write_json(
        bank / "LINE-WRAP.json",
        {
            "detector": "scripts/line_wrap_check.py",
            "exit_code": wrap.returncode,
            "hit_count": wrap_hits,
        },
    )
    scan = scrub.scan_bank(bank)
    scan_files = sorted(
        {name for item in scan["classes"].values() for name in item["files"]}
    )
    write_json(
        bank / "IDENTIFIER-SCAN.json",
        {
            "scanner": "scripts/bank_scrub.py",
            "total_hits": scan["occurrences"],
            "files": scan_files,
            "classes": scan["classes"],
        },
    )

    file_count = bank / "FILE-COUNT.txt"
    if file_count.exists():
        file_count.unlink()
    payload_count = len(
        [
            path
            for path in bank.rglob("*")
            if path.is_file()
            and path.name not in {"MD5SUMS", "INTEGRITY.json", "FILE-COUNT.txt"}
        ]
    )
    file_count.write_text(
        f"payload_files={payload_count}\ntotal_files={payload_count + 3}\n"
    )
    md5_lines = []
    for path in sorted(bank.rglob("*")):
        if path.is_file() and path.name not in {"MD5SUMS", "INTEGRITY.json"}:
            md5_lines.append(f"{md5_file(path)}  {path.relative_to(bank).as_posix()}")
    (bank / "MD5SUMS").write_text("\n".join(md5_lines) + "\n")
    check = subprocess.run(
        ["md5sum", "-c", "MD5SUMS"],
        cwd=bank,
        check=False,
        text=True,
        capture_output=True,
    )
    failures = check.stdout.count("FAILED") + check.stderr.count("FAILED")
    write_json(
        bank / "INTEGRITY.json",
        {
            "md5_checked_entries": len(md5_lines),
            "md5_failures": failures,
            "md5_returncode": check.returncode,
            "identifier_hits": scan["occurrences"],
            "line_wrap_returncode": wrap.returncode,
            "line_wrap_output": wrap_output,
            "raw_regime": raw_list["regime"],
            "raw_source_count": len(sources),
            "c13": "FAIL_C13 / EXACTNESS_BLOCKED",
        },
    )
    summary = {
        "bank": str(bank),
        "md5_rc": check.returncode,
        "md5_failures": failures,
        "identifier_hits": scan["occurrences"],
        "line_wrap_rc": wrap.returncode,
        "line_wrap_hits": wrap_hits,
        "raw_source_count": len(sources),
        "speed_rows": len(analysis["speed_rows"]),
    }
    print(json.dumps(summary, sort_keys=True))
    if check.returncode or wrap.returncode or scan["occurrences"]:
        print(check.stdout)
        print(check.stderr)
        print(wrap_output)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
