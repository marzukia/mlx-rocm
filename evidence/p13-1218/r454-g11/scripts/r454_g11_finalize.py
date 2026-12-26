#!/usr/bin/env python3
"""Validate the Gate 11 raw bank and write its cause card and metadata."""

import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
REPO = ROOT.parents[2]
FACES = {
    "gemma-4-e4b": {
        "divergence_index": 110,
        "window": 512,
        "prompt_sha256": "313a3374c999c3fb203ce7e6d6a58f60c876ab0413263a938a7ec18e6d97f6d3",
    },
    "nemotron-e4b": {
        "divergence_index": 11,
        "window": 512,
        "prompt_sha256": "313a3374c999c3fb203ce7e6d6a58f60c876ab0413263a938a7ec18e6d97f6d3",
    },
    "qwen35-4b": {
        "divergence_index": 20,
        "window": 512,
        "prompt_sha256": "c0bbac325506688509b86c553196904cb3710fd24dab9a9e64e575fe4160cde6",
    },
    "llama32-3b": {
        "divergence_index": 384,
        "window": 475,
        "prompt_sha256": "913107d2dce66be9d38cb22edce4168530140319d50dfd447c401b300de1ff18",
    },
}
METADATA = {
    "MD5SUMS",
    "FILE-COUNT.txt",
    "MANIFEST.md",
    "INTEGRITY.json",
    "IDENTIFIER-SCAN.json",
    "LINE-WRAP.json",
    "RAW-FILE-LIST.json",
    "scrub-manifest.json",
}


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def bank_files():
    return sorted(
        path
        for path in ROOT.rglob("*")
        if path.is_file()
        and path.name != "MD5SUMS"
        and "__pycache__" not in path.parts
        and path.suffix != ".pyc"
    )


def read_session():
    text = (RAW / "session.log").read_text()
    starts = re.findall(
        r"GATE11_START iso=(\S+) processes=(\d+) faces=(\d+) repeats_per_path=(\d+) session_bound=(\d+) expected_result_files=(\d+)",
        text,
    )
    done = re.findall(
        r"GATE11_DONE iso=(\S+) elapsed_s=(\d+) rc=(\d+) result_files=(\d+) expected_result_files=(\d+) stop=(\d+)",
        text,
    )
    if len(starts) != 1 or len(done) != 1:
        raise RuntimeError("expected one Gate 11 START and DONE stamp")
    start, finish = starts[0], done[0]
    if start[1:] != ("4", "4", "2", "300", "4"):
        raise RuntimeError("fixed session counts or bound changed")
    if finish[2:] != ("0", "4", "4", "0"):
        raise RuntimeError("driver return code, result count, or stop flag mismatch")
    return {
        "start_iso": start[0],
        "done_iso": finish[0],
        "elapsed_s": int(finish[1]),
        "return_code": int(finish[2]),
        "result_files": int(finish[3]),
        "expected_result_files": int(finish[4]),
        "stop": int(finish[5]),
        "processes": int(start[1]),
        "faces": int(start[2]),
        "repeats_per_path": int(start[3]),
        "session_bound_s": int(start[4]),
    }


def read_preflight():
    lines = (RAW / "preflight.log").read_text().splitlines()
    check_lines = [line for line in lines if line.startswith("GATE11_PREFLIGHT_CHECK ")]
    if len(check_lines) != 1:
        raise RuntimeError("expected one pre-flight check")
    check = json.loads(check_lines[0].split(" ", 1)[1])
    if not all(check["checks"].values()):
        raise RuntimeError("pre-flight digest mismatch")
    return check


def read_results():
    results = {}
    for face, expected in FACES.items():
        path = RAW / f"{face}.json"
        payload = json.loads(path.read_text())
        if payload.get("face") != face or payload.get("status") != "COMPLETE":
            raise RuntimeError(f"{face}: incomplete result")
        if payload.get("prompt_sha256") != expected["prompt_sha256"]:
            raise RuntimeError(f"{face}: prompt identity mismatch")
        if (
            payload.get("divergence_index") != expected["divergence_index"]
            or payload.get("window") != expected["window"]
        ):
            raise RuntimeError(f"{face}: registered divergence or window mismatch")
        if payload.get("wheel_so_md5") != "7561f76800808802b65e8e639e4d7b42":
            raise RuntimeError(f"{face}: wheel mismatch")
        if payload.get("packed_word_output") != "0" or payload.get("recipe_index") != 0:
            raise RuntimeError(f"{face}: fixed recipe mismatch")
        if not payload.get("gate10_stream_match") or payload.get(
            "current_stream_match"
        ):
            raise RuntimeError(f"{face}: stream reproduction check failed")
        if len(payload.get("records", [])) != 2:
            raise RuntimeError(f"{face}: expected two repeats")
        for record in payload["records"]:
            if not record["gate10_graded_match"] or not record["gate10_fast_match"]:
                raise RuntimeError(f"{face}: Gate 10 stream digest mismatch")
            if record["stream_match"]:
                raise RuntimeError(f"{face}: current paths unexpectedly match")
            for path_name in ("graded", "fast"):
                item = record[path_name]
                if item["step_index"] != expected["divergence_index"]:
                    raise RuntimeError(f"{face}: wrong score step")
                if (
                    len(item["top2"]["token_ids"]) != 2
                    or len(item["top2"]["scores"]) != 2
                ):
                    raise RuntimeError(f"{face}: incomplete top-2 observation")
        results[face] = payload
    return results


def overall_verdict(results):
    verdicts = [payload["verdict"] for payload in results.values()]
    if "NO_LOGITS_ACCESS" in verdicts:
        return "NO_LOGITS_ACCESS"
    if all(verdict == "NEAR_TIE_CONFIRMED" for verdict in verdicts):
        return "NEAR_TIE_CONFIRMED"
    return "NEAR_TIE_REFUTED"


def face_summary(face, payload):
    evaluation = payload["evaluation"]
    observations = []
    for record in payload["records"]:
        for path in ("graded", "fast"):
            item = record[path]
            observations.append(
                {
                    "repeat": record["repeat"],
                    "path": path,
                    "step_index": item["step_index"],
                    "token_ids": item["top2"]["token_ids"],
                    "scores": item["top2"]["scores"],
                    "margin": item["top2"]["margin"],
                    "chosen_token": item["chosen_token"],
                    "stream_sha": item["stream_sha"],
                    "wall_ms": item["wall_ms"],
                }
            )
    return {
        "verdict": payload["verdict"],
        "reason": payload["verdict_reason"],
        "divergence_index": payload["divergence_index"],
        "window": payload["window"],
        "prompt_sha256": payload["prompt_sha256"],
        "gate10_stream_match": payload["gate10_stream_match"],
        "current_stream_match": payload["current_stream_match"],
        "evaluation": evaluation,
        "top2_observations": observations,
        "result_file": f"raw/{face}.json",
        "log_file": f"raw/{face}.log",
    }


def write_card(analysis):
    lines = [
        "# R454 Gate 11 cause card",
        "",
        f"- OVERALL VERDICT: {analysis['overall_verdict']}. Cause: {analysis['cause']}",
        f"- SESSION: START {analysis['session']['start_iso']}; DONE {analysis['session']['done_iso']}; elapsed {analysis['session']['elapsed_s']} s; bound {analysis['session']['session_bound_s']} s; driver rc={analysis['session']['return_code']}; four probe processes; four result files; stop={analysis['session']['stop']}.",
        "- PRE-FLIGHT: all four fixed digests matched `PROVENANCE.json` and the Gate 5b control; packed word output OFF; recipe index zero; no build.",
        "- COUNT: four OS probe processes, two full-window repeats of each of two paths per face, 16 path passes and 16 top-2 observations; no `NO_LOGITS_ACCESS`.",
        "",
        "## Per-face verdicts",
        "",
    ]
    for face, payload in analysis["faces"].items():
        evaluation = payload["evaluation"]
        lines.append(
            f"- {face}: {payload['verdict']} ({payload['reason']}); index {payload['divergence_index']} of {payload['window']}; prompt SHA-256 {payload['prompt_sha256']}; Gate 10 stream match=true; current stream match=false; graded median margin={evaluation['median_margins']['graded']}, spread={evaluation['run_to_run_spreads']['graded']}; fast median margin={evaluation['median_margins']['fast']}, spread={evaluation['run_to_run_spreads']['fast']}."
        )
    lines.extend(
        [
            "",
            "## Raw top-2 observations",
            "",
            "| face | path | repeat | step | top-2 token ids | raw float32 scores | margin | chosen token |",
            "|---|---|---:|---:|---|---|---:|---:|",
        ]
    )
    for face, payload in analysis["faces"].items():
        for item in payload["top2_observations"]:
            lines.append(
                f"| {face} | {item['path']} | {item['repeat']} | {item['step_index']} | {json.dumps(item['token_ids'])} | {json.dumps(item['scores'])} | {item['margin']} | {item['chosen_token']} |"
            )
    lines.extend(
        [
            "",
            "## Scope and delivery",
            "",
            "- CAUSE ONLY: `candidate-table.json` has zero rows; all four faces remain ineligible until a separate measurement round.",
            "- No anchor, board row, answer key, chart, PR, merge, or vLLM change is claimed. The fixed engine tree and wheel were not rebuilt.",
            "- Raw originals remain on Neon under `/var/tmp/r454-g11-output`; this bank contains scrubbed copies. Hosted and mirror publication are verified separately after the record commit.",
            "",
        ]
    )
    (ROOT / "TERMINAL.md").write_text("\n".join(lines))


def write_metadata(raw_files):
    for path in ROOT.rglob("__pycache__"):
        shutil.rmtree(path)
    raw_list = {
        "files": [path.relative_to(RAW).as_posix() for path in raw_files],
        "result_files": [f"{face}.json" for face in FACES],
        "sample_log_files": [f"{face}.log" for face in FACES],
        "raw_sources": {
            "output": "<VAR_TMP>/r454-g11-output",
            "tools": "<VAR_TMP>/r454-g11-tools",
        },
        "regime": "SCRUB-POST",
        "source_raw_retained_outside_repo": True,
    }
    write_json(ROOT / "RAW-FILE-LIST.json", raw_list)
    (ROOT / "FILE-COUNT.txt").write_text(
        f"payload_files={len(raw_files)}\nresult_files=4\nface_log_files=4\nos_probe_processes=4\npath_passes=16\nscrub_regime=SCRUB-POST\n"
    )
    (ROOT / "MANIFEST.md").write_text(
        "# Gate 11 bank manifest\n\n"
        f"- payload_files={len(raw_files)} raw files; result_files=4; face_log_files=4; os_probe_processes=4; path_passes=16.\n"
        "- Scope is cause only; candidate_row_count=0; published rows, anchors, answer key, chart, PR, merge, and vLLM are unchanged.\n"
        "- `MD5SUMS` covers every bank file except itself. `INTEGRITY.json` excludes itself and `MD5SUMS` to avoid recursive entries.\n"
    )
    for name in ("IDENTIFIER-SCAN.json", "LINE-WRAP.json", "INTEGRITY.json", "MD5SUMS"):
        path = ROOT / name
        if path.exists():
            path.unlink()
    wrap = subprocess.run(
        [sys.executable, str(REPO / "scripts/line_wrap_check.py"), str(ROOT)],
        check=False,
        capture_output=True,
        text=True,
    )
    write_json(
        ROOT / "LINE-WRAP.json",
        {
            "detector": "scripts/line_wrap_check.py",
            "exit_code": wrap.returncode,
            "hit_count": wrap.stdout.count("hard-wrapped prose"),
        },
    )
    if wrap.returncode != 0:
        print(wrap.stdout, wrap.stderr, file=sys.stderr)
        raise RuntimeError("line-wrap check failed")
    sys.path.insert(0, str(REPO / "scripts"))
    import bank_scrub

    scan = bank_scrub.scan_bank(ROOT)
    write_json(
        ROOT / "IDENTIFIER-SCAN.json",
        {
            "classes": scan["classes"],
            "files": scan["files"],
            "scanner": "scripts/bank_scrub.py",
            "total_hits": scan["occurrences"],
        },
    )
    integrity_path = ROOT / "INTEGRITY.json"
    write_json(integrity_path, {"md5_status": "PENDING"})
    files = bank_files()
    (ROOT / "MD5SUMS").write_text(
        "".join(
            f"{md5_file(path)}  {path.relative_to(ROOT).as_posix()}\n" for path in files
        )
    )
    checked = [path for path in files if path.name not in {"MD5SUMS", "INTEGRITY.json"}]
    failures = [
        path.relative_to(ROOT).as_posix()
        for path in checked
        if md5_file(path)
        != {
            line.split("  ", 1)[1]: line.split("  ", 1)[0]
            for line in (ROOT / "MD5SUMS").read_text().splitlines()
        }[path.relative_to(ROOT).as_posix()]
    ]
    write_json(
        integrity_path,
        {
            "md5_checked_entries": len(checked),
            "md5_failures": len(failures),
            "md5_status": "PASS" if not failures else "FAIL",
            "failures": failures,
        },
    )
    files = bank_files()
    (ROOT / "MD5SUMS").write_text(
        "".join(
            f"{md5_file(path)}  {path.relative_to(ROOT).as_posix()}\n" for path in files
        )
    )


def main():
    pre_registration_commit = subprocess.check_output(
        [
            "git",
            "-C",
            str(REPO),
            "log",
            "-1",
            "--format=%H",
            "--",
            "evidence/p13-1218/r454-g11/PRE-REGISTRATION.md",
        ],
        text=True,
    ).strip()
    launched = {
        name: md5_file(ROOT / "scripts" / name)
        for name in ("r454_g11_probe.py", "r454_g11_driver.sh", "r454_g11_finalize.py")
    }
    preflight_provenance_md5 = md5_file(ROOT / "PROVENANCE.json")
    control_md5 = md5_file(
        REPO / "evidence/p13-1218/r454-g5b-wheel-control/PROVENANCE.json"
    )
    subprocess.run(
        [sys.executable, str(REPO / "scripts/bank_scrub.py"), str(ROOT)],
        check=True,
        capture_output=True,
        text=True,
    )
    session = read_session()
    preflight = read_preflight()
    results = read_results()
    verdict = overall_verdict(results)
    cause = (
        "Greedy tie-break at a near-equal argmax."
        if verdict == "NEAR_TIE_CONFIRMED"
        else "Path-specific floating-point routes; the pre-registered run-to-run spread test does not confirm a near-tie argmax cause."
        if verdict == "NEAR_TIE_REFUTED"
        else "Scores unreachable; the near-tie hypothesis remains unproven."
    )
    faces = {face: face_summary(face, payload) for face, payload in results.items()}
    analysis = {
        "gate": "R454 Gate 11 cause probe",
        "scope": "CAUSE_ONLY_NO_CANDIDATE_ROWS",
        "overall_verdict": verdict,
        "cause": cause,
        "candidate_row_count": 0,
        "session": session,
        "preflight": preflight,
        "faces": faces,
        "published_rows_edited": False,
        "chart_rendered": False,
        "answer_key_repinned": False,
        "anchors_changed": False,
        "pr_changed": False,
        "merge_changed": False,
        "vllm_changed": False,
    }
    write_json(ROOT / "analysis.json", analysis)
    write_json(
        ROOT / "candidate-table.json",
        {
            "rows": [],
            "candidate_row_count": 0,
            "scope": "CAUSE_ONLY_NO_CANDIDATE_ROWS",
            "reason": "A separate measurement round is required before any face becomes eligible.",
        },
    )
    write_card(analysis)
    provenance_path = ROOT / "PROVENANCE.json"
    provenance = json.loads(provenance_path.read_text())
    provenance.update(
        {
            "status": "BANKED",
            "record_branch": "candidate/r242-repeat-control",
            "pre_registration_commit": pre_registration_commit,
            "preflight_provenance_md5": preflight_provenance_md5,
            "control_provenance_md5": control_md5,
            "launcher_digests": {
                name: {
                    "file": f"scripts/{name}",
                    "launched_md5": digest,
                    "banked_md5": md5_file(ROOT / "scripts" / name),
                }
                for name, digest in launched.items()
            },
            "session": session,
            "preflight": preflight,
            "faces": {
                face: {
                    "result_file": f"raw/{face}.json",
                    "log_file": f"raw/{face}.log",
                    "prompt_sha256": payload["prompt_sha256"],
                    "model_src": payload.get("model_src"),
                    "resolved_model": payload.get("resolved_model"),
                    "divergence_index": payload["divergence_index"],
                    "window": payload["window"],
                    "verdict": payload["verdict"],
                }
                for face, payload in results.items()
            },
            "raw_sources": {
                "output": "<VAR_TMP>/r454-g11-output",
                "tools": "<VAR_TMP>/r454-g11-tools",
            },
            "scope": {
                "anchor_changed": False,
                "answer_key_repinned": False,
                "board_edited": False,
                "chart_changed": False,
                "pr_changed": False,
                "merge_claimed": False,
                "vllm_changed": False,
            },
        }
    )
    write_json(provenance_path, provenance)
    raw_files = sorted(path for path in RAW.rglob("*") if path.is_file())
    write_metadata(raw_files)
    print(
        json.dumps(
            {
                "overall_verdict": verdict,
                "faces": {face: payload["verdict"] for face, payload in faces.items()},
                "session": session,
                "raw_files": len(raw_files),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001 - publication failures must be visible
        print(f"GATE11_FINALIZE_ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
