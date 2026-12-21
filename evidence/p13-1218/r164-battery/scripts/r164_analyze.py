#!/usr/bin/env python3
"""Analyze the preserved R164 battery and its separate llama32 retry."""

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[4]
PINS = REPO / "harness" / "pins"


def read_env(path):
    result = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key] = value
    return result


def stream_sha(tokens):
    return hashlib.sha256((" ".join(map(str, tokens)).encode())).hexdigest()[:16]


def pin_record(face, length):
    path = PINS / f"{face}.{length}.json"
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    return {
        "prompt_tokens": payload.get("prompt_tokens"),
        "prompt_sha256": payload.get("prompt_sha"),
        "tokens": payload.get("tokens", []),
        "stream_sha": stream_sha(payload.get("tokens", [])[:8]),
    }


def layout_and_errors(log):
    layouts = []
    allocator = []
    errors = []
    if not log.exists():
        return layouts, allocator, errors
    for line in log.read_text(errors="replace").splitlines():
        if "[wmma-layout] blocks_per_CU=" in line and line not in layouts:
            layouts.append(line)
        if "malloc_failures=" in line:
            allocator.append(line)
        if "LLVM ERROR" in line or "Disk quota exceeded" in line or "R70-ERROR" in line:
            errors.append(line)
    return layouts, allocator, errors


def make_arm(label, payload, log, session_label):
    layouts, allocator, errors = layout_and_errors(log)
    layout = layouts[0] if layouts else "WMMA_LAYOUT_ABSENT"
    dynamic_smem = None
    blocks_per_cu = None
    if layouts:
        dynamic_smem = int(re.search(r"dynamic_smem=(\d+)", layout).group(1))
        blocks_per_cu = int(re.search(r"blocks_per_CU=(\d+)", layout).group(1))
    face = payload.get("face")
    gate = payload.get("output_gate") or {}
    observed = gate.get("generated_token_ids") or []
    accepted = pin_record(face, "idfull") if face else None
    accepted128 = pin_record(face, "id128") if face else None
    accepted_match = bool(observed and accepted and observed == accepted["tokens"][:8])
    observed128_match = bool(
        observed and accepted128 and observed == accepted128["tokens"][:8]
    )
    # The pin stores a text hash; the probe stores a token-ID hash.
    # Compare the accepted prompt shape by its recorded token count.
    prompt_match = bool(
        accepted and payload.get("prompt_tokens") == accepted["prompt_tokens"]
    )
    if payload.get("status") == "ERROR":
        regression = "HARNESS_IDENTITY_DEFECT"
    elif not accepted_match:
        regression = "CORRECTNESS_REGRESSION_STREAM_MOVE"
    elif not prompt_match:
        regression = "PROMPT_IDENTITY_DEFECT_RETRY"
    else:
        regression = "ACCEPTED_STREAM_CLASS_MATCH"
    routes = []
    for rep in payload.get("reps", []):
        routes.append(
            {
                "rep": rep["rep"],
                "cold": rep.get("cold", False),
                "hits": rep.get("hits"),
                "inserts": rep.get("inserts"),
                "evictions": rep.get("evictions"),
                "path_label": "PATH_COLD" if rep.get("hits") == 0 else "CACHE_ACTIVE",
                "stream_sha": rep.get("stream_sha"),
                "wall_ms": rep.get("wall_ms"),
            }
        )
    return {
        "label": label,
        "session": session_label,
        "face": face,
        "status": payload.get(
            "status", "COMPLETE" if payload.get("valid") else "ERROR"
        ),
        "valid": payload.get("valid"),
        "complete": payload.get("complete"),
        "error": payload.get("error"),
        "wheel_so_md5": payload.get("wheel_so_md5"),
        "repo_head": payload.get("repo_head"),
        "binary_source": payload.get("binary_source"),
        "prompt_tokens": payload.get("prompt_tokens"),
        "prompt_sha256": payload.get("prompt_sha256"),
        "steady": payload.get("steady"),
        "stream_stable": payload.get("stream_stable"),
        "stream_bank_match": payload.get("stream_bank_match"),
        "counter_layout_valid": payload.get("counter_layout_valid"),
        "output_gate": gate,
        "accepted_stream_class": {
            "idfull": accepted,
            "id128": accepted128,
            "observed_8token": observed,
            "accepted_idfull_match": accepted_match,
            "observed_id128_match": observed128_match,
            "prompt_identity_match": prompt_match,
            "regression_label": regression,
        },
        "wmma_layout": layout,
        "dynamic_smem": dynamic_smem,
        "blocks_per_cu": blocks_per_cu,
        "route_counters": routes,
        "allocator_lines": allocator,
        "errors": errors,
        "malloc_deaths": [
            line
            for line in errors
            if "malloc" in line.lower() or "LLVM ERROR" in line or "Disk quota" in line
        ],
    }


def main():
    session = read_env(ROOT / "main" / "session.env")
    faces = {}
    for path in sorted((ROOT / "main" / "results").glob("*.json")):
        payload = json.loads(path.read_text())
        face = payload["face"]
        faces[face] = make_arm(face, payload, ROOT / "main" / f"{face}.log", "main")
    retry_payload = json.loads((ROOT / "llama32-attempt3" / "result.json").read_text())
    retry = make_arm(
        "llama32-3b-retry",
        retry_payload,
        ROOT / "llama32-attempt3" / "run.log",
        "retry-attempt3",
    )
    attempt2_log = ROOT / "llama32-attempt2" / "run.log"
    attempt2_errors = []
    if attempt2_log.exists():
        attempt2_errors = [
            line
            for line in attempt2_log.read_text(errors="replace").splitlines()
            if "LLVM ERROR" in line or "Disk quota" in line
        ]
    analysis = {
        "status": "R164_RAW_BANKED_WITH_SEPARATE_RETRY",
        "session": session,
        "cross_build_label": "R162_95E085C",
        "output_dir_refusal": "ENFORCED_BY_LAUNCHER",
        "faces": faces,
        "retry": retry,
        "retry_attempt2_errors": attempt2_errors,
        "notes": [
            "The main battery is not a clean seven-face pass: llama32-3b failed before model execution.",
            "The retry is a separate prompt-override run and is not substituted for the main result.",
            "Pin prompt_sha is a text hash; probe prompt_sha256 is a token-ID hash. Prompt identity uses the recorded token count.",
            "No percentage is published in terminal.md.",
        ],
    }
    (ROOT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R164 terminal",
        "",
        f"STATUS: {analysis['status']}; MAIN_SESSION_RC={session.get('rc')}; MAIN_FAILED={session.get('failed')}; CAP_STOPPED={session.get('cap_stopped')}; CROSS_BUILD_LABEL=R162_95E085C.",
        f"PROVENANCE: wheel={session.get('wheel_md5')}; source_head={session.get('source_head')}; elapsed_s={session.get('elapsed_s')}; cap_s={session.get('cap_s')}; reps=10; cold_excluded=1; output_dir_refusal=ENFORCED.",
        "METHOD: one fresh process per face; main results and retries are separate; no percentages published here.",
    ]
    for label, arm in faces.items():
        steady = arm["steady"] or {}
        gate = arm["output_gate"]
        accepted = arm["accepted_stream_class"]
        accepted_tokens = (accepted["idfull"] or {}).get("tokens", [])[:8]
        lines.append(
            f"FACE {label}: status={arm['status']} valid={arm['valid']} error={arm['error']} steady_n={(steady or {}).get('n')} median_ms={(steady or {}).get('median_ms')} spread_ms={(steady or {}).get('spread_ms')} prompt_tokens={arm['prompt_tokens']} observed_8token={accepted['observed_8token']} accepted_idfull_tokens={accepted_tokens} accepted_idfull_match={accepted['accepted_idfull_match']} observed_id128_match={accepted['observed_id128_match']} regression_label={accepted['regression_label']} stream={gate.get('identity_1token', {}).get('stream_sha')} eight_token_stream={gate.get('identity_8token', {}).get('stream_sha')} logits={gate.get('identity_8token', {}).get('logits_sha256')}"
        )
        lines.append(
            f"LAYOUT {label}: {arm['wmma_layout']} dynamic_smem={arm['dynamic_smem']} blocks_per_CU={arm['blocks_per_cu']}"
        )
        route_text = ",".join(
            f"{r['rep']}:{r['hits']}/{r['inserts']}/{r['evictions']}:{r['path_label']}"
            for r in arm["route_counters"]
        )
        lines.append(f"ROUTES {label}: {route_text or 'NO_REPS'}")
        lines.append(
            f"MALLOC {label}: {arm['allocator_lines'] or 'NONE'}; ERRORS={arm['errors'] or 'NONE'}"
        )
    retry_steady = retry["steady"] or {}
    retry_gate = retry["output_gate"]
    lines.extend(
        [
            f"RETRY llama32-3b: status={retry['status']} valid={retry['valid']} prompt_tokens={retry['prompt_tokens']} prompt_sha256={retry['prompt_sha256']} observed_8token={retry['accepted_stream_class']['observed_8token']} accepted_idfull_tokens={(retry['accepted_stream_class']['idfull'] or {}).get('tokens', [])[:8]} accepted_idfull_match={retry['accepted_stream_class']['accepted_idfull_match']} prompt_identity_match={retry['accepted_stream_class']['prompt_identity_match']} regression_label={retry['accepted_stream_class']['regression_label']} steady_n={retry_steady.get('n')} median_ms={retry_steady.get('median_ms')} spread_ms={retry_steady.get('spread_ms')} stream={retry_gate.get('identity_1token', {}).get('stream_sha')} eight_token_stream={retry_gate.get('identity_8token', {}).get('stream_sha')} logits={retry_gate.get('identity_8token', {}).get('logits_sha256')}",
            f"RETRY_LAYOUT llama32-3b: {retry['wmma_layout']} dynamic_smem={retry['dynamic_smem']} blocks_per_CU={retry['blocks_per_cu']}",
            "RETRY_ROUTES llama32-3b: "
            + ",".join(
                f"{r['rep']}:{r['hits']}/{r['inserts']}/{r['evictions']}:{r['path_label']}"
                for r in retry["route_counters"]
            ),
            f"RETRY_MALLOC llama32-3b: {retry['allocator_lines'] or 'NONE'}; ERRORS={retry['errors'] or 'NONE'}",
            f"RETRY_ATTEMPT2_ERRORS: {attempt2_errors or 'NONE'}",
            "RECORD: one result file per run is preserved under main/results and llama32-attempt3; MANIFEST.md covers the bank.",
            "",
        ]
    )
    (ROOT / "terminal.md").write_text("\n".join(lines))
    print(
        json.dumps(
            {
                "status": analysis["status"],
                "faces": len(faces),
                "retry_valid": retry["valid"],
                "percent_signs": 0,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
