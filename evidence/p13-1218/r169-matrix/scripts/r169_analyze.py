#!/usr/bin/env python3
"""Summarize the R169 build, trace, exactness, and stopped-wall records."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_env(path):
    result = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key] = value
    return result


def result(group, name):
    return json.loads((ROOT / group / "results" / f"{name}.json").read_text())


def arm_record(group, name):
    payload = result(group, name)
    log = (ROOT / group / "logs" / f"{name}.log").read_text(errors="replace")
    layout = next((line for line in log.splitlines() if "blocks_per_CU=" in line), None)
    smem = re.search(r"dynamic_smem=(\d+)", layout or "")
    blocks = re.search(r"blocks_per_CU=(\d+)", layout or "")
    qmm = next((line for line in log.splitlines() if "[qmm-path] WMMA" in line), None)
    row = re.search(r"row_reuse_value=(\d+)", qmm or "")
    gate = payload.get("output_gate") or {}
    return {
        "valid": payload.get("valid"),
        "wheel_so_md5": payload.get("wheel_so_md5"),
        "repo_head": payload.get("repo_head"),
        "steady": payload.get("steady"),
        "stream": (gate.get("identity_1token") or {}).get("stream_sha"),
        "logits": (gate.get("identity_8token") or {}).get("logits_sha256"),
        "dynamic_smem": int(smem.group(1)) if smem else None,
        "blocks_per_cu": int(blocks.group(1)) if blocks else None,
        "row_reuse_value": int(row.group(1)) if row else None,
    }


def main():
    attempts = {}
    for number in (1, 2, 3):
        directory = ROOT / "build" / f"attempt{number}"
        env = read_env(directory / "build.env")
        log = (directory / "build.log").read_text(errors="replace")
        error = next(
            (
                line
                for line in log.splitlines()
                if "error:" in line and "Failed to build" not in line
            ),
            None,
        )
        attempts[str(number)] = {
            "status": env.get("status"),
            "build_rc": env.get("build_rc"),
            "elapsed_s": env.get("elapsed_s"),
            "wheel_md5": env.get("wheel_md5"),
            "first_compiler_error": error,
        }
    profile_session = read_env(ROOT / "profile" / "session.env")
    wall_session = read_env(ROOT / "wall" / "session.env")
    profile_arms = {
        name: arm_record("profile", name)
        for name in (
            "control-prefill",
            "candidate-prefill",
            "control-both",
            "candidate-both",
        )
    }
    wall_arms = {
        name: arm_record("wall", name) for name in ("gate-control", "gate-candidate")
    }
    trace_count = len(list((ROOT / "profile" / "traces").rglob("*.csv")))
    expected_stream = "3cb65cad26f0a517"
    expected_logits = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
    exactness_pass = all(
        arm["stream"] == expected_stream and arm["logits"] == expected_logits
        for arm in wall_arms.values()
    )
    analysis = {
        "status": "R169_GATE2_EXACTNESS_FAIL",
        "build_attempts": attempts,
        "profile": {
            "session": profile_session,
            "trace_csv_count": trace_count,
            "mechanism": "NOT_PROVEN",
            "arms": profile_arms,
        },
        "wall": {
            "session": wall_session,
            "gate1": "PASS",
            "gate2": "PASS" if exactness_pass else "FAIL",
            "gate3": "NOT_RUN",
            "arms": wall_arms,
        },
        "exactness": {
            "expected_stream": expected_stream,
            "expected_logits": expected_logits,
            "pass": exactness_pass,
        },
        "funding": {
            "matrix_time_per_pass_ms": None,
            "paired_wall_gain_ms": None,
            "status": "NOT_RUN",
        },
        "output_dir_refusal": "ENFORCED_BY_LAUNCHERS",
    }
    (ROOT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R169 terminal",
        "",
        f"STATUS: {analysis['status']}; PROFILE_RC={profile_session.get('rc')}; WALL_RC={wall_session.get('rc')}; WALL_GATE3={wall_session.get('gate3')}.",
        f"PROVENANCE: final_wheel={attempts['3'].get('wheel_md5')}; source_head=728c64d306b1d0fdf1c3052c3ab93b49f74070a2; no percentages published here.",
    ]
    for number, attempt in attempts.items():
        lines.append(
            f"BUILD ATTEMPT {number}: status={attempt['status']} build_rc={attempt['build_rc']} elapsed_s={attempt['elapsed_s']} wheel_md5={attempt['wheel_md5']} first_compiler_error={attempt['first_compiler_error']}"
        )
    lines.extend(
        [
            f"PROFILE: elapsed_s={profile_session.get('elapsed_s')} trace_csv_count={trace_count} mechanism=NOT_PROVEN staging=NOT_MEASURED dense_Cijk=NOT_MEASURED",
            f"EXACTNESS {'PASS' if exactness_pass else 'FAIL'}: expected_stream={expected_stream} control_stream={wall_arms['gate-control']['stream']} candidate_stream={wall_arms['gate-candidate']['stream']} expected_logits={expected_logits} control_logits={wall_arms['gate-control']['logits']} candidate_logits={wall_arms['gate-candidate']['logits']}",
            f"WALL: elapsed_s={wall_session.get('elapsed_s')} gate1={wall_session.get('gate1')} gate2={wall_session.get('gate2')} gate3={wall_session.get('gate3')}",
            "READ: stopped at the first measured failure; no paired wall run and no funding verdict; output-dir refusal enforced by the launchers.",
            "",
        ]
    )
    (ROOT / "terminal.md").write_text("\n".join(lines))
    print(
        json.dumps(
            {
                "status": analysis["status"],
                "trace_csv_count": trace_count,
                "exactness_pass": exactness_pass,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
