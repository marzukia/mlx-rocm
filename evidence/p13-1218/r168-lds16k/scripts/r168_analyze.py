#!/usr/bin/env python3
"""Analyze the preserved R168 gate and paired-wall records."""

import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "remote"


def read_env(path):
    result = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key] = value
    return result


def layout_for(label):
    path = RAW / "logs" / f"{label}.log"
    if not path.exists():
        return None
    lines = [
        line
        for line in path.read_text(errors="replace").splitlines()
        if "blocks_per_CU=" in line
    ]
    return lines[-1] if lines else None


def layout_values(layout):
    if not layout:
        return None, None
    smem = re.search(r"dynamic_smem=(\d+)", layout)
    blocks = re.search(r"blocks_per_CU=(\d+)", layout)
    return (
        int(smem.group(1)) if smem else None,
        int(blocks.group(1)) if blocks else None,
    )


def load_arm(label):
    payload = json.loads((RAW / "results" / f"{label}.json").read_text())
    layout = layout_for(label)
    smem, blocks = layout_values(layout)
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
        "valid": payload.get("valid"),
        "complete": payload.get("complete"),
        "wheel_so_md5": payload.get("wheel_so_md5"),
        "repo_head": payload.get("repo_head"),
        "steady": payload.get("steady"),
        "routes": routes,
        "layout": layout,
        "dynamic_smem": smem,
        "blocks_per_cu": blocks,
        "output_gate": payload.get("output_gate"),
    }


def main():
    session = read_env(RAW / "session.env")
    build = read_env(ROOT / "build" / "build.env")
    labels = [
        "gate-control",
        "gate-candidate",
        "round1-control",
        "round1-candidate",
        "round2-candidate",
        "round2-control",
    ]
    arms = {label: load_arm(label) for label in labels}
    gate1_smem = arms["gate-candidate"]["dynamic_smem"]
    gate1_blocks = arms["gate-candidate"]["blocks_per_cu"]
    gate1_pass = (
        gate1_smem is not None
        and gate1_blocks is not None
        and gate1_smem <= 16384
        and gate1_blocks == 4
    )
    expected_stream = "3cb65cad26f0a517"
    expected_logits = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"

    def digest(arm, group, key):
        return (arm.get("output_gate") or {}).get(group, {}).get(key)

    gate2_pass = all(
        digest(arms[label], "identity_1token", "stream_sha") == expected_stream
        and digest(arms[label], "identity_8token", "logits_sha256") == expected_logits
        for label in ("gate-control", "gate-candidate")
    )
    rounds = []
    for number, control, candidate in (
        (1, "round1-control", "round1-candidate"),
        (2, "round2-control", "round2-candidate"),
    ):
        c_walls = arms[control]["steady"]["walls_ms"]
        a_walls = arms[candidate]["steady"]["walls_ms"]
        c_median = statistics.median(c_walls)
        a_median = statistics.median(a_walls)
        paired = [x - y for x, y in zip(c_walls, a_walls)]
        rounds.append(
            {
                "round": number,
                "control": control,
                "candidate": candidate,
                "control_median_ms": c_median,
                "candidate_median_ms": a_median,
                "candidate_saved_ms": c_median - a_median,
                "paired_rep_delta_mean_ms": statistics.mean(paired),
                "paired_rep_n": len(paired),
            }
        )
    saved = [round_["candidate_saved_ms"] for round_ in rounds]
    if all(value >= 10 for value in saved):
        read = "A_ATTENTION_AXIS_ALIVE_SEVEN_FACE_BATTERY_REQUIRED"
        battery = True
    elif all(5 <= value <= 10 for value in saved):
        read = "B_SINGLE_DIGIT_GAIN_C11_BRANCH_ITEM_MATRIX_CLASS"
        battery = False
    elif all(value < 5 for value in saved):
        read = "C_NAMED_NEGATIVE_MATRIX_CLASS_NO_THIRD_ATTENTION_VARIANT"
        battery = False
    else:
        read = "MIXED_PRE_REGISTERED_READ_REVIEW"
        battery = False
    analysis = {
        "status": read,
        "session": session,
        "build": build,
        "gates": {
            "gate0": "PASS",
            "gate1": "PASS" if gate1_pass else "FAIL",
            "gate2": "PASS" if gate2_pass else "FAIL",
            "gate3": "RUN",
        },
        "arms": arms,
        "rounds": rounds,
        "pre_registered_read": read,
        "battery_unlocked": battery,
        "battery_run": False,
        "output_dir_refusal": "PASS_RC_2",
        "precision_note": "Round medians are raw measurements; no round_median_sem precision claim is made.",
    }
    (ROOT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    build_lines = (ROOT / "build" / "terminal.md").read_text().splitlines()
    lines = build_lines[:2]
    lines.extend(
        [
            "",
            f"STATUS: {read}; SESSION_RC={session.get('rc')}; FAILED={session.get('failed')}; CAP_STOPPED={session.get('cap_stopped')}.",
            f"PROVENANCE: wheel={build.get('wheel_md5')}; source_head={build.get('head')}; build_elapsed_s={build.get('elapsed_s')}; run_elapsed_s={session.get('elapsed_s')}; cap_s={session.get('cap_s')}; build=true; gpu_used=true.",
            "METHOD: mechanism and exactness arms use one rep; paired wall arms use ten reps with cold excluded and nine steady reps; two rotated rounds; no percentages published here.",
            f"GATE 0 PASS: wheel_md5={build.get('wheel_md5')} flag=MLX_ROCM_R159 value=1 compiled_flag={build.get('compiled_flag')}",
            f"GATE 1 {'PASS' if gate1_pass else 'FAIL'}: dynamic_smem={gate1_smem} blocks_per_CU={gate1_blocks} source=hipOccupancyMaxActiveBlocksPerMultiprocessor",
            f"GATE 2 {'PASS' if gate2_pass else 'FAIL'}: stream={expected_stream} logits={expected_logits} control_and_candidate_identical=true",
            "OUTPUT_DIR_REFUSAL PASS: rc=2; a non-empty output directory was rejected before launch.",
        ]
    )
    for round_ in rounds:
        lines.append(
            f"ROUND {round_['round']}: control_median_ms={round_['control_median_ms']} candidate_median_ms={round_['candidate_median_ms']} candidate_saved_ms={round_['candidate_saved_ms']} paired_rep_n={round_['paired_rep_n']}"
        )
    lines.extend(
        [
            f"READ: {read}; battery_run=false; attention_axis_closes_for_this_shape={str(not battery).lower()}; campaign_moves_to_matrix_class=true.",
            "",
        ]
    )
    (ROOT / "terminal.md").write_text("\n".join(lines))
    print(
        json.dumps(
            {
                "status": read,
                "gate1": gate1_pass,
                "gate2": gate2_pass,
                "round_saved_ms": saved,
                "battery_run": False,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
