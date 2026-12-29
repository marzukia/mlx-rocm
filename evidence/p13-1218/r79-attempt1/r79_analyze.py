#!/usr/bin/env python3
"""R79 phi4 register-state attention acceptance analyzer."""

import json
import re
import statistics
import sys
from pathlib import Path

FACE = "phi4-mini"
SHAPE_MIN_MS = 152.4
SHAPE_MAX_MS = 157.8
EXPECTED_ONE_STREAM = "3cb65cad26f0a517"
EXPECTED_FULL_STREAM = "adc48af7fc0a03dc"
EXPECTED_LOGITS = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
EXPECTED_TOKENS = [976, 88835, 540, 52186, 382, 261, 9800, 3675]
LAYOUT_RE = re.compile(
    r"\[wmma-layout\] dynamic_smem=(\d+) local_shared_bytes=(\d+) "
    r"per_workgroup_scratch_bytes=(\d+) global_scratch_bytes=(\d+) "
    r"state_lds_bytes=(\d+)"
)


def load_arm(root, arm, process):
    directory = root / f"{FACE}-{arm}-process{process}-raw"
    payloads = list(directory.glob("*.json"))
    if len(payloads) != 1:
        raise RuntimeError(
            f"expected one payload in {directory}, found {len(payloads)}"
        )
    payload = json.loads(payloads[0].read_text())
    rc_path = root / f"{FACE}-{arm}-process{process}-run.rc"
    log_path = root / f"{FACE}-{arm}-process{process}-run.log"
    rc = int(rc_path.read_text().strip()) if rc_path.exists() else None
    log = log_path.read_text(errors="replace") if log_path.exists() else ""
    return {"arm": arm, "process": process, "payload": payload, "rc": rc, "log": log}


def identity(payload):
    gate = payload.get("output_gate", {})
    return {
        "tokens": gate.get("generated_token_ids"),
        "full_stream": gate.get("stream_sha"),
        "logits": gate.get("logits_sha256"),
    }


def common_errors(item):
    payload = item["payload"]
    errors = []
    if item["rc"] != 0:
        errors.append(f"rc={item['rc']}")
    for key in ("complete", "valid", "stream_stable", "counter_layout_valid"):
        if payload.get(key) is not True:
            errors.append(f"{key}={payload.get(key)}")
    gate = payload.get("output_gate", {})
    if gate.get("count") != 8:
        errors.append(f"output_count={gate.get('count')}")
    got = identity(payload)
    if got["tokens"] != EXPECTED_TOKENS:
        errors.append("token_stream_mismatch")
    if got["full_stream"] != EXPECTED_FULL_STREAM:
        errors.append("full_stream_mismatch")
    if got["logits"] != EXPECTED_LOGITS:
        errors.append("logits_mismatch")
    reps = payload.get("reps", [])
    if len(reps) != 10:
        errors.append(f"rep_count={len(reps)}")
    for rep in reps:
        if rep.get("error"):
            errors.append(f"rep{rep.get('rep')}_error")
        elif rep.get("stream_sha") != EXPECTED_ONE_STREAM:
            errors.append(f"rep{rep.get('rep')}_stream_mismatch")
    return errors


def wall_stats(items):
    by_process = {}
    pooled = []
    errors = []
    for item in items:
        walls = {
            rep.get("rep"): rep.get("wall_ms")
            for rep in item["payload"].get("reps", [])
            if not rep.get("cold")
            and not rep.get("error")
            and isinstance(rep.get("wall_ms"), (int, float))
        }
        by_process[item["process"]] = walls
        pooled.extend(walls.values())
    if len(by_process) != 2:
        errors.append(f"process_count={len(by_process)}")
        return (
            {"errors": errors, "matched_positions": [], "position_means_ms": []},
            None,
            None,
        )
    positions = sorted(set.intersection(*(set(walls) for walls in by_process.values())))
    if positions != list(range(1, 10)):
        errors.append(f"matched_positions={positions}")
    means = [
        statistics.mean(by_process[p][rep] for p in by_process) for rep in positions
    ]
    matched_median = statistics.median(means) if means else None
    pooled_median = statistics.median(pooled) if pooled else None
    result = {
        "errors": errors,
        "matched_positions": positions,
        "position_means_ms": means,
        "matched_median_ms": matched_median,
        "pooled_median_ms": pooled_median,
        "spread_ms": max(means) - min(means) if means else None,
        "steady_n": len(pooled),
    }
    return result, matched_median, pooled_median


def shape_control(root):
    items = [load_arm(root, "board", process) for process in (1, 2)]
    errors = []
    for item in items:
        errors.extend(
            f"process{item['process']}:{error}" for error in common_errors(item)
        )
    stats, matched, pooled = wall_stats(items)
    errors.extend(stats["errors"])
    shape_pass = not errors and pooled is not None
    shape_pass = shape_pass and SHAPE_MIN_MS <= pooled <= SHAPE_MAX_MS
    result = {
        "status": "SHAPE_PASS" if shape_pass else "SHAPE_NON_GRADED",
        "gate_statistic": "pooled_median",
        "errors": errors,
        "matched_median_ms": matched,
        "pooled_median_ms": pooled,
        "band_ms": [SHAPE_MIN_MS, SHAPE_MAX_MS],
        "wall": stats,
    }
    (root / "shape-control.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if shape_pass else 1


def layout_proof(item):
    match = LAYOUT_RE.search(item["log"])
    if not match:
        return None
    keys = (
        "dynamic_smem",
        "local_shared_bytes",
        "per_workgroup_scratch_bytes",
        "global_scratch_bytes",
        "state_lds_bytes",
    )
    return dict(zip(keys, (int(value) for value in match.groups())))


def full(root):
    shape = json.loads((root / "shape-control.json").read_text())
    items = {
        (arm, process): load_arm(root, arm, process)
        for arm in ("board", "candidate")
        for process in (1, 2)
    }
    errors = []
    arm_results = {}
    for (arm, process), item in items.items():
        arm_errors = common_errors(item)
        errors.extend(f"{arm}_process{process}:{error}" for error in arm_errors)
        arm_results[f"{arm}_process{process}"] = {
            "rc": item["rc"],
            "identity": identity(item["payload"]),
            "wheel_md5": item["payload"].get("wheel_so_md5"),
            "repo_head": item["payload"].get("repo_head"),
            "errors": arm_errors,
        }
    board_stats, _board_matched, _board_pooled = wall_stats(
        [items[("board", p)] for p in (1, 2)]
    )
    candidate_stats, _candidate_matched, _candidate_pooled = wall_stats(
        [items[("candidate", p)] for p in (1, 2)]
    )
    errors.extend(f"board_wall:{error}" for error in board_stats["errors"])
    errors.extend(f"candidate_wall:{error}" for error in candidate_stats["errors"])
    layouts = {}
    for process in (1, 2):
        item = items[("candidate", process)]
        proof = layout_proof(item)
        layouts[f"process{process}"] = proof
        if proof is None:
            errors.append(f"candidate_process{process}:layout_missing")
        elif (
            proof["dynamic_smem"] > 32768
            or proof["local_shared_bytes"] > 32768
            or proof["state_lds_bytes"] != 0
        ):
            errors.append(f"candidate_process{process}:state_footprint_over_gate")
    shape_pass = shape.get("status") == "SHAPE_PASS"
    if not shape_pass:
        status = "SHAPE_NON_GRADED"
    elif errors:
        status = "DEAD_ARITHMETIC"
    else:
        status = "R79_GATE_PASS"
    wall_scored = status == "R79_GATE_PASS"
    result = {
        "status": status,
        "wall_scored": wall_scored,
        "speed_sentence": "WALLS_ONLY_NO_PERCENTAGE" if wall_scored else "NONE",
        "shape_gate": shape,
        "errors": errors,
        "arms": arm_results,
        "board_wall": board_stats,
        "candidate_wall": candidate_stats,
        "candidate_layout": layouts,
        "acceptance": {
            "state_footprint_max_bytes": 32768,
            "processes_per_arm": 2,
            "reps_per_process": 10,
            "cold_excluded": True,
            "matched_positions": candidate_stats.get("matched_positions"),
        },
    }
    (root / "r79-results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    lines = ["# R79 register-state attention terminal", "", f"STATUS: {status}."]
    lines.append(
        f"SHAPE: status={shape.get('status')} matched_median_ms={shape.get('matched_median_ms')} pooled_median_ms={shape.get('pooled_median_ms')} band_ms={SHAPE_MIN_MS}-{SHAPE_MAX_MS}"
    )
    for key, row in arm_results.items():
        lines.append(
            f"ARM {key} rc={row['rc']} wheel_md5={row['wheel_md5']} repo_head={row['repo_head']} identity={row['identity']} errors={row['errors']}"
        )
    for name, stats in (("board", board_stats), ("candidate", candidate_stats)):
        lines.append(
            f"WALL {name} matched_positions={stats.get('matched_positions')} position_means_ms={stats.get('position_means_ms')} matched_median_ms={stats.get('matched_median_ms')} pooled_median_ms={stats.get('pooled_median_ms')} spread_ms={stats.get('spread_ms')} steady_n={stats.get('steady_n')}"
        )
    for key, proof in layouts.items():
        lines.append(f"LAYOUT {key} {proof}")
    lines.extend(
        [
            "",
            f"WALL_SCORED={wall_scored}",
            "No percentage. No decode, PR, merge, answer-key, precision, anchor, or vLLM claim.",
        ]
    )
    (root / "terminal.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {"status": status, "wall_scored": wall_scored, "errors": errors},
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if wall_scored else 1


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("shape", "full"):
        raise SystemExit("usage: r79_analyze.py shape ROOT | full ROOT")
    root = Path(sys.argv[2]).resolve()
    try:
        return shape_control(root) if sys.argv[1] == "shape" else full(root)
    except Exception as exc:  # noqa: BLE001
        print(
            json.dumps(
                {
                    "status": "ANALYZER_ERROR",
                    "errors": [f"{type(exc).__name__}: {exc}"],
                },
                indent=2,
            )
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
