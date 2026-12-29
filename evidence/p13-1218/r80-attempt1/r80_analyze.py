#!/usr/bin/env python3
"""R80 clean paired-session analyzer. No percentage is emitted."""

import json
import math
import statistics
import sys
from pathlib import Path

FACE = "phi4-mini"
SHAPE_MIN_MS = 152.4
SHAPE_MAX_MS = 157.8
SPREAD_LIMIT_MS = 20.26
EXPECTED_ONE_STREAM = "3cb65cad26f0a517"
EXPECTED_FULL_STREAM = "adc48af7fc0a03dc"
EXPECTED_LOGITS = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
EXPECTED_TOKENS = [976, 88835, 540, 52186, 382, 261, 9800, 3675]
ROUNDS = (1, 2, 3)
ARMS = ("board", "attention")
PROCESSES = (1, 2)


def load_run(root, round_no, arm, process):
    runid = f"r{round_no}-{arm}-p{process}"
    path = root / "results" / f"{runid}.json"
    if not path.exists():
        raise RuntimeError(f"missing result {path}")
    payload = json.loads(path.read_text())
    rc_path = root / "results" / f"{runid}.rc"
    rc = int(rc_path.read_text().strip()) if rc_path.exists() else None
    log_path = root / f"phi4-mini-{arm}-r{round_no}-p{process}-run.log"
    log = log_path.read_text(errors="replace") if log_path.exists() else ""
    return {
        "runid": runid,
        "round": round_no,
        "arm": arm,
        "process": process,
        "payload": payload,
        "rc": rc,
        "log": log,
    }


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


def steady_walls(item):
    return {
        rep.get("rep"): rep.get("wall_ms")
        for rep in item["payload"].get("reps", [])
        if not rep.get("cold")
        and not rep.get("error")
        and isinstance(rep.get("wall_ms"), (int, float))
    }


def arm_stats(item):
    walls = steady_walls(item)
    values = list(walls.values())
    return {
        "runid": item["runid"],
        "rc": item["rc"],
        "identity": identity(item["payload"]),
        "wheel_md5": item["payload"].get("wheel_so_md5"),
        "repo_head": item["payload"].get("repo_head"),
        "errors": common_errors(item),
        "steady_n": len(values),
        "spread_ms": max(values) - min(values) if values else None,
        "walls": walls,
    }


def matched_stats(items):
    by_process = {
        f"r{item['round']}-p{item['process']}": steady_walls(item) for item in items
    }
    if len(by_process) != 6:
        return {
            "errors": [f"process_count={len(by_process)}"],
            "matched_positions": [],
            "position_means_ms": [],
            "matched_median_ms": None,
            "pooled_median_ms": None,
            "steady_n": 0,
        }
    positions = sorted(set.intersection(*(set(walls) for walls in by_process.values())))
    means = [
        statistics.mean(walls[rep] for walls in by_process.values())
        for rep in positions
    ]
    pooled = [wall for walls in by_process.values() for wall in walls.values()]
    return {
        "errors": (
            []
            if positions == list(range(1, 10))
            else [f"matched_positions={positions}"]
        ),
        "matched_positions": positions,
        "position_means_ms": means,
        "matched_median_ms": statistics.median(means) if means else None,
        "pooled_median_ms": statistics.median(pooled) if pooled else None,
        "steady_n": len(pooled),
        "by_process": {key: dict(value) for key, value in by_process.items()},
    }


def paired_stats(board_items, attention_items):
    board = matched_stats(board_items)
    attention = matched_stats(attention_items)
    if board["matched_median_ms"] is None or attention["matched_median_ms"] is None:
        return {
            "errors": ["missing matched wall"],
            "board": board,
            "attention": attention,
        }
    positions = board["matched_positions"]
    if positions != attention["matched_positions"] or positions != list(range(1, 10)):
        return {
            "errors": ["matched position mismatch"],
            "board": board,
            "attention": attention,
        }
    board_means = board["position_means_ms"]
    attention_means = attention["position_means_ms"]
    delta_list = [a - b for a, b in zip(attention_means, board_means)]
    sem_matched = (
        statistics.stdev(delta_list) / math.sqrt(len(delta_list))
        if len(delta_list) > 1
        else None
    )
    process_deltas = []
    for round_no in ROUNDS:
        for process in PROCESSES:
            key = f"r{round_no}-p{process}"
            bvals = list(board["by_process"][key].values())
            avals = list(attention["by_process"][key].values())
            if bvals and avals:
                process_deltas.append(
                    statistics.median(avals) - statistics.median(bvals)
                )
    sem_pooled = (
        statistics.stdev(process_deltas) / math.sqrt(len(process_deltas))
        if len(process_deltas) > 1
        else None
    )
    gain_matched = board["matched_median_ms"] - attention["matched_median_ms"]
    gain_pooled = board["pooled_median_ms"] - attention["pooled_median_ms"]
    return {
        "errors": board["errors"] + attention["errors"],
        "board": board,
        "attention": attention,
        "matched_delta_list_ms": delta_list,
        "matched_sem_ms": sem_matched,
        "pooled_process_delta_list_ms": process_deltas,
        "pooled_sem_ms": sem_pooled,
        "gain_matched_ms": gain_matched,
        "gain_pooled_ms": gain_pooled,
    }


def session_metrics(root, label):
    path = root / f"{label}-session.env"
    if not path.exists():
        return {}
    result = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key] = value
    return result


def full(root, label):
    items = {
        (round_no, arm, process): load_run(root, round_no, arm, process)
        for round_no in ROUNDS
        for arm in ARMS
        for process in PROCESSES
    }
    stats = {key: arm_stats(item) for key, item in items.items()}
    errors = [
        f"{key[1]}_r{key[0]}_p{key[2]}:{error}"
        for key, row in stats.items()
        for error in row["errors"]
    ]
    contested = [
        key
        for key, row in stats.items()
        if row["spread_ms"] is not None and row["spread_ms"] > SPREAD_LIMIT_MS
    ]
    board_items = [
        items[(round_no, "board", process)]
        for round_no in ROUNDS
        for process in PROCESSES
    ]
    attention_items = [
        items[(round_no, "attention", process)]
        for round_no in ROUNDS
        for process in PROCESSES
    ]
    paired = paired_stats(board_items, attention_items)
    errors.extend(paired.get("errors", []))
    board = paired.get("board", {})
    paired.get("attention", {})
    shape_pass = (
        not board.get("errors")
        and board.get("matched_median_ms") is not None
        and board.get("pooled_median_ms") is not None
    )
    shape_pass = (
        shape_pass and SHAPE_MIN_MS <= board["matched_median_ms"] <= SHAPE_MAX_MS
    )
    shape_pass = (
        shape_pass and SHAPE_MIN_MS <= board["pooled_median_ms"] <= SHAPE_MAX_MS
    )
    if (
        errors
        or len(stats) != 12
        or any(row["steady_n"] != 9 for row in stats.values())
    ):
        status = "R80_PARTIAL"
    elif contested:
        status = "R80_CONTESTED"
    elif not shape_pass:
        status = "SHAPE_NON_GRADED"
    else:
        gain_m = paired.get("gain_matched_ms")
        gain_p = paired.get("gain_pooled_ms")
        sem_m = paired.get("matched_sem_ms")
        sem_p = paired.get("pooled_sem_ms")
        if None in (gain_m, gain_p, sem_m, sem_p):
            status = "R80_PARTIAL"
        elif gain_m >= 3 and gain_p >= 3 and gain_m > 3 * sem_m and gain_p > 3 * sem_p:
            status = "R80_PRICED"
        elif (
            gain_m < 0
            and gain_p < 0
            and abs(gain_m) > 3 * sem_m
            and abs(gain_p) > 3 * sem_p
        ):
            status = "R80_REGRESSION"
        else:
            status = "R80_UNRESOLVED"
    wall_scored = status in ("R80_PRICED", "R80_REGRESSION")
    result = {
        "status": status,
        "wall_scored": wall_scored,
        "speed_sentence": "WALLS_ONLY_NO_PERCENTAGE" if wall_scored else "NONE",
        "label": label,
        "errors": errors,
        "contested_runs": [f"r{key[0]}-{key[1]}-p{key[2]}" for key in contested],
        "shape_gate": {
            "status": "SHAPE_PASS" if shape_pass else "SHAPE_NON_GRADED",
            "required_statistics": ["pooled_median", "matched_position_mean_median"],
            "band_ms": [SHAPE_MIN_MS, SHAPE_MAX_MS],
            "board_pooled_median_ms": board.get("pooled_median_ms"),
            "board_matched_median_ms": board.get("matched_median_ms"),
        },
        "paired": paired,
        "arms": {
            f"r{key[0]}-{key[1]}-p{key[2]}": {
                k: v for k, v in row.items() if k != "walls"
            }
            for key, row in stats.items()
        },
        "session": session_metrics(root, label),
        "acceptance": {
            "processes": 12,
            "rounds": 3,
            "processes_per_arm_per_round": 2,
            "reps_per_process": 10,
            "cold_excluded": True,
            "spread_limit_ms": SPREAD_LIMIT_MS,
            "gain_sem_multiplier": 3,
            "minimum_gain_ms": 3,
        },
    }
    (root / f"{label}-results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        f"# R80 clean paired-session terminal ({label})",
        "",
        f"STATUS: {status}.",
        f"SESSION: {result['session']}",
    ]
    lines.append(f"SHAPE: {result['shape_gate']}")
    for key, row in result["arms"].items():
        lines.append(
            f"ARM {key} rc={row['rc']} spread_ms={row['spread_ms']} steady_n={row['steady_n']} wheel_md5={row['wheel_md5']} repo_head={row['repo_head']} identity={row['identity']} errors={row['errors']}"
        )
    lines.append(f"PAIRED: {json.dumps(paired, sort_keys=True)}")
    lines.extend(
        [
            "",
            f"WALL_SCORED={wall_scored}",
            "No percentage. No decode, PR, merge, answer-key, precision, anchor, or vLLM claim.",
        ]
    )
    (root / f"{label}-terminal.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "status": status,
                "wall_scored": wall_scored,
                "errors": errors,
                "contested_runs": result["contested_runs"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if wall_scored else 1


def main():
    if len(sys.argv) != 4 or sys.argv[1] != "full":
        raise SystemExit("usage: r80_analyze.py full ROOT LABEL")
    root = Path(sys.argv[2]).resolve()
    label = sys.argv[3]
    try:
        return full(root, label)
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
