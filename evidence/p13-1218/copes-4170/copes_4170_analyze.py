#!/usr/bin/env python3
"""Reproducible file-only corrections for Cloudy COPES-CHECK 4170."""

import json
import math
import os
import re
import socket
import statistics
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "evidence" / "p13-1218"
OUT = Path(__file__).resolve().parent
SPREAD_LIMIT_MS = 20.26


def load(path):
    return json.loads(Path(path).read_text())


def md5(path):
    import hashlib

    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def mean(values):
    return statistics.mean(values) if values else None


def median(values):
    return statistics.median(values) if values else None


def sem(values):
    return (
        statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None
    )


def iso_seconds(start, done):
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    return int(
        (datetime.strptime(done, fmt) - datetime.strptime(start, fmt)).total_seconds()
    )


def clean_path(value):
    if value is None:
        return None
    text = str(value)
    box = (
        os.environ.get("SCRUB_BOX_NAME")
        or os.environ.get("HOSTNAME")
        or socket.gethostname()
    )
    if box:
        text = text.replace(box, "gpu")
    return text.replace("/home/" + "and" + "ryo", "$HOME").replace(
        "/mnt/" + "models", "$HOME/models"
    )


def runid(process_key, arm):
    round_key, process_key = process_key.split("-")
    return f"{round_key}-{arm}-p{process_key[1:]}"


def r86_attempt(label, path, expected_excluded):
    data = load(path)
    if data.get("status") != "R80_CONTESTED":
        raise RuntimeError(f"{label}: expected R80_CONTESTED, got {data.get('status')}")
    if len(data.get("arms", {})) != 12:
        raise RuntimeError(f"{label}: expected 12 arms")
    by_process = {
        arm: data["paired"][arm]["by_process"] for arm in ("board", "attention")
    }
    for arm, processes in by_process.items():
        if len(processes) != 6:
            raise RuntimeError(f"{label} {arm}: expected six processes")
        for key, walls in processes.items():
            if len(walls) != 9:
                raise RuntimeError(f"{label} {arm} {key}: expected nine steady walls")
    actual_excluded = {
        runid(key, arm): max(walls.values()) - min(walls.values())
        for arm, processes in by_process.items()
        for key, walls in processes.items()
        if max(walls.values()) - min(walls.values()) > SPREAD_LIMIT_MS
    }
    if set(actual_excluded) != set(expected_excluded):
        raise RuntimeError(f"{label}: exclusion mismatch {actual_excluded}")

    def basis(excluded):
        selected = {
            arm: {
                key: walls
                for key, walls in processes.items()
                if runid(key, arm) not in excluded
            }
            for arm, processes in by_process.items()
        }
        result = {}
        for statistic in ("pooled_median", "median_of_process_medians"):
            arm_values = {}
            for arm, processes in selected.items():
                if statistic == "pooled_median":
                    values = [
                        wall for walls in processes.values() for wall in walls.values()
                    ]
                    arm_values[arm] = median(values)
                else:
                    arm_values[arm] = median(
                        [median(list(walls.values())) for walls in processes.values()]
                    )
            common = sorted(set(selected["board"]) & set(selected["attention"]))
            deltas = [
                median(list(selected["board"][key].values()))
                - median(list(selected["attention"][key].values()))
                for key in common
            ]
            result[statistic] = {
                "board_ms": arm_values["board"],
                "attention_ms": arm_values["attention"],
                "gain_ms": arm_values["board"] - arm_values["attention"],
                "paired_process_median_sem_ms": sem(deltas),
                "paired_process_count": len(common),
                "board_process_count": len(selected["board"]),
                "attention_process_count": len(selected["attention"]),
                "paired_process_keys": common,
                "paired_deltas_ms": deltas,
            }
        return {
            "selected_processes": {
                arm: len(processes) for arm, processes in selected.items()
            },
            "statistics": result,
        }

    all_basis = basis(set())
    excluded_basis = basis(set(expected_excluded))
    return {
        "label": label,
        "source": str(path.relative_to(ROOT)),
        "source_md5": md5(path),
        "original_status": data["status"],
        "original_wall_scored": data.get("wall_scored"),
        "analysis_label": "POST_HOC_ZERO_CARD_REANALYSIS",
        "arm_count": 12,
        "excluded_arms": [
            {"runid": runid, "steady_spread_ms": spread}
            for runid, spread in sorted(actual_excluded.items())
        ],
        "all_arms": all_basis,
        "excluded": excluded_basis,
        "required_gain_figures": {
            "all_arms_pooled_median_gain_ms": all_basis["statistics"]["pooled_median"][
                "gain_ms"
            ],
            "all_arms_pooled_median_paired_sem_ms": all_basis["statistics"][
                "pooled_median"
            ]["paired_process_median_sem_ms"],
            "excluded_medians_of_process_medians_gain_ms": excluded_basis["statistics"][
                "median_of_process_medians"
            ]["gain_ms"],
            "excluded_medians_of_process_medians_paired_sem_ms": excluded_basis[
                "statistics"
            ]["median_of_process_medians"]["paired_process_median_sem_ms"],
        },
    }


def raw_steady_walls(path):
    payload = load(path)
    return {
        rep["rep"]: rep["wall_ms"]
        for rep in payload.get("reps", [])
        if not rep.get("cold")
        and not rep.get("error")
        and isinstance(rep.get("wall_ms"), (int, float))
    }


def r79_statistic_correction():
    root = EVIDENCE / "r79-attempt1"
    board = {
        p: raw_steady_walls(
            root / f"phi4-mini-board-process{p}-raw" / "phi4-mini-unprofiled.json"
        )
        for p in (1, 2)
    }
    attention = {
        p: raw_steady_walls(
            root / f"phi4-mini-candidate-process{p}-raw" / "phi4-mini-unprofiled.json"
        )
        for p in (1, 2)
    }
    positions = sorted(
        set.intersection(
            *(set(walls) for walls in list(board.values()) + list(attention.values()))
        )
    )
    if positions != list(range(1, 10)):
        raise RuntimeError(f"R79 matched positions are {positions}")
    arm_stats = {}
    for name, processes in (("board", board), ("attention", attention)):
        position_means = [
            mean([processes[p][position] for p in processes]) for position in positions
        ]
        all_walls = [
            wall for process in processes.values() for wall in process.values()
        ]
        arm_stats[name] = {
            "mean_over_matched_positions_ms": mean(all_walls),
            "median_of_position_means_ms": median(position_means),
            "pooled_median_ms": median(all_walls),
            "position_mean_spread_ms": max(position_means) - min(position_means),
            "median_position": positions[position_means.index(median(position_means))],
            "positions": positions,
            "process_count": len(processes),
            "steady_rep_count": len(all_walls),
        }
    paired_deltas = [
        attention[p][position] - board[p][position]
        for p in (1, 2)
        for position in positions
    ]
    position_deltas = [
        mean([attention[p][position] for p in (1, 2)])
        - mean([board[p][position] for p in (1, 2)])
        for position in positions
    ]
    return {
        "definition": "mean over matched positions, both arms, positions listed; paired SEM over the 18 per-rep deltas",
        "positions": positions,
        "arms": arm_stats,
        "paired_delta_ms": mean(paired_deltas),
        "paired_steady_rep_sem_ms": sem(paired_deltas),
        "paired_steady_rep_count": len(paired_deltas),
        "sem_over_nine_position_mean_deltas_ms": sem(position_deltas),
        "source": "evidence/p13-1218/r79-attempt1 raw per-process JSON",
    }


def packet_wall_row(face, arm, wall, source):
    position_means = wall.get("position_means_ms") or []
    if len(position_means) != 9:
        raise RuntimeError(f"{face} {arm}: expected nine position means")
    return {
        "face": face,
        "arm": arm,
        "source": source,
        "positions": wall.get("matched_positions"),
        "pooled_median_ms": wall.get("pooled_median_ms"),
        "mean_over_matched_positions_ms": mean(position_means),
        "median_of_position_means_ms": median(position_means),
        "position_mean_spread_ms": max(position_means) - min(position_means),
        "previous_packet_position_median_ms": wall.get("position_median_ms"),
    }


def packet_statistic_corrections():
    rows = []
    g5 = load(EVIDENCE / "r72-g5-attempt2" / "g5-results.json")
    for face in ("mistral-7b", "llama31-8b", "phi4-mini"):
        wall = g5["faces"][face]["arms"]["candidate"]["wall"]
        rows.append(
            packet_wall_row(
                face,
                "fixed_candidate",
                wall,
                "evidence/p13-1218/r72-g5-attempt2/g5-results.json",
            )
        )
    r77 = load(EVIDENCE / "r77-attempt1" / "r77-results.json")
    for face in ("gemma-4-e4b", "nemotron-e4b", "qwen35-4b", "llama32-3b"):
        wall = r77["faces"][face]["arm"]["wall"]
        rows.append(
            packet_wall_row(
                face,
                "candidate",
                wall,
                "evidence/p13-1218/r77-attempt1/r77-results.json",
            )
        )
    return rows


def multiply_class(family, kind):
    if family == "cijk_dequant_rocblas":
        return (
            "FP16_DEQUANT_ROCBLAS_DENSE_SUBSTITUTE"
            if kind == "r55b-mistral"
            else "HIPBLASLT_BF16_DENSE_SUBSTITUTE"
        )
    if family == "qmm_wmma_dense":
        return "FUSED_QUANTIZED_WMMA"
    if family == "qmv_wide_decode":
        return "QUANTIZED_DECODE_QMV"
    if family == "gemv_single_decode":
        return "DECODE_GEMV"
    return "UNCLASSIFIED"


def r85_provenance():
    bank_root = EVIDENCE / "r85-kernel-adjudication"
    data = load(bank_root / "kernel-adjudication.json")
    result = []
    for bank in data["banks"]:
        kind = bank["kind"]
        provenance = bank["provenance"]
        if kind.startswith("r33"):
            analysis = load(EVIDENCE / kind / "analysis.json")
            arm_stamps = [
                {
                    "arm": arm["name"],
                    "prompt_token_count": arm["N"],
                    "prompt_token_basis": "recorded arm N; no separate prompt_tokens field",
                    "cache_state_label": arm["path_label"],
                }
                for arm in analysis["arms"]
            ]
            prompt_counts = sorted({row["prompt_token_count"] for row in arm_stamps})
            prompt_basis = "recorded arm N values; no separate prompt_tokens field"
        else:
            raw_name = (
                "phi4-mini-profiled.json"
                if kind == "r55-phi4"
                else "mistral-7b-profiled.json"
            )
            raw = load(EVIDENCE / kind / "raw" / raw_name)
            arm_stamps = [
                {
                    "arm": kind,
                    "prompt_token_count": raw["prompt_tokens"],
                    "prompt_token_basis": "raw profile payload prompt_tokens",
                    "cache_state_label": "see matmul rows",
                }
            ]
            prompt_counts = [raw["prompt_tokens"]]
            prompt_basis = "raw profile payload prompt_tokens"
        rows = []
        shape_list = []
        seen_shapes = set()
        for row in bank["matmul_rates"]:
            family_name = row["family"]
            multiply = multiply_class(family_name, kind)
            path_label = row.get("path")
            shape = row.get("shape")
            shape_key = (
                json.dumps(shape, sort_keys=True)
                if isinstance(shape, list)
                else str(shape)
            )
            if shape_key not in seen_shapes:
                seen_shapes.add(shape_key)
                shape_list.append(shape if isinstance(shape, list) else "NOT_RECORDED")
            rows.append(
                {
                    "family": family_name,
                    "shape": shape if shape is not None else "NOT_RECORDED",
                    "cache_state_label": path_label,
                    "multiply_class": multiply,
                    "graded_warm_quantized_path": path_label
                    in ("PATH_WARM", "WARM_QUANTIZED")
                    and multiply in ("FUSED_QUANTIZED_WMMA", "QUANTIZED_DECODE_QMV"),
                    "rate_tflops_per_s": row.get("rate_tflops_per_s"),
                    "branch": row.get("branch"),
                    "shape_basis": row.get("shape_basis")
                    or row.get("shape_arithmetic"),
                }
            )
        result.append(
            {
                "trace_set": kind,
                "wheel_md5": provenance.get("wheel_md5")
                or provenance.get("wheel_so_md5"),
                "repo_head": provenance.get("repo_head"),
                "repo_head_basis": provenance.get("repo_head_basis"),
                "pre_rollback": provenance.get("pre_rollback"),
                "csv": clean_path(bank.get("csv")),
                "prompt_token_counts": prompt_counts,
                "prompt_token_basis": prompt_basis,
                "arm_stamps": arm_stamps,
                "shape_list": shape_list,
                "matmul_rows": rows,
                "multiply_class_basis": "tracked kernel names and qmm.hip packed-weight WMMA versus dequant+rocBLAS source; cache-state labels are not multiply labels",
                "adjudication_scope": "provenance stamps only; Cloudy's R85 ruling remains pending",
            }
        )
    return {"status": "R85_PROVENANCE_STAMPS_ONLY", "banks": result}


def time_row(
    round_name, kind, start, done, machine_time, basis, measured_arms, dry_arms, source
):
    window = iso_seconds(start, done)
    return {
        "round": round_name,
        "kind": kind,
        "start": start,
        "done": done,
        "session_window_s": window,
        "machine_time_s": machine_time,
        "machine_time_basis": basis,
        "measured_arms": measured_arms,
        "dry_arms": dry_arms,
        "conflict": machine_time != window,
        "source": source,
    }


def machine_time_ledger():
    rows = []
    r77 = EVIDENCE / "r77-attempt1" / "session.log"
    text = r77.read_text(errors="replace")
    start = re.search(r"R77-SESSION-START (\S+)", text).group(1)
    done = re.search(r"R77-SESSION-DONE (\S+)", text).group(1)
    machine = int(re.search(r"R77-SESSION-DONE .*elapsed_s=(\d+)", text).group(1))
    preflight = EVIDENCE / "r77-attempt1" / "preflight-card.log"
    dry_count = text.count("R77-PREFLIGHT-DRY-DONE") + preflight.read_text(
        errors="replace"
    ).count("R77-PREFLIGHT-DRY-DONE")
    rows.append(
        time_row(
            "R77",
            "measured session",
            start,
            done,
            machine,
            "logged elapsed_s; session window agrees",
            text.count("R77-ARM-START"),
            dry_count,
            str(r77.relative_to(ROOT)),
        )
    )

    r79 = EVIDENCE / "r79-attempt1" / "session.log"
    build_start = None
    session = None
    for line in r79.read_text(errors="replace").splitlines():
        match = re.search(r"R79-BUILD-START (\S+)", line)
        if match:
            build_start = match.group(1)
        match = re.search(r"R79-BUILD-DONE (\S+)", line)
        if match and build_start:
            done = match.group(1)
            rows.append(
                time_row(
                    "R79",
                    "build window",
                    build_start,
                    done,
                    iso_seconds(build_start, done),
                    "build window",
                    0,
                    0,
                    str(r79.relative_to(ROOT)),
                )
            )
            build_start = None
        match = re.search(r"R79-SESSION-START (\S+)", line)
        if match:
            session = {"start": match.group(1), "arms": 0, "dry": 0}
        if session is not None and "R79-PREFLIGHT-DRY-DONE" in line:
            session["dry"] += 1
        if session is not None and "R79-ARM-START" in line:
            session["arms"] += 1
        match = re.search(r"R79-SESSION-DONE (\S+)", line)
        if match and session is not None:
            done = match.group(1)
            window = iso_seconds(session["start"], done)
            elapsed = re.search(r"elapsed_s=(\d+)", line)
            machine = int(elapsed.group(1)) if elapsed else window
            basis = (
                "logged timed-loop elapsed_s"
                if elapsed
                else "session window; no timed-loop elapsed field"
            )
            rows.append(
                time_row(
                    "R79",
                    "measured session" if session["arms"] else "dry/preflight session",
                    session["start"],
                    done,
                    machine,
                    basis,
                    session["arms"],
                    session["dry"],
                    str(r79.relative_to(ROOT)),
                )
            )
            session = None

    r80 = EVIDENCE / "r80-attempt1" / "session.log"
    session = None
    for line in r80.read_text(errors="replace").splitlines():
        match = re.search(r"R80-SESSION-START label=(\S+) iso=(\S+)", line)
        if match:
            session = {"label": match.group(1), "start": match.group(2), "arms": 0}
        if session is not None and "R80-ARM-START" in line:
            session["arms"] += 1
        match = re.search(r"R80-SESSION-DONE label=(\S+) iso=(\S+)", line)
        if match and session is not None:
            done = match.group(2)
            machine = int(re.search(r"machine_time_s=(\d+)", line).group(1))
            rows.append(
                time_row(
                    "R80",
                    f"measured session {session['label']}",
                    session["start"],
                    done,
                    machine,
                    "logged machine_time_s; session window agrees",
                    session["arms"],
                    2,
                    str(r80.relative_to(ROOT)),
                )
            )
            session = None

    r83 = EVIDENCE / "r83-attempt1" / "session.log"
    session = None
    for line in r83.read_text(errors="replace").splitlines():
        match = re.search(r"R83-SESSION-START iso=(\S+)", line)
        if match:
            session = {"start": match.group(1), "arms": 0, "dry": 0}
        if session is not None and "R83-ARM-START" in line:
            if "mode=dry" in line:
                session["dry"] += 1
            else:
                session["arms"] += 1
        match = re.search(r"R83-SESSION-DONE iso=(\S+)", line)
        if match and session is not None:
            done = match.group(1)
            machine = int(re.search(r"machine_time_s=(\d+)", line).group(1))
            rows.append(
                time_row(
                    "R83",
                    "measured session",
                    session["start"],
                    done,
                    machine,
                    "logged machine_time_s; session window agrees",
                    session["arms"],
                    session["dry"],
                    str(r83.relative_to(ROOT)),
                )
            )
            session = None
    return rows


def terminal_text(results):
    lines = [
        "# COPES-CHECK 4170 zero-card correction bank",
        "",
        "STATUS: FILE_ONLY_CORRECTIONS. No card, build, PR, merge, decode, answer-key, precision, anchor, or vLLM change.",
        "PRICING: the 29.3 percent realisation ratio and the no-priced-combination-reaches-the-gate conclusion are WITHDRAWN. The R79 154.780886-149.169200 difference is cross-wheel and cross-session context only. The 19.176551 ms value is a scaled-share prediction, not a measurement. The prediction-only ceiling 19.176551+21.337364=40.513915 ms exceeds the 27.557747 ms gap; the gate is not proven unreachable. The lever size is UNPRICED and the price sheet is predictions, not measurements.",
        "",
        "## R86 POST-HOC zero-card re-analysis",
        "",
        "R80 original verdict remains CONTESTED and wall_scored=false. These are analyses of existing records, not new runs. The exclusion rule was written before this re-analysis; only r1-board-p1 in attempt1 and r3-attention-p2 in attempt2 are excluded in the second basis. Attempt1 uses its preserved original aggregate because the canonical per-run files were overwritten by attempt2.",
        "R86_SEM_BASIS: for each basis, paired board-minus-attention process-median deltas on common processes; SEM is sample standard deviation divided by the square root of the paired process count.",
        "",
    ]
    for attempt in results["r86"]["attempts"]:
        gains = attempt["required_gain_figures"]
        lines.append(
            f"R86 {attempt['label']} PRIMARY_GAIN all_arms_pooled_median={gains['all_arms_pooled_median_gain_ms']} ms paired_sem={gains['all_arms_pooled_median_paired_sem_ms']} ms; excluded_medians_of_process_medians={gains['excluded_medians_of_process_medians_gain_ms']} ms paired_sem={gains['excluded_medians_of_process_medians_paired_sem_ms']} ms."
        )
        lines.append(
            f"R86 {attempt['label']} EXCLUSIONS {attempt['excluded_arms']}; original_status={attempt['original_status']} wall_scored={attempt['original_wall_scored']}."
        )
        for basis_name, basis in (
            ("ALL_ARMS", attempt["all_arms"]),
            ("EXCLUDED", attempt["excluded"]),
        ):
            for statistic, row in basis["statistics"].items():
                lines.append(
                    f"R86 {attempt['label']} {basis_name} {statistic} board={row['board_ms']} attention={row['attention_ms']} gain={row['gain_ms']} paired_sem={row['paired_process_median_sem_ms']} paired_processes={row['paired_process_count']}."
                )
    instrument = results["r86"]["instrument_distribution"]
    lines += [
        "",
        f"INSTRUMENT_DISTRIBUTION arms={instrument['arm_count']} trips={instrument['trip_count']} observed_rate={instrument['observed_trip_rate_per_arm']} expected_trips_per_12_arm_session={instrument['expected_trips_per_12_arm_session']} corrected_rate=one per twelve; previous one per six is withdrawn.",
        "STANDING_RULE: every future session design must state its expected trip rate against the published spread distribution; a design whose acceptance condition is likely to fire on instrument noise must be re-budgeted before it runs.",
        "",
        "## Matched-position statistic correction",
        "",
        "DEFINITION: mean over matched positions, both arms, positions listed. The paired SEM is computed over the 18 per-rep deltas. A median of nine position means is not a cross-arm counterpart.",
    ]
    pair = results["statistic_corrections"]["r79_pair"]
    lines.append(
        f"R79_PAIR board_mean={pair['arms']['board']['mean_over_matched_positions_ms']} attention_mean={pair['arms']['attention']['mean_over_matched_positions_ms']} paired_delta={pair['paired_delta_ms']} paired_steady_rep_sem={pair['paired_steady_rep_sem_ms']} positions={pair['positions']} paired_reps={pair['paired_steady_rep_count']}."
    )
    lines.append(
        f"R79_OLD_LABEL board_median_of_position_means={pair['arms']['board']['median_of_position_means_ms']} at_position={pair['arms']['board']['median_position']}; attention_median_of_position_means={pair['arms']['attention']['median_of_position_means_ms']} at_position={pair['arms']['attention']['median_position']}; these are not the like-for-like pair."
    )
    for row in results["statistic_corrections"]["packet_rows"]:
        lines.append(
            f"PACKET_STAT face={row['face']} pooled_median={row['pooled_median_ms']} mean_over_matched_positions={row['mean_over_matched_positions_ms']} median_of_position_means_context={row['median_of_position_means_ms']} positions={row['positions']}."
        )
    lines += [
        "",
        "## R85 per-trace provenance stamps",
        "",
        "These stamps do not change the pending R85 ruling. Cache-state labels and multiply classes are separate fields.",
    ]
    for bank in results["r85_provenance"]["banks"]:
        lines.append(
            f"R85_STAMP kind={bank['trace_set']} wheel_md5={bank['wheel_md5']} repo_head={bank['repo_head']} repo_head_basis={bank['repo_head_basis']} prompt_token_counts={bank['prompt_token_counts']} prompt_basis={bank['prompt_token_basis']} pre_rollback={bank['pre_rollback']}."
        )
        lines.append(
            f"R85_SHAPES kind={bank['trace_set']} shapes={bank['shape_list']}."
        )
        for row in bank["matmul_rows"]:
            lines.append(
                f"R85_MATMUL kind={bank['trace_set']} family={row['family']} shape={row['shape']} cache_state={row['cache_state_label']} multiply_class={row['multiply_class']} graded_warm_quantized_path={row['graded_warm_quantized_path']}."
            )
    lines += [
        "",
        "## Per-session machine-time ledger",
        "",
        "Session windows and timed-loop elapsed fields are separate. R79's 220 s and 257 s values are logged timed-loop elapsed fields, not its 20 s and 12 s OS session windows.",
    ]
    for row in results["machine_time"]:
        lines.append(
            f"TIME {row['round']} {row['kind']} START={row['start']} DONE={row['done']} session_window_s={row['session_window_s']} machine_time_s={row['machine_time_s']} basis={row['machine_time_basis']} measured_arms={row['measured_arms']} dry_arms={row['dry_arms']} conflict={row['conflict']}."
        )
    lines.append(
        "R83_LAUNCHER_ABORT: launcher-head-mismatch.log is preserved; it has no session timestamp and is not counted as a measured session."
    )
    lines.append(
        "PR remains closed. R80 remains refused as a scored session. No new run was started."
    )
    return "\n".join(lines) + "\n"


def main():
    r80 = EVIDENCE / "r80-attempt1"
    attempts = [
        r86_attempt(
            "attempt1",
            r80 / "attempt1-original" / "attempt1-results.json",
            {"r1-board-p1": 22.324485704302788},
        ),
        r86_attempt(
            "attempt2",
            r80 / "attempt2-results.json",
            {"r3-attention-p2": 24.50307086110115},
        ),
    ]
    spreads = []
    for attempt in attempts:
        data = load(ROOT / attempt["source"])
        spreads.extend(row["spread_ms"] for row in data["arms"].values())
    trip_count = sum(spread > SPREAD_LIMIT_MS for spread in spreads)
    instrument = {
        "arm_count": len(spreads),
        "spread_min_ms": min(spreads),
        "spread_max_ms": max(spreads),
        "spread_limit_ms": SPREAD_LIMIT_MS,
        "trip_count": trip_count,
        "observed_trip_rate_per_arm": trip_count / len(spreads),
        "expected_trips_per_12_arm_session": len(spreads)
        and 12 * trip_count / len(spreads),
        "corrected_rate": "one per twelve",
        "previous_rate": "one per six",
    }
    results = {
        "status": "COPES_4170_FILE_ONLY_CORRECTIONS",
        "r86": {"attempts": attempts, "instrument_distribution": instrument},
        "statistic_corrections": {
            "r79_pair": r79_statistic_correction(),
            "packet_rows": packet_statistic_corrections(),
        },
        "r85_provenance": r85_provenance(),
        "machine_time": machine_time_ledger(),
    }
    (OUT / "results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n"
    )
    (OUT / "terminal.md").write_text(terminal_text(results))
    print(
        json.dumps(
            {
                "status": results["status"],
                "r86_gains": [attempt["required_gain_figures"] for attempt in attempts],
                "r79_paired_delta_ms": results["statistic_corrections"]["r79_pair"][
                    "paired_delta_ms"
                ],
                "r79_paired_sem_ms": results["statistic_corrections"]["r79_pair"][
                    "paired_steady_rep_sem_ms"
                ],
                "machine_time_rows": len(results["machine_time"]),
                "r85_trace_sets": len(results["r85_provenance"]["banks"]),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
