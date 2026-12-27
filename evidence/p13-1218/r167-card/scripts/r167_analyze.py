#!/usr/bin/env python3
"""Build the R167 raw-evidence analysis from the preserved arm files."""

import json
import math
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


def sem(values):
    return statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0


def json_line(log, prefix):
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith(prefix):
            return json.loads(line[len(prefix) :].strip())
    return None


def main():
    session = read_env(RAW / "session.env")
    start_lines = (RAW / "session.log").read_text().splitlines()
    arms = {}
    for result_path in sorted((RAW / "results").glob("*.json")):
        label = result_path.stem
        payload = json.loads(result_path.read_text())
        log = RAW / "logs" / f"{label}.log"
        prompt = json_line(log, "R167-PROMPT") if log.exists() else None
        start = next((line for line in start_lines if f"label={label} " in line), "")
        layouts = []
        allocator = []
        llvm_errors = []
        if log.exists():
            for line in log.read_text(errors="replace").splitlines():
                if "[wmma-layout] blocks_per_CU=" in line and line not in layouts:
                    layouts.append(line)
                if "malloc_failures=" in line:
                    allocator.append(line)
                if "LLVM ERROR" in line or "Disk quota exceeded" in line:
                    llvm_errors.append(line)
        layout = layouts[0] if layouts else None
        dynamic_smem = None
        blocks_per_cu = None
        if layout:
            dynamic_smem = int(re.search(r"dynamic_smem=(\d+)", layout).group(1))
            blocks_per_cu = int(re.search(r"blocks_per_CU=(\d+)", layout).group(1))
        flag_value = None
        venv = None
        if start:
            flag_value = int(re.search(r"value=(\d+)", start).group(1))
            venv = re.search(r"venv=(\S+)", start).group(1)
        routes = []
        for rep in payload.get("reps", []):
            routes.append(
                {
                    "rep": rep["rep"],
                    "cold": rep.get("cold", False),
                    "hits": rep.get("hits"),
                    "inserts": rep.get("inserts"),
                    "evictions": rep.get("evictions"),
                    "path_label": (
                        "PATH_COLD" if rep.get("hits") == 0 else "CACHE_ACTIVE"
                    ),
                    "stream_sha": rep.get("stream_sha"),
                    "wall_ms": rep.get("wall_ms"),
                }
            )
        arms[label] = {
            "valid": payload.get("valid"),
            "complete": payload.get("complete"),
            "wheel_so_md5": payload.get("wheel_so_md5"),
            "repo_head": payload.get("repo_head"),
            "venv": venv,
            "flag": "MLX_ROCM_R159",
            "flag_value": flag_value,
            "prompt": prompt,
            "prompt_tokens": payload.get("prompt_tokens"),
            "steady": payload.get("steady"),
            "dynamic_smem": dynamic_smem,
            "blocks_per_cu": blocks_per_cu,
            "layout": layout,
            "routes": routes,
            "allocator_lines": allocator,
            "llvm_errors": llvm_errors,
            "output_gate": payload.get("output_gate"),
        }
    rounds = []
    for number, control, candidate in (
        (1, "round1-control", "round1-candidate"),
        (2, "round2-control", "round2-candidate"),
    ):
        c = arms[control]
        a = arms[candidate]
        c_walls = [r["wall_ms"] for r in c["routes"] if not r["cold"]]
        a_walls = [r["wall_ms"] for r in a["routes"] if not r["cold"]]
        paired = [x - y for x, y in zip(c_walls, a_walls)]
        rounds.append(
            {
                "round": number,
                "control": control,
                "candidate": candidate,
                "control_median_ms": statistics.median(c_walls),
                "candidate_median_ms": statistics.median(a_walls),
                "candidate_saved_ms": statistics.median(c_walls)
                - statistics.median(a_walls),
                "control_spread_ms": max(c_walls) - min(c_walls),
                "candidate_spread_ms": max(a_walls) - min(a_walls),
                "control_sem_ms": sem(c_walls),
                "candidate_sem_ms": sem(a_walls),
                "paired_rep_delta_mean_ms": statistics.mean(paired),
                "paired_rep_delta_sem_ms": sem(paired),
                "paired_rep_deltas_ms": paired,
            }
        )
    all_paired = [
        value for round_ in rounds for value in round_["paired_rep_deltas_ms"]
    ]
    round_deltas = [round_["candidate_saved_ms"] for round_ in rounds]
    analysis = {
        "status": "RAW_BANKED_PENDING_CLOUDY_RULING",
        "session": session,
        "arms": arms,
        "rounds": rounds,
        "pooled": {
            "paired_rep_mean_ms": statistics.mean(all_paired),
            "paired_rep_sem_ms": sem(all_paired),
            "paired_rep_n": len(all_paired),
            "round_median_mean_ms": statistics.mean(round_deltas),
            "round_median_sem_ms": sem(round_deltas),
            "round_median_n": len(round_deltas),
            "candidate_wins_both_rounds": all(value > 0 for value in round_deltas),
            "formula_note": "Both statistics are reported; Cloudy selects the pre-registered read.",
        },
    }
    (ROOT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R167 terminal",
        "",
        f"STATUS: {analysis['status']}; SESSION_RC={session.get('rc')}; FAILED={session.get('failed')}; CAP_STOPPED={session.get('cap_stopped')}.",
        f"PROVENANCE: wheel={session.get('wheel_md5')}; source_head={session.get('source_head')}; elapsed_s={session.get('elapsed_s')}; cap_s={session.get('cap_s')}; build=false; gpu_used=true.",
        "METHOD: two paired rounds with rotated arm order, n=9 steady per arm, cold excluded; one fixed llama32 arm; no percentages published here.",
    ]
    for label, arm in arms.items():
        steady = arm["steady"] or {}
        gate = arm["output_gate"] or {}
        lines.append(
            f"ARM {label}: valid={arm['valid']} complete={arm['complete']} venv={arm['venv']} wheel={arm['wheel_so_md5']} flag={arm['flag']}={arm['flag_value']} dynamic_smem={arm['dynamic_smem']} blocks_per_CU={arm['blocks_per_cu']} prompt_requested={arm['prompt'].get('requested_prompt_tokens') if arm['prompt'] else None} prompt_processed={arm['prompt'].get('processed_prompt_tokens') if arm['prompt'] else None} steady_n={steady.get('n')} median_ms={steady.get('median_ms')} spread_ms={steady.get('spread_ms')} stream={gate.get('identity_1token', {}).get('stream_sha')} logits={gate.get('identity_8token', {}).get('logits_sha256')}"
        )
        route_text = ",".join(
            f"{r['rep']}:{r['hits']}/{r['inserts']}/{r['evictions']}:{r['path_label']}"
            for r in arm["routes"]
        )
        lines.append(f"ROUTES {label}: {route_text}")
        lines.append(f"LAYOUT {label}: {arm['layout'] or 'MISSING'}")
        lines.append(
            f"MALLOC {label}: {arm['allocator_lines'] or 'NONE'}; LLVM_ERRORS={arm['llvm_errors'] or 'NONE'}"
        )
    for round_ in rounds:
        lines.append(
            f"ROUND {round_['round']}: control_median_ms={round_['control_median_ms']} candidate_median_ms={round_['candidate_median_ms']} candidate_saved_ms={round_['candidate_saved_ms']} control_spread_ms={round_['control_spread_ms']} candidate_spread_ms={round_['candidate_spread_ms']} control_sem_ms={round_['control_sem_ms']} candidate_sem_ms={round_['candidate_sem_ms']} paired_rep_mean_ms={round_['paired_rep_delta_mean_ms']} paired_rep_sem_ms={round_['paired_rep_delta_sem_ms']}"
        )
    pooled = analysis["pooled"]
    lines.extend(
        [
            f"POOLED paired_rep_mean_ms={pooled['paired_rep_mean_ms']} paired_rep_sem_ms={pooled['paired_rep_sem_ms']} n={pooled['paired_rep_n']}",
            f"POOLED round_median_mean_ms={pooled['round_median_mean_ms']} round_median_sem_ms={pooled['round_median_sem_ms']} n={pooled['round_median_n']} candidate_wins_both_rounds={pooled['candidate_wins_both_rounds']}",
            "READ: raw values are banked; Cloudy's pre-registered ruling is pending.",
            "",
        ]
    )
    (ROOT / "terminal.md").write_text("\n".join(lines))
    print(
        json.dumps(
            {
                "status": analysis["status"],
                "arms": len(arms),
                "rounds": len(rounds),
                "pooled": pooled,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
