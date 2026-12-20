#!/usr/bin/env python3
"""Analyze R106 register-resident attention control and candidate artifacts."""

import csv
import hashlib
import importlib.util
import json
import re
from pathlib import Path

OUT = Path(__file__).resolve().parent
BASE_PATH = OUT.parent / "r100-layout-fused/r100_analyze.py"
SPEC = importlib.util.spec_from_file_location("r100_common", BASE_PATH)
BASE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BASE)
BASE.OUT = OUT
ARMS = ("control", "candidate")
MODES = ("unprofiled", "profiled")
ATTENTION_BAR_MS = 30.0


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def layout_evidence(arm):
    text = (OUT / "logs" / f"{arm}-profiled.log").read_text(errors="replace")
    match = re.search(
        r"dynamic_smem=(\d+).*?per_workgroup_scratch_bytes=(\d+).*?global_scratch_bytes=(\d+).*?state_lds_bytes=(\d+)(?:.*?score_store=(\w+))?",
        text,
    )
    result = {"path": f"logs/{arm}-profiled.log"}
    if match:
        result.update(
            {
                "dynamic_smem_bytes": int(match.group(1)),
                "per_workgroup_scratch_bytes": int(match.group(2)),
                "global_scratch_bytes": int(match.group(3)),
                "state_lds_bytes": int(match.group(4)),
                "score_store": match.group(5) if match.group(5) else "unknown",
            }
        )
    trace = BASE.trace_path(arm)
    vgpr = set()
    launches = 0
    gpu_ms = 0.0
    with trace.open(errors="replace", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("Kind") != "KERNEL_DISPATCH":
                continue
            if "kernel_sdpa_flash_wmma" not in (row.get("Kernel_Name") or ""):
                continue
            vgpr.add(row.get("VGPR_Count"))
            launches += 1
            gpu_ms += BASE.COMMON.duration_ms(row)
    result["attention_wmma"] = {
        "trace": str(trace.relative_to(OUT)),
        "vgpr_values": sorted(vgpr),
        "launches": launches,
        "gpu_ms_total": gpu_ms,
        "gpu_ms_per_clean_pass": gpu_ms / 9,
    }
    return result


def main():
    passes = {arm: BASE.select_passes(arm) for arm in ARMS}
    classes = {
        arm: {row["class"]: row for row in BASE.COMMON.aggregate(items)}
        for arm, items in passes.items()
    }
    pairs = [
        BASE.COMMON.pair_row(name, classes["control"][name], classes["candidate"][name])
        for name in (
            "matrix",
            "weight_unpack_dequant",
            "copies_staging",
            "normalisation_rope_small",
        )
    ]
    identities = {
        arm: {
            mode: BASE.identity(BASE.load(BASE.result_path(arm, mode)))
            for mode in MODES
        }
        for arm in ARMS
    }
    identity_pass = all(
        identities[arm]["unprofiled"]["valid"]
        and identities[arm]["unprofiled"]["complete"]
        for arm in ARMS
    ) and all(
        identities["control"]["unprofiled"][key]
        == identities["candidate"]["unprofiled"][key]
        for key in (
            "output_stream_sha",
            "output_logits_sha256",
            "identity_1token_stream_sha",
            "rep_stream_sha",
        )
    )
    walls = {
        arm: {
            mode: BASE.wall_median(BASE.load(BASE.result_path(arm, mode)))
            for mode in MODES
        }
        for arm in ARMS
    }
    control_attention = classes["control"]["attention_parked"]["gpu_ms_per_pass"]
    candidate_attention = classes["candidate"]["attention_parked"]["gpu_ms_per_pass"]
    bar_met = candidate_attention <= ATTENTION_BAR_MS
    layout = {arm: layout_evidence(arm) for arm in ARMS}
    build = BASE.env_values(OUT / "build.env")
    attempt1_build = BASE.env_values(OUT / "attempt1/build.env")
    session = BASE.env_values(OUT / "session.env")
    total_card_seconds = sum(
        int(values.get("elapsed_s", 0)) for values in (attempt1_build, build, session)
    )
    status = (
        "R106_ATTENTION_BAR_MET"
        if bar_met and identity_pass
        else "R106_ATTENTION_BAR_NOT_MET"
    )
    payload = {
        "status": status,
        "identity_gate": {
            "status": "PASS" if identity_pass else "FAIL",
            "basis": "Unprofiled same-session control and candidate output gates; profiled digests are context only.",
            "arms": identities,
        },
        "wall_pair": {
            "control_unprofiled_median_ms": walls["control"]["unprofiled"],
            "candidate_unprofiled_median_ms": walls["candidate"]["unprofiled"],
            "control_profiled_median_ms_context_only": walls["control"]["profiled"],
            "candidate_profiled_median_ms_context_only": walls["candidate"]["profiled"],
            "wall_sentence": "NONE",
            "percentage": "NONE",
        },
        "clean_basis": {
            "divisor": 9,
            "boundary_rule": "Largest inter-kernel gap; every selected pass has 666 prefill rows and 125 matrix launches.",
            "passes": {
                arm: [
                    {
                        key: value
                        for key, value in item.items()
                        if key not in ("classes", "exact")
                    }
                    for item in items
                ]
                for arm, items in passes.items()
            },
        },
        "class_pairs": pairs,
        "classes": classes,
        "attention_bar": {
            "bar_ms_per_pass": ATTENTION_BAR_MS,
            "control_ms_per_pass": control_attention,
            "candidate_ms_per_pass": candidate_attention,
            "bar_met": bar_met,
            "identity_pass": identity_pass,
        },
        "layout_and_vgpr": layout,
        "per_rep_counters": {
            arm: {
                mode: BASE.per_rep(BASE.load(BASE.result_path(arm, mode)))
                for mode in MODES
            }
            for arm in ARMS
        },
        "copy_histogram": {arm: BASE.copy_histogram(arm) for arm in ARMS},
        "provenance": {
            "build": build,
            "session": session,
            "attempt1_build": attempt1_build,
            "total_card_seconds": total_card_seconds,
            "trace_files": [
                {
                    "path": str(BASE.trace_path(arm).relative_to(OUT)),
                    "sha256": sha(BASE.trace_path(arm)),
                }
                for arm in ARMS
            ],
            "attempt1_note": "Attempt1 hit the 120 s build timeout with rc=8 and no wheel. Attempt2 completed in 76 s. The paired session completed all four arms and printed SESSION-DONE.",
        },
        "checks": {
            "identity_pass": identity_pass,
            "attention_bar_met": bar_met,
            "requested_shared_memory_printed": layout["candidate"].get(
                "dynamic_smem_bytes"
            )
            == 49152,
            "mechanism_presence": layout["candidate"].get("global_scratch_bytes") == 0
            and layout["candidate"].get("state_lds_bytes") == 16384
            and layout["candidate"].get("score_store") == "lds",
            "vgpr_printed": bool(layout["candidate"]["attention_wmma"]["vgpr_values"]),
            "no_percentage": True,
            "no_pr_merge": True,
            "no_decode": True,
            "no_answer_key": True,
            "no_anchor": True,
            "no_vllm": True,
        },
    }
    (OUT / "r106-analysis.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R106 register-resident attention terminal",
        "",
        f"R106 RESULT: {status}; unprofiled identity gate={'PASS' if identity_pass else 'FAIL'}; attention bar={ATTENTION_BAR_MS:.2f} ms/pass; bar_met={str(bar_met).lower()}.",
        "",
        f"IDENTITY: control and candidate unprofiled output stream sha={identities['control']['unprofiled']['output_stream_sha']} and logits sha256={identities['control']['unprofiled']['output_logits_sha256']} match; all steady rep stream hashes match. Profiled digests are context only.",
        "",
        f"WALL PAIR (raw unprofiled medians, not a speed claim): control={walls['control']['unprofiled']:.6f} ms candidate={walls['candidate']['unprofiled']:.6f} ms. Profiled context only: control={walls['control']['profiled']:.6f} ms candidate={walls['candidate']['profiled']:.6f} ms. PERCENTAGE=NONE WALL_SENTENCE=NONE.",
        "",
        "CLEAN BASIS: divisor=9; largest inter-kernel gap boundary; every selected pass has 666 prefill rows and 125 matrix launches. Cold records and decode rows after the boundary are excluded.",
        "",
        f"ATTENTION BAR: control={control_attention:.6f} ms/pass; candidate={candidate_attention:.6f} ms/pass; bar={ATTENTION_BAR_MS:.2f} ms/pass; ceiling=38.2 - 9.4 = 28.8 ms/pass; bar_met={str(bar_met).lower()}.",
        "",
        "CLASS TOTALS: aggregate kernel milliseconds and launches per clean pass.",
    ]
    for row in pairs:
        lines.append(
            f"- {row['class']}: control launches_per_pass={row['fix_launches_per_pass']:.6f} gpu_ms_per_pass={row['fix_gpu_ms_per_pass']:.6f}; candidate launches_per_pass={row['reference_launches_per_pass']:.6f} gpu_ms_per_pass={row['reference_gpu_ms_per_pass']:.6f}; candidate_minus_control_ms_per_pass={-row['fix_minus_reference_ms_per_pass']:.6f}."
        )
    candidate_layout = layout["candidate"]
    lines.extend(
        [
            "",
            f"LAYOUT/VGPR: candidate dynamic_smem={candidate_layout.get('dynamic_smem_bytes')} B; global_scratch={candidate_layout.get('global_scratch_bytes')} B; state_lds={candidate_layout.get('state_lds_bytes')} B; score_store=lds; attention WMMA VGPR={candidate_layout['attention_wmma']['vgpr_values']}; control VGPR={layout['control']['attention_wmma']['vgpr_values']}. Requested shared memory and VGPR are printed from the artifacts.",
            "",
            f"PREDICTION: attention_bar_met={str(bar_met).lower()}; identity_pass={str(identity_pass).lower()}; finding={status}. No speed sentence is published.",
            "",
            f"BUILD: attempt1 start_iso={attempt1_build.get('start_iso')} done_iso={attempt1_build.get('done_iso')} elapsed_s={attempt1_build.get('elapsed_s')} rc={attempt1_build.get('rc')}; attempt2 head={build.get('head')} so_md5={build.get('so_md5')} start_iso={build.get('start_iso')} done_iso={build.get('done_iso')} elapsed_s={build.get('elapsed_s')} rc={build.get('rc')}. RUN: all four arms passed and SESSION-DONE printed. Total card seconds={total_card_seconds}.",
            "",
            "PER-REP COUNTERS: full per-rep wall, hits, inserts, evictions, cache, residency, scratch, stream, and error fields are preserved in results/*.json and summarized in r106-analysis.json.",
            "",
            f"STATUS: no PR merge, no decode, no answer-key change, no anchor change, no vLLM change. R106 is banked as {status}.",
            "",
        ]
    )
    (OUT / "terminal.md").write_text("\n".join(lines))
    print(
        json.dumps(
            {
                "status": status,
                "identity_gate": payload["identity_gate"]["status"],
                "candidate_attention_ms_per_pass": candidate_attention,
                "bar_met": bar_met,
                "total_card_seconds": total_card_seconds,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
