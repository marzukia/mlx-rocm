#!/usr/bin/env python3
"""Recompute R162 paired output and wall reads from raw session JSON."""

import html
import json
import math
import statistics
import sys
from pathlib import Path

MEDIAN_FACTOR = 1.2533
LINE_MS = 127.2232


def read_env(path):
    values = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                values[key] = value
    return values


def stats(walls):
    sd = statistics.stdev(walls) if len(walls) > 1 else 0.0
    se = sd / math.sqrt(len(walls))
    return {
        "n": len(walls),
        "median_ms": statistics.median(walls),
        "mean_ms": statistics.mean(walls),
        "spread_ms": max(walls) - min(walls),
        "sample_sd_ms": sd,
        "se_mean_ms": se,
        "three_sigma_median_ms": 3 * MEDIAN_FACTOR * se,
        "walls_ms": walls,
    }


def main():
    root = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    )
    session_root = root / "session"
    raw = session_root / "raw"
    expected = json.loads((session_root / "scripts/expected_pins.json").read_text())[
        "phi4-mini"
    ]["pr"]
    session = read_env(session_root / "results/session.env")
    arms = []
    for path in sorted(raw.glob("*/results/phi4-mini.json")):
        label = path.parent.parent.name
        wheel = label.split("-", 1)[0]
        payload = json.loads(path.read_text())
        gates = json.loads((path.parent / "gates.json").read_text())
        walls = [
            rep["wall_ms"]
            for rep in payload["reps"]
            if not rep.get("cold") and "error" not in rep
        ]
        arm = stats(walls)
        gate = payload.get("output_gate") or {}
        identity = gate.get("identity_8token") or {}
        ids = gate.get("generated_token_ids") or identity.get("generated_token_ids")
        stream = gate.get("stream_sha") or identity.get("stream_sha")
        logits = gate.get("logits_sha256")
        accepted = bool(
            ids == expected["tokens_8"]
            and len(set(ids or [])) == 8
            and stream == expected["stream_8"]
            and logits == expected["logits_sha256"]
        )
        log_text = (path.parent.parent / "phi4-mini.log").read_text(errors="replace")
        head_lines = [
            line
            for line in log_text.splitlines()
            if line.startswith("R162-LOADED-HEAD-WIDTH ")
        ]
        head = json.loads(head_lines[-1].split(" ", 1)[1]) if head_lines else {}
        arm.update(
            {
                "label": label,
                "wheel": wheel,
                "rc": gates["rc"],
                "first8": ids,
                "stream_sha": stream,
                "logits_sha256": logits,
                "accepted_class_match": accepted,
                "eight_distinct_tokens": len(set(ids or [])) == 8,
                "evictions_zero_every_rep": all(
                    rep.get("evictions") == 0 for rep in payload["reps"]
                ),
                "phase_fields_present": all(
                    all(
                        name in (rep.get("phase_ms") or {})
                        for name in (
                            "prompt_build_ms",
                            "first_decode_enqueue_ms",
                            "first_token_sync_ms",
                        )
                    )
                    for rep in payload["reps"]
                ),
                "loaded_head": head,
                "driver_assessment_match": (payload.get("r162_assessment") or {}).get(
                    "accepted_class_match"
                )
                == ("yes" if accepted else "no"),
            }
        )
        arms.append(arm)
    if len(arms) != 6:
        raise RuntimeError(f"expected six R162 result files, found {len(arms)}")
    pooled = {}
    for wheel in ("candidate", "pr"):
        walls = [
            wall for arm in arms if arm["wheel"] == wheel for wall in arm["walls_ms"]
        ]
        pooled[wheel] = stats(walls)
    candidate_accepted = all(
        arm["accepted_class_match"] and arm["eight_distinct_tokens"]
        for arm in arms
        if arm["wheel"] == "candidate"
    )
    pr_accepted = all(
        arm["accepted_class_match"] for arm in arms if arm["wheel"] == "pr"
    )
    delta = pooled["pr"]["median_ms"] - pooled["candidate"]["median_ms"]
    combined_band = math.sqrt(
        pooled["candidate"]["three_sigma_median_ms"] ** 2
        + pooled["pr"]["three_sigma_median_ms"] ** 2
    )
    faster_beyond = delta > combined_band
    inside_band = abs(delta) <= combined_band
    if not candidate_accepted:
        selected = "C"
    elif faster_beyond:
        selected = "A"
    else:
        selected = "B"
    result = {
        "status": "R162_ANALYSIS_COMPLETE",
        "scope": {
            "decode": "FROZEN",
            "build": "ONE_SMALL_BUILD",
            "pr": "NONE",
            "merge": "NONE",
            "vllm": "UNTOUCHED",
        },
        "provenance": {
            "candidate_source_head": session.get("candidate_source_head"),
            "candidate_library_md5": session.get("candidate_library_md5"),
            "pr_source_head": session.get("pr_source_head"),
            "pr_library_md5": session.get("pr_library_md5"),
            "session": session,
        },
        "median_band_convention": "sample_sd/sqrt(n); three_sigma_median=3*1.2533*se_mean; cold rep excluded from wall statistics; evictions gate includes every rep",
        "combined_band_convention": "sqrt(candidate_band^2 + pr_band^2); positive delta means candidate faster",
        "pooled": pooled,
        "candidate_minus_pr_delta_ms": -delta,
        "pr_minus_candidate_delta_ms": delta,
        "combined_three_sigma_band_ms": combined_band,
        "accepted_class_output": candidate_accepted,
        "pr_accepted_class_output": pr_accepted,
        "faster_beyond_three_sigma": faster_beyond,
        "speed_inside_band": inside_band,
        "reads": {
            "read_a": "FIRED" if selected == "A" else "NOT_FIRED",
            "read_b": "FIRED" if selected == "B" else "NOT_FIRED",
            "read_c": "FIRED" if selected == "C" else "NOT_FIRED",
            "selected_read": selected,
            "read_c_basis": "accepted-class output is absent; the candidate remains outside the accepted stream class",
            "read_a_basis": "accepted-class output and candidate faster than PR beyond the combined three-sigma band",
            "read_b_basis": "accepted-class output with the candidate/PR delta inside the combined band",
        },
        "arms": arms,
        "coverage": {
            "result_files": len(arms),
            "total_reps": sum(len(arm["walls_ms"]) + 1 for arm in arms),
            "steady_reps_analyzed": sum(arm["n"] for arm in arms),
            "cold_reps_excluded": len(arms),
            "all_evictions_zero_every_rep": all(
                arm["evictions_zero_every_rep"] for arm in arms
            ),
            "all_phase_fields_present": all(
                arm["phase_fields_present"] for arm in arms
            ),
            "all_loaded_head_width_128": all(
                arm["loaded_head"].get("head_width") == 128 for arm in arms
            ),
            "all_driver_assessments_match": all(
                arm["driver_assessment_match"] for arm in arms
            ),
        },
    }
    (root / "analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    report = [
        "<!doctype html>",
        '<html><head><meta charset="utf-8"><title>R162 width-contract session</title></head><body>',
        "<h1>R162 width-contract session</h1>",
        f"<p>Selected read: {selected}. Candidate accepted-class output: {str(candidate_accepted).lower()}. PR accepted-class output: {str(pr_accepted).lower()}.</p>",
        f"<p>Pooled candidate median: {pooled['candidate']['median_ms']} ms; pooled PR median: {pooled['pr']['median_ms']} ms; PR minus candidate delta: {delta} ms; combined three-sigma band: {combined_band} ms.</p>",
        f"<p>Read A: {'FIRED' if selected == 'A' else 'NOT_FIRED'}. Read B: {'FIRED' if selected == 'B' else 'NOT_FIRED'}. Read C: {'FIRED' if selected == 'C' else 'NOT_FIRED'}.</p>",
        f"<p>Coverage: six result files, {result['coverage']['total_reps']} total reps, {result['coverage']['steady_reps_analyzed']} steady reps analyzed; all evictions zero in every rep: {str(result['coverage']['all_evictions_zero_every_rep']).lower()}.</p>",
        "<h2>Per-arm output and walls</h2><ul>",
    ]
    for arm in arms:
        report.append(
            f"<li>{html.escape(arm['label'])}: rc={arm['rc']}, accepted_class_match={'yes' if arm['accepted_class_match'] else 'no'}, "
            f"first8={arm['first8']}, stream={arm['stream_sha']}, steady n={arm['n']}, median={arm['median_ms']} ms, "
            f"loaded head width={arm['loaded_head'].get('head_width')}.</li>"
        )
    report.extend(
        [
            "</ul>",
            f"<p>Session start={session.get('start_iso')}; done={session.get('done_iso')}; elapsed={session.get('elapsed_s')} s; cap={session.get('cap_s')} s; cap stopped={session.get('cap_stopped')}; decode=FROZEN; no PR or merge; vLLM untouched.</p>",
            "</body></html>",
        ]
    )
    (root / "report.html").write_text("\n".join(report) + "\n")
    print(
        json.dumps(
            {
                "selected_read": selected,
                "candidate_accepted_class_output": candidate_accepted,
                "candidate_median_ms": pooled["candidate"]["median_ms"],
                "pr_median_ms": pooled["pr"]["median_ms"],
                "delta_ms": delta,
                "combined_band_ms": combined_band,
                "result_files": len(arms),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
