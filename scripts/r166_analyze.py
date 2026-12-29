#!/usr/bin/env python3
"""Recompute R166 attempt-2 output, contract, and paired wall checks."""

import argparse
import json
import math
import re
import statistics
from pathlib import Path

MEDIAN_FACTOR = 1.2533
ANCHOR_TOK_S = 9609.1
ANCHOR_PREFILL_MS = 101.778
PROMPT_N = 978
PHASE_NAMES = ("prompt_build_ms", "first_decode_enqueue_ms", "first_token_sync_ms")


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


def contract_field(log_text, prefix, key):
    match = re.search(rf"R166-{prefix} .*?{key}=([^\s]+)", log_text)
    return match.group(1) if match else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_session")
    parser.add_argument("output")
    parser.add_argument("--attempt1")
    parser.add_argument("--r162-analysis")
    args = parser.parse_args()
    session_root = Path(args.raw_session)
    raw = session_root / "raw"
    output = Path(args.output)
    session = read_env(session_root / "results/session.env")
    build = read_env(session_root / "results/build.env")
    commands = json.loads((session_root / "results/resolved-commands.json").read_text())
    command_by_label = {item["label"]: item for item in commands}
    expected = json.loads((session_root / "scripts/expected_pins.json").read_text())[
        "phi4-mini"
    ]["pr"]
    terminal = (session_root / "terminal.md").read_text()
    arms = []
    for path in sorted(raw.glob("*/results/phi4-mini.json")):
        label = path.parent.parent.name
        wheel = label.split("-", 1)[0]
        config = command_by_label[label]
        payload = json.loads(path.read_text())
        gates = json.loads((path.parent / "gates.json").read_text())
        log_text = (path.parent.parent / "phi4-mini.log").read_text(errors="replace")
        reps = payload.get("reps") or []
        steady = [rep for rep in reps if not rep.get("cold") and "error" not in rep]
        walls = [rep["wall_ms"] for rep in steady]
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
        assessment = payload.get("r166_assessment") or {}
        head_lines = [
            line
            for line in log_text.splitlines()
            if line.startswith("R166-LOADED-HEAD-WIDTH ")
        ]
        head = json.loads(head_lines[-1].split(" ", 1)[1]) if head_lines else {}
        contract = {
            "layout_flag": contract_field(log_text, "LAYOUT-FLAG", "layout[-_]flag"),
            "chunk_count": contract_field(log_text, "CHUNK-COUNT", "chunk[-_]count"),
            "allocation_bytes": contract_field(
                log_text, "ALLOCATION-BYTES", "allocation[-_]bytes"
            ),
            "runtime_dynamic_smem": (
                re.search(r"\[wmma-layout\] dynamic_smem=(\d+)", log_text)
                or [None, None]
            )[1],
        }
        checks = {
            "rc_zero": gates.get("rc") == 0,
            "wheel_md5": payload.get("wheel_so_md5") == config["library_md5"],
            "repo_head": payload.get("repo_head") == config["repo_head"],
            "valid_complete": payload.get("valid") is True
            and payload.get("complete") is True,
            "prompt_tokens_978": payload.get("prompt_tokens") == 978,
            "output_gate": accepted,
            "assessment_match": assessment.get("ACCEPTED_CLASS_MATCH")
            == ("yes" if accepted else "no"),
            "assessment_stream": assessment.get("accepted_stream_sha")
            == expected["stream_8"],
            "assessment_logits": assessment.get("accepted_logits_sha256")
            == expected["logits_sha256"],
            "gates_match": gates.get("ACCEPTED_CLASS_MATCH")
            == ("yes" if accepted else "no")
            and all(gates.get("checks", {}).values()),
            "twenty_one_reps": len(reps) == 21,
            "twenty_steady_reps": len(steady) == 20,
            "evictions_zero_every_rep": bool(reps)
            and all(rep.get("evictions") == 0 for rep in reps),
            "phase_fields_present": bool(reps)
            and all(
                all(name in (rep.get("phase_ms") or {}) for name in PHASE_NAMES)
                for rep in reps
            ),
            "loaded_head_128": head.get("head_width") == 128,
            "layout_flag_false": contract["layout_flag"] == "false",
            "chunk_count_one": contract["chunk_count"] == "1",
            "allocation_32768": contract["allocation_bytes"] == "32768",
            "runtime_allocation_32768": contract["runtime_dynamic_smem"] == "32768",
            "contract_provenance": config["repo_head"] in log_text
            and config["library_md5"] in log_text,
        }
        arm.update(
            {
                "label": label,
                "wheel": wheel,
                "rc": gates.get("rc"),
                "first8": ids,
                "stream_sha": stream,
                "logits_sha256": logits,
                "accepted_class_match": accepted,
                "eight_distinct_tokens": len(set(ids or [])) == 8,
                "evictions_zero_every_rep": checks["evictions_zero_every_rep"],
                "phase_fields_present": checks["phase_fields_present"],
                "loaded_head": head,
                "contract": contract,
                "checks": checks,
                "total_reps": len(reps),
                "steady_reps": len(steady),
            }
        )
        arms.append(arm)
    if len(arms) != 6:
        raise RuntimeError(f"expected six R166 result files, found {len(arms)}")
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
    all_accepted = candidate_accepted and pr_accepted
    delta = pooled["pr"]["median_ms"] - pooled["candidate"]["median_ms"]
    combined_band = math.sqrt(
        pooled["candidate"]["three_sigma_median_ms"] ** 2
        + pooled["pr"]["three_sigma_median_ms"] ** 2
    )
    faster_beyond = delta > combined_band
    inside_band = abs(delta) <= combined_band
    if not all_accepted:
        selected = "C"
    elif faster_beyond:
        selected = "A"
    else:
        selected = "B"
    verdict_words = re.findall(
        r"\b(?:PASS|FAIL|ACCEPTED|REJECTED|GRADED)\b", terminal, re.IGNORECASE
    )
    session_checks = {
        "rc_zero": session.get("rc") == "0",
        "failed_zero": session.get("failed") == "0",
        "six_runs": session.get("ran_count") == "6"
        and session.get("not_run_count") == "0",
        "cap_not_stopped": session.get("cap_s") == "420"
        and session.get("cap_stopped") == "0",
        "decode_frozen": session.get("decode") == "FROZEN",
        "build_reused": build.get("build_reused") == "true"
        and build.get("build_rc") == "0",
        "terminal_no_percentage": "%" not in terminal,
        "terminal_no_verdict_word": not verdict_words,
    }
    all_checks = all(all(arm["checks"].values()) for arm in arms) and all(
        session_checks.values()
    )
    speed = {}
    for wheel in ("candidate", "pr"):
        median = pooled[wheel]["median_ms"]
        tok_s = PROMPT_N / median * 1000
        speed[wheel] = {
            "post_tok_s": tok_s,
            "percent_of_anchor": tok_s / ANCHOR_TOK_S * 100,
        }
    pre_context = None
    if args.r162_analysis:
        r162 = json.loads(Path(args.r162_analysis).read_text())
        pre_context = {}
        for wheel in ("candidate", "pr"):
            median = r162["pooled"][wheel]["median_ms"]
            tok_s = PROMPT_N / median * 1000
            pre_context[wheel] = {
                "post_tok_s": tok_s,
                "percent_of_anchor": tok_s / ANCHOR_TOK_S * 100,
            }
    for wheel in ("candidate", "pr"):
        speed[wheel]["pre_percent_of_anchor"] = (
            pre_context[wheel]["percent_of_anchor"] if pre_context else None
        )
    attempt1 = None
    if args.attempt1:
        attempt1_root = Path(args.attempt1)
        attempt1_env = read_env(attempt1_root / "results/session.env")
        attempt1_build = read_env(attempt1_root / "results/build.env")
        traceback_path = attempt1_root / "traceback.log"
        attempt1 = {
            "session": attempt1_env,
            "build": attempt1_build,
            "exception": (
                traceback_path.read_text() if traceback_path.is_file() else None
            ),
        }
    result = {
        "status": "R166_ANALYSIS_COMPLETE",
        "all_evidence_checks": all_checks,
        "scope": {
            "decode": "FROZEN",
            "build": "ONE_BUILD_REUSED",
            "label": "CANDIDATE_DENOMINATOR_NOT_YET_GRADED",
            "pr": "NONE",
            "merge": "NONE",
            "vllm": "UNTOUCHED",
            "anchor": "NONE",
            "r164": "HELD_PENDING_CLOUDY_RULING",
        },
        "provenance": {
            "candidate_source_head": session.get("candidate_source_head"),
            "candidate_library_md5": session.get("candidate_library_md5"),
            "pr_source_head": session.get("pr_source_head"),
            "pr_library_md5": session.get("pr_library_md5"),
            "session": session,
            "build": build,
        },
        "median_band_convention": "sample_sd/sqrt(n); three_sigma_median=3*1.2533*se_mean; cold rep excluded from wall statistics; evictions gate includes every rep",
        "combined_band_convention": "sqrt(candidate_band^2 + pr_band^2); positive delta means candidate faster",
        "pooled": pooled,
        "candidate_minus_pr_delta_ms": -delta,
        "pr_minus_candidate_delta_ms": delta,
        "combined_three_sigma_band_ms": combined_band,
        "accepted_class_output": all_accepted,
        "candidate_accepted_class_output": candidate_accepted,
        "pr_accepted_class_output": pr_accepted,
        "faster_beyond_three_sigma": faster_beyond,
        "speed_inside_band": inside_band,
        "reads": {
            "read_a": "FIRED" if selected == "A" else "NOT_FIRED",
            "read_b": "FIRED" if selected == "B" else "NOT_FIRED",
            "read_c": "FIRED" if selected == "C" else "NOT_FIRED",
            "selected_read": selected,
            "read_a_basis": "accepted-class output and candidate faster than PR beyond the combined three-sigma band",
            "read_b_basis": "accepted-class output with the candidate/PR delta inside the combined band",
            "read_c_basis": "accepted-class output is absent; the reverted kernel changes computed values",
        },
        "speed_report": {
            "anchor": {
                "model": "Phi-4-mini",
                "prompt_n": PROMPT_N,
                "prefill_tok_s": ANCHOR_TOK_S,
                "prefill_ms": ANCHOR_PREFILL_MS,
                "source": "harness/pins/llama-anchors-9070xt-1209.json",
            },
            "metric": "978-token prompt divided by pooled steady median wall time",
            "arms": speed,
            "pre_context": pre_context,
            "pre_context_note": "R162 bank values are context only; the R162 candidate was later disqualified as half-width attention.",
        },
        "arms": arms,
        "coverage": {
            "result_files": len(arms),
            "total_reps": sum(arm["total_reps"] for arm in arms),
            "steady_reps_analyzed": sum(arm["steady_reps"] for arm in arms),
            "cold_reps_excluded": len(arms),
            "all_evictions_zero_every_rep": all(
                arm["evictions_zero_every_rep"] for arm in arms
            ),
            "all_phase_fields_present": all(
                arm["phase_fields_present"] for arm in arms
            ),
            "all_contract_lines_present": all(
                all(
                    arm["checks"][key]
                    for key in (
                        "layout_flag_false",
                        "chunk_count_one",
                        "allocation_32768",
                        "runtime_allocation_32768",
                    )
                )
                for arm in arms
            ),
            "all_driver_assessments_match": all(
                arm["checks"]["assessment_match"] for arm in arms
            ),
        },
        "session_checks": session_checks,
        "attempt1": attempt1,
    }
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "all_evidence_checks": all_checks,
                "selected_read": selected,
                "candidate_median_ms": pooled["candidate"]["median_ms"],
                "pr_median_ms": pooled["pr"]["median_ms"],
                "delta_ms": delta,
                "combined_band_ms": combined_band,
                "result_files": len(arms),
            },
            sort_keys=True,
        )
    )
    return 0 if all_checks else 1


if __name__ == "__main__":
    raise SystemExit(main())
