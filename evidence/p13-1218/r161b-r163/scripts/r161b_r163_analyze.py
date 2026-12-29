#!/usr/bin/env python3
"""Recompute the R161b/R163 evidence checks from the preserved raw session."""

import argparse
import hashlib
import json
import re
from pathlib import Path


def load_json(path):
    return json.loads(path.read_text())


def stream_sha(tokens):
    return hashlib.sha256(" ".join(map(str, tokens)).encode()).hexdigest()[:16]


def env_values(path):
    values = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_session")
    parser.add_argument("output")
    args = parser.parse_args()
    raw = Path(args.raw_session)
    output = Path(args.output)
    env = env_values(raw / "results/session.env")
    reference = load_json(raw / "results/r161b.json")
    pr = load_json(raw / "results/r163.json")
    plan = load_json(raw / "results/run-plan.json")
    arm = load_json(raw / "raw/r163/results/phi4-mini.json")
    terminal = (raw / "terminal.md").read_text()
    driver_log = (raw / "logs/driver.log").read_text()
    reference_log = (raw / "logs/r161b.log").read_text()
    pr_log = (raw / "logs/r163.log").read_text()
    server_log = (raw / "logs/r161b-server.log").read_text(errors="replace")

    tokens = reference["first8"]
    reference_hash = stream_sha(tokens)
    prompt_n = reference["http_payload"]["timings"]["prompt_n"]
    reference_checks = {
        "eight_tokens": len(tokens) == 8,
        "eight_distinct_tokens": len(set(tokens)) == 8,
        "prompt_n_978": prompt_n == 978,
        "http_tokens_match": reference["http_payload"]["tokens"] == tokens,
        "stream_digest_recomputed": reference_hash == reference["stream_sha"],
        "repeats_no": reference["repeats"] == "no",
        "prediction_honored": reference["prediction_honored"] is True,
        "reference_digest_present": bool(reference.get("cli_md5"))
        and bool(reference.get("gguf_md5")),
        "reference_source_head_present": bool(reference.get("llama_repo_head")),
    }

    assessment = arm["r163_assessment"]
    pr_checks = {
        "prompt_tokens_978": arm["prompt_tokens"] == 978,
        "valid_complete": arm["valid"] is True and arm["complete"] is True,
        "stream_bank_match": arm["stream_bank_match"] is True,
        "retile_off": assessment["retile_off"] is True,
        "r159_unset": assessment["r159_unset"] is True,
        "result_matches_raw_assessment": pr == assessment,
        "output_gate_matches_result": arm["output_gate"]["generated_token_ids"]
        == pr["first8"]
        and arm["output_gate"]["stream_sha"] == pr["stream_sha"],
        "evictions_zero": pr["evictions_per_rep"] == [0],
        "pr_digest_and_head_present": bool(arm.get("wheel_so_md5"))
        and bool(arm.get("repo_head")),
        "pr_log_provenance_present": "R163-PROVENANCE" in pr_log
        and arm["wheel_so_md5"] in pr_log
        and arm["repo_head"] in pr_log,
    }

    fixed = plan["fixed_candidate_for_comparison"]
    reference_matches_pr = reference["stream_sha"] == pr["stream_sha"]
    fixed_matches_reference = fixed["stream_sha"] == reference["stream_sha"]
    fixed_matches_pr = fixed["stream_sha"] == pr["stream_sha"]
    verdict_words = re.findall(
        r"\b(?:PASS|FAIL|ACCEPTED|REJECTED|GRADED)\b", terminal, re.IGNORECASE
    )
    log_checks = {
        "driver_start_done": "R161B-R163-START" in driver_log
        and "R161B-R163-SESSION-DONE" in driver_log,
        "reference_start_done": "R161B-START" in reference_log
        and "R161B-DONE" in reference_log,
        "pr_start_done": "R163-START" in pr_log and "R163-DONE" in pr_log,
        "server_start_done": "R161B-SERVER-START" in server_log
        and "R161B-SERVER-DONE" in server_log,
    }
    session_checks = {
        "rc_zero": env.get("rc") == "0",
        "failed_zero": env.get("failed") == "0",
        "two_runs": env.get("ran_count") == "2" and env.get("not_run_count") == "0",
        "cap_not_stopped": env.get("cap_s") == "420" and env.get("cap_stopped") == "0",
        "decode_frozen": env.get("decode") == "FROZEN",
        "terminal_has_no_percentage": "%" not in terminal,
        "terminal_has_no_verdict_word": not verdict_words,
        "all_log_checks": all(log_checks.values()),
    }
    all_checks = (
        all(reference_checks.values())
        and all(pr_checks.values())
        and all(session_checks.values())
    )
    analysis = {
        "status": "R161B_R163_ANALYSIS_COMPLETE",
        "all_evidence_checks": all_checks,
        "checks": {
            "reference": reference_checks,
            "pr_retile_off": pr_checks,
            "logs": log_checks,
            "session": session_checks,
        },
        "session": env,
        "r161b": {
            "first8": tokens,
            "stream_sha": reference["stream_sha"],
            "repeats": reference["repeats"],
            "distinct_count": reference["distinct_count"],
            "prediction": "HOLDS" if reference["prediction_honored"] else "FALSIFIED",
            "prompt_n": prompt_n,
            "reference_cli_md5": reference["cli_md5"],
            "reference_gguf_md5": reference["gguf_md5"],
            "llama_repo_head": reference["llama_repo_head"],
            "evictions_per_rep": reference["evictions_per_rep"],
        },
        "r163": {
            "first8": pr["first8"],
            "stream_sha": pr["stream_sha"],
            "output_class": pr["output_class"],
            "matches_accepted_pr_adc48af7": pr["matches_accepted_pr_adc48af7"],
            "matches_fixed_candidate_598bd8ec": pr["matches_fixed_candidate_598bd8ec"],
            "retile_off": pr["retile_off"],
            "r159_unset": pr["r159_unset"],
            "evictions_per_rep": pr["evictions_per_rep"],
            "prompt_tokens": arm["prompt_tokens"],
            "pr_source_head": arm["repo_head"],
            "pr_library_md5": arm["wheel_so_md5"],
        },
        "output_class_comparison": {
            "reference_stream_sha": reference["stream_sha"],
            "pr_retile_off_stream_sha": pr["stream_sha"],
            "fixed_candidate_stream_sha": fixed["stream_sha"],
            "fixed_candidate_first8": fixed["first8"],
            "reference_matches_pr_retile_off": reference_matches_pr,
            "fixed_candidate_matches_reference": fixed_matches_reference,
            "fixed_candidate_matches_pr_retile_off": fixed_matches_pr,
            "third_output_class": not fixed_matches_reference and not fixed_matches_pr,
            "operator_answer_key_question": "FIXED_CANDIDATE_DIFFERS_FROM_REFERENCE_AND_PR_RETILE_OFF",
        },
        "scope": {
            "decode": "FROZEN",
            "build": "NOT_RUN",
            "label": "CANDIDATE_DENOMINATOR_NOT_YET_GRADED",
            "pr": "NONE",
            "merge": "NONE",
            "vllm": "UNTOUCHED",
            "anchor": "NONE",
            "r164": "HELD_PENDING_CLOUDY_RULING",
        },
    }
    output.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "status": analysis["status"],
                "all_evidence_checks": all_checks,
                "output": str(output),
            },
            sort_keys=True,
        )
    )
    return 0 if all_checks else 1


if __name__ == "__main__":
    raise SystemExit(main())
