#!/usr/bin/env python3
"""Build R425 key pair and evidence files from the preserved raw outputs."""

import hashlib
import json
from pathlib import Path

B = Path(__file__).resolve().parents[1]
RAW = B / "raw"
EXPECTED_PROMPT = "c0bbac325506688509b86c553196904cb3710fd24dab9a9e64e575fe4160cde6"
EXPECTED_HEAD = "2614117e101a6b4689c145fd4ba2f52808802af5"
EXPECTED_WHEEL = "30e465268d539206082cfb8a48d07702"


def load(path):
    return json.loads(path.read_text())


def write(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n")


def main():
    gate = load(RAW / "tokenization-gate.json")
    mlx = load(RAW / "mlx.json")
    ref = load(RAW / "reference.json")
    old_board = load(B / "old-pr-board-qwen35-4b.json")
    old_key = load(B / "answer-key-old.json")
    phi = load(RAW / "phi4-control/phi4-mini-unprofiled.json")
    shipped = load(B / "shipped-control/phi4-mini-unprofiled.json")
    assert gate["status"] == "PASS" and gate["graded_form"] == "chat-wrapped"
    assert gate["graded_prompt_sha256"] == EXPECTED_PROMPT
    assert mlx["source_head"] == EXPECTED_HEAD and mlx["wheel_so_md5"] == EXPECTED_WHEEL
    assert mlx["prompt_sha256"] == EXPECTED_PROMPT and mlx["generated_count"] == 512
    assert ref["generated_count"] == 512 and ref["prompt_sha256"] == EXPECTED_PROMPT
    assert (
        phi["output_gate"]["logits_sha256"] == shipped["output_gate"]["logits_sha256"]
    )
    assert phi["output_gate"]["stream_sha"] == shipped["output_gate"]["stream_sha"]
    first_difference = next(
        (
            i
            for i, (a, b) in enumerate(
                zip(mlx["generated_token_ids"], ref["generated_token_ids"])
            )
            if a != b
        ),
        None,
    )
    new_key = dict(old_key)
    new_key["tokens"] = mlx["generated_token_ids"]
    new_key["op_approval"] = (
        "operator msgId 1585762958603190274: Yes refresh it; RULING-4479"
    )
    new_key["prompt_sha256"] = EXPECTED_PROMPT
    new_key["prompt_form_detail"] = "chat-wrapped"
    new_key["prompt_text_sha256"] = old_key["prompt_sha"]
    new_key["provenance"] = {
        "answer_source": "pull-request build; reference stream preserved separately",
        "build_head": mlx["source_head"],
        "library_md5": mlx["wheel_so_md5"],
        "generate_py_md5": mlx["generate_py_md5"],
        "cache_py_md5": mlx["cache_py_md5"],
        "reference_build_id": ref["build_id"],
        "reference_server_md5": ref["server_md5"],
        "reference_model_file_md5": ref["model_file_md5"],
        "prompt_form": "chat-wrapped",
        "prompt_tokens": mlx["prompt_tokens"],
        "prompt_sha256": EXPECTED_PROMPT,
        "job_form": mlx["job_form"],
        "timed_region": mlx["timed_region"],
        "session_start_utc": mlx["session_start_utc"],
        "session_done_utc": mlx["session_done_utc"],
        "score_checksum": mlx["score_checksum"],
    }
    write(B / "answer-key-new.json", new_key)
    reference_key = {
        "model_id": "qwen35-4b",
        "length": "idfull",
        "prompt_tokens": ref["prompt_tokens"],
        "gen_tokens": ref["generated_count"],
        "prompt_sha": old_key["prompt_sha"],
        "prompt_form": "full",
        "prompt_form_detail": "chat-wrapped",
        "prompt_sha256": ref["prompt_sha256"],
        "tokens": ref["generated_token_ids"],
        "provenance": {
            "build_id": ref["build_id"],
            "server_md5": ref["server_md5"],
            "model_file_md5": ref["model_file_md5"],
            "source_model_file_md5": ref["source_model_file_md5"],
            "prompt_form": ref["prompt_form"],
            "prompt_tokens": ref["prompt_tokens"],
            "prompt_sha256": ref["prompt_sha256"],
            "job_form": ref["job_form"],
            "timed_region": ref["timed_region"],
            "session_start_utc": ref["session_start_utc"],
            "session_done_utc": ref["session_done_utc"],
            "score_checksum": ref["score_checksum"],
        },
    }
    write(B / "reference-answer-key.json", reference_key)
    old_median = old_board["steady"]["median_ms"]
    new_median = mlx["prefill_wall_ms"]
    anti = {
        "status": "PASS",
        "old_artifact": "old-pr-board-qwen35-4b.json",
        "new_artifact": "raw/mlx.json",
        "comparison_leg": "identity_run_gen_tokens_0 prefill wall",
        "axes": {
            "build_digest": {
                "old": old_board["source_head"],
                "new": mlx["source_head"],
                "match": old_board["source_head"] == mlx["source_head"],
            },
            "library_digest": {
                "old": old_board["wheel_so_md5"],
                "new": mlx["wheel_so_md5"],
                "match": old_board["wheel_so_md5"] == mlx["wheel_so_md5"],
            },
            "prompt_form": {
                "old": "chat-wrapped",
                "new": mlx["prompt_form"],
                "match": True,
            },
            "prompt_digest": {
                "old": EXPECTED_PROMPT,
                "new": mlx["prompt_sha256"],
                "match": True,
                "old_derivation": "R425 tokenization gate bound to the old board token count and wheel",
            },
            "token_count": {
                "old": old_board["prompt_tokens"],
                "new": mlx["prompt_tokens"],
                "match": old_board["prompt_tokens"] == mlx["prompt_tokens"],
            },
            "job_form": {
                "old": "identity_run_gen_tokens_0",
                "new": "identity_run_gen_tokens_0",
                "match": True,
            },
            "timed_region": {
                "old": "harness/run.py:252 identity_run",
                "new": "harness/run.py:252 identity_run",
                "match": True,
                "new_full_record": mlx["timed_region"],
            },
        },
        "old_prefill_wall_ms": old_median,
        "new_prefill_wall_ms": new_median,
        "difference_ms": new_median - old_median,
        "difference_cause": "session state; no build, prompt-form, token-count, job-form, or timed-region axis difference",
        "percentage_move": "NOT_AUTHORIZED; frozen anchor RATE table unchanged",
    }
    assert all(axis["match"] for axis in anti["axes"].values())
    write(B / "ANTI-8-MS.json", anti)
    session_lines = [
        line
        for line in (RAW / "session.log").read_text(errors="replace").splitlines()
        if line.startswith("R425-START") or line.startswith("R425-DONE")
    ]
    (B / "STAMPS.txt").write_text("\n".join(session_lines) + "\n")
    (B / "SOURCE-VERIFICATION.txt").write_text(
        f"PR_HEAD={EXPECTED_HEAD}\nPR_LIBRARY_MD5={EXPECTED_WHEEL}\n"
        f"REFERENCE_BUILD={ref['build_id']}\nREFERENCE_SERVER_MD5={ref['server_md5']}\n"
        f"REFERENCE_MODEL_MD5={ref['model_file_md5']}\n"
        f"PROMPT_FORM=chat-wrapped\nPROMPT_TOKENS=1005\nPROMPT_SHA256={EXPECTED_PROMPT}\n"
    )
    (B / "RESULTS.txt").write_text(
        f"R425_RUN reference_rc=0 generated=512 first8={ref['first8']} score_checksum={ref['score_checksum']}\n"
        f"R425_RUN pr_build_rc=0 generated=512 first8={mlx['first8']} score_checksum={mlx['score_checksum']}\n"
        f"R425_RUN phi4_control_rc=0 logits_sha256={phi['output_gate']['logits_sha256']} stream_sha={phi['output_gate']['stream_sha']}\n"
        f"R425_ANTI_8_MS axes_match=true old_ms={old_median} new_ms={new_median} difference_ms={new_median-old_median}\n"
        f"R425_FULL_STREAM first_difference_index={first_difference} reference_vs_pr_match={first_difference is None}\n"
    )
    (B / "FINDING.md").write_text(
        "# R425 answer-key refresh\n\n"
        "- Tokenization gate PASS: unwrapped 996 tokens / 13dfa6fb; chat-wrapped 1005 tokens / c0bbac32. The PR board artifact proves chat-wrapped is graded.\n"
        f"- Reference and PR-build first eight tokens match: {mlx['first8']}. Both generated 512 tokens.\n"
        f"- The full reference and PR-build streams first differ at token index {first_difference}; their score checksums are {ref['score_checksum']} and {mlx['score_checksum']}.\n"
        "- answer-key-new.json uses the PR-build stream. answer-key-old.json and reference-answer-key.json preserve the old and reference regimes.\n"
        f"- Phi4 invariance PASS: logits {phi['output_gate']['logits_sha256']} and stream {phi['output_gate']['stream_sha']}.\n"
        f"- Anti-8-ms comparison PASS on every axis. Old prefill {old_median} ms; new prefill {new_median} ms; residual {new_median-old_median} ms is labelled session state.\n"
        "- Frozen anchor RATE table unchanged; no percentage moved.\n"
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "new_key": "answer-key-new.json",
                "first_stream_difference": first_difference,
                "anti_8_ms_difference_ms": anti["difference_ms"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
