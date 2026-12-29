#!/usr/bin/env python3
"""R287 zero-card object and answer-key proof."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

PR_HEAD = "ff7bb2589018cc079e375d65d5d44e89dc19fffc"
CANDIDATE_HEAD = "17b7e4953e37187595d783d51704f4fb879998e1"
PRODUCT_PATH = "mlx/backend/rocm/flash_attention_wmma.hip"
QMM_PATH = "mlx/backend/rocm/quantized/qmm.hip"
CANDIDATE_WHEEL = "2c9dfd4e5611b5defd39e3d745d4c95d"
FACES = (
    "phi4-mini",
    "gemma-4-e4b",
    "llama31-8b",
    "llama32-3b",
    "mistral-7b",
    "nemotron-e4b",
    "qwen35-4b",
)
BANK = Path("evidence/p13-1218/r279-region-a-board/attempt1")
R255_TERMINAL = Path("evidence/p13-1218/r255-candidate-state/TERMINAL.md")


def git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=False
    )


def output(repo, *args):
    result = git(repo, *args)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "git command failed")
    return result.stdout


def blob(repo, revision, path):
    result = git(repo, "ls-tree", revision, "--", path)
    if result.returncode:
        return None
    fields = result.stdout.strip().split()
    return fields[2] if len(fields) >= 3 else None


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def stream_sha(tokens):
    return hashlib.sha256((" ".join(map(str, tokens))).encode()).hexdigest()


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r287_proof.py REPO OUT_DIR")
    repo = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)

    ancestry = git(repo, "merge-base", "--is-ancestor", PR_HEAD, CANDIDATE_HEAD)
    name_status = output(repo, "diff", "--name-status", PR_HEAD, CANDIDATE_HEAD)
    numstat = output(repo, "diff", "--numstat", PR_HEAD, CANDIDATE_HEAD)
    changes = {}
    for line in numstat.splitlines():
        fields = line.split("\t")
        if len(fields) >= 3:
            changes[fields[-1]] = (fields[0], fields[1])
    files = []
    for line in name_status.splitlines():
        fields = line.split("\t")
        path = fields[-1]
        insertions, deletions = changes.get(path, ("0", "0"))
        files.append(
            {
                "path": path,
                "status": fields[0],
                "scope": (
                    "product"
                    if path.startswith(("mlx/", "python/"))
                    else "record_or_probe"
                ),
                "pr_blob": blob(repo, PR_HEAD, path),
                "candidate_blob": blob(repo, CANDIDATE_HEAD, path),
                "insertions": insertions,
                "deletions": deletions,
            }
        )
    product = [item for item in files if item["scope"] == "product"]
    product_pass = (
        ancestry.returncode == 0
        and len(product) == 1
        and product[0]["path"] == PRODUCT_PATH
        and (product[0]["insertions"], product[0]["deletions"]) == ("42", "27")
        and blob(repo, PR_HEAD, QMM_PATH) == blob(repo, CANDIDATE_HEAD, QMM_PATH)
    )
    non_product = [item["path"] for item in files if item["scope"] != "product"]

    terminal = (repo / R255_TERMINAL).read_text()
    provenance_lines = [
        line
        for line in terminal.splitlines()
        if CANDIDATE_WHEEL in line and CANDIDATE_HEAD in line
    ]
    analysis = json.loads((repo / BANK / "analysis.json").read_text())
    raw_rows = {face: [] for face in FACES}
    for pid, row in analysis["processes"].items():
        if row.get("group") != "board_on" or row.get("face") not in raw_rows:
            continue
        path = BANK / (pid + ".json")
        raw = json.loads((repo / path).read_text())
        raw_rows[row["face"]].append((pid, path, raw))

    prompt_text = output(
        repo, "show", f"{CANDIDATE_HEAD}:harness/battery/identity_prompt.txt"
    )
    prompt_text_sha = hashlib.sha256(prompt_text.encode()).hexdigest()
    pin_reports = []
    for face in FACES:
        pin_path = f"harness/pins/{face}.idfull.json"
        pin = json.loads(output(repo, "show", f"{CANDIDATE_HEAD}:{pin_path}"))
        expected = stream_sha(pin["tokens"][:8])
        processes = []
        for pid, path, raw in raw_rows[face]:
            processes.append(
                {
                    "pid": pid,
                    "raw_file": str(path),
                    "raw_file_md5": md5(repo / path),
                    "candidate_wheel": raw.get("wheel_so_md5"),
                    "wheel_match": raw.get("wheel_so_md5") == CANDIDATE_WHEEL,
                    "candidate_gen8_sha": raw.get("gen8_sha"),
                    "pin_first8_sha256": expected,
                    "stream_match": raw.get("gen8_sha") == expected,
                    "candidate_prompt_tokens": raw.get("prompt_tokens"),
                    "pin_prompt_tokens": pin["prompt_tokens"],
                    "prompt_tokens_match": raw.get("prompt_tokens")
                    == pin["prompt_tokens"],
                    "candidate_prompt_sha256": raw.get("prompt_sha256"),
                    "raw_repo_head": raw.get("repo_head"),
                }
            )
        pin_reports.append(
            {
                "face": face,
                "pin_path": pin_path,
                "pin_prompt_sha": pin["prompt_sha"],
                "candidate_head_prompt_text_sha256": prompt_text_sha,
                "pin_prompt_sha_match": pin["prompt_sha"] == prompt_text_sha,
                "pin_prompt_form": pin.get("prompt_form"),
                "runner_prompt_form": "full",
                "prompt_form_match": pin.get("prompt_form") == "full",
                "pin_prompt_tokens": pin["prompt_tokens"],
                "processes_checked": len(processes),
                "processes_matching_stream": sum(
                    item["stream_match"] for item in processes
                ),
                "processes_matching_prompt_tokens": sum(
                    item["prompt_tokens_match"] for item in processes
                ),
                "stream_match": bool(processes)
                and all(item["stream_match"] for item in processes),
                "prompt_tokens_match": bool(processes)
                and all(item["prompt_tokens_match"] for item in processes),
                "all_wheels_match": bool(processes)
                and all(item["wheel_match"] for item in processes),
                "processes": processes,
            }
        )

    stream_mismatches = [
        item["face"] for item in pin_reports if not item["stream_match"]
    ]
    prompt_mismatches = [
        item["face"] for item in pin_reports if not item["prompt_tokens_match"]
    ]
    raw_repo_heads = sorted(
        {
            item["raw_repo_head"]
            for report in pin_reports
            for item in report["processes"]
            if item["raw_repo_head"]
        }
    )
    findings = []
    if not product_pass:
        findings.append("PRODUCT_DELTA_FAIL")
    if non_product:
        findings.append("WHOLE_TREE_DELTA_INCLUDES_RECORD_OR_PROBE_PATHS")
    if stream_mismatches:
        findings.append("ANSWER_KEY_STREAM_MISMATCH:" + ",".join(stream_mismatches))
    if prompt_mismatches:
        findings.append(
            "ANSWER_KEY_PROMPT_TOKEN_MISMATCH:" + ",".join(prompt_mismatches)
        )
    if raw_repo_heads != [CANDIDATE_HEAD]:
        findings.append("R279_RAW_REPO_HEAD_DIFFERS_FROM_CANDIDATE_HEAD")

    object_report = {
        "status": "COMPLETE_WITH_FINDINGS" if findings else "COMPLETE",
        "pr_head": PR_HEAD,
        "candidate_head": CANDIDATE_HEAD,
        "ancestry_pass": ancestry.returncode == 0,
        "whole_tree_changed_path_count": len(files),
        "whole_tree_only_attention": len(files) == 1,
        "product_delta": {
            "status": "PASS" if product_pass else "FAIL",
            "scope": "product source paths only",
            "changed_paths": [item["path"] for item in product],
            "expected_insertions": "42",
            "expected_deletions": "27",
            "qmm_blob_match": blob(repo, PR_HEAD, QMM_PATH)
            == blob(repo, CANDIDATE_HEAD, QMM_PATH),
        },
        "record_or_probe_paths": non_product,
        "files": files,
        "candidate_wheel_provenance": {
            "status": "PASS" if provenance_lines else "FAIL",
            "source": str(R255_TERMINAL),
            "source_sha256": hashlib.sha256(terminal.encode()).hexdigest(),
            "matching_lines": len(provenance_lines),
            "wheel_md5": CANDIDATE_WHEEL,
            "candidate_head": CANDIDATE_HEAD,
        },
        "r279_raw_repo_heads": raw_repo_heads,
        "findings": findings,
    }
    answer_report = {
        "status": "PASS" if not stream_mismatches and not prompt_mismatches else "FAIL",
        "comparison_scope": "first 8 generated tokens; R279 does not record the full pin stream",
        "pin_revision": CANDIDATE_HEAD,
        "candidate_wheel": CANDIDATE_WHEEL,
        "processes_checked": sum(item["processes_checked"] for item in pin_reports),
        "stream_mismatches": stream_mismatches,
        "prompt_token_mismatches": prompt_mismatches,
        "faces": pin_reports,
    }
    provenance = {
        "commands": [
            "git diff --name-status PR_HEAD CANDIDATE_HEAD",
            "git diff --numstat PR_HEAD CANDIDATE_HEAD",
            "git ls-tree <revision> -- <path>",
            "git show CANDIDATE_HEAD:harness/pins/<face>.idfull.json",
            "read raw R279 board JSON files",
        ],
        "source_files": {
            str(BANK / "analysis.json"): md5(repo / BANK / "analysis.json"),
            str(R255_TERMINAL): md5(repo / R255_TERMINAL),
        },
    }
    (out / "object-report.json").write_text(
        json.dumps(object_report, indent=2, sort_keys=True) + "\n"
    )
    (out / "answer-key-report.json").write_text(
        json.dumps(answer_report, indent=2, sort_keys=True) + "\n"
    )
    (out / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    (out / "product-diff.json").write_text(
        json.dumps(
            {"diff": output(repo, "diff", PR_HEAD, CANDIDATE_HEAD, "--", PRODUCT_PATH)},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "status": object_report["status"],
                "product_delta": object_report["product_delta"]["status"],
                "whole_tree_changed_path_count": len(files),
                "record_or_probe_path_count": len(non_product),
                "answer_key_status": answer_report["status"],
                "stream_mismatches": stream_mismatches,
                "prompt_token_mismatches": prompt_mismatches,
                "processes_checked": answer_report["processes_checked"],
                "findings": findings,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
