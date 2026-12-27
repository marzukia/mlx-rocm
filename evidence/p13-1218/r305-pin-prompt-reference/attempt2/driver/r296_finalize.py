#!/usr/bin/env python3
"""Finalize the R296 leg-2 reference run without timing or percentage claims."""

import hashlib
import json
import sys
from pathlib import Path

from bank_scrub import scrub_bank


def md5(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r296_finalize.py OUT RUN_RC")
    out = Path(sys.argv[1])
    run_rc = int(sys.argv[2])
    result = (
        json.loads((out / "result.json").read_text())
        if (out / "result.json").exists()
        else {}
    )
    session = (
        (out / "session.log").read_text(errors="replace")
        if (out / "session.log").exists()
        else ""
    )
    complete = (
        run_rc == 0
        and result.get("status") == "COMPLETE"
        and result.get("prompt_tokens") == 996
        and len(result.get("generated_token_ids") or []) == 512
        and bool(result.get("model_file_md5"))
        and bool(result.get("source_model_file_md5"))
        and bool(result.get("server_md5"))
        and bool(result.get("build_id"))
        and result.get("prompt_sha256") == "13dfa6fb98fc7b0ad82f75144496ffe35a486887e3dec82fd2cf6f1b28857d3f"
    )
    status = "COMPLETE" if complete else "INSTRUMENT_FINDING"
    analysis = {
        "status": status,
        "run_rc": run_rc,
        "result": result,
        "anchor_math": "not_computed",
        "timing_claim": "none",
    }
    (out / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    provenance = {
        key: result.get(key)
        for key in (
            "model_src",
            "model_file",
            "model_file_md5",
            "source_model_file",
            "source_model_file_md5",
            "format_conversion",
            "server",
            "server_md5",
            "build_id",
            "prompt_tokens",
            "prompt_sha256",
            "prompt_digest16",
            "chat_form",
            "processed_prompt_tokens",
            "tokens_evaluated",
            "n_predict",
        )
    }
    provenance["run_rc"] = run_rc
    (out / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R305 attempt 2 reference-engine generation",
        "",
        f"STATUS={status}; run_rc={run_rc}; timing_claim=none; anchor_math=not_computed.",
        f"PROVENANCE model_file_md5={result.get('model_file_md5')}; source_model_file_md5={result.get('source_model_file_md5')}; server_md5={result.get('server_md5')}; build_id={result.get('build_id')}; prompt_tokens={result.get('prompt_tokens')}; prompt_sha256={result.get('prompt_sha256')}; processed_prompt_tokens={result.get('processed_prompt_tokens')}; tokens_evaluated={result.get('tokens_evaluated')}; n_predict={result.get('n_predict')}.",
        f"GENERATION first8={(result.get('generated_token_ids') or [])[:8]}; generated_count={len(result.get('generated_token_ids') or [])}; decoded_prefix={result.get('generated_prefix')}.",
    ]
    (out / "terminal.md").write_text("\n".join(lines) + "\n")
    scrub = scrub_bank(out)
    with (out / "terminal.md").open("a") as handle:
        handle.write(
            f"TREE_SCOPE occurrences={scrub['tree_scope']['occurrences']}; files={scrub['tree_scope']['files']}; scrubbed_files={len(scrub['changes'])}.\n"
        )
    manifest_files = sorted(
        path
        for path in out.rglob("*")
        if path.is_file()
        and path.name
        not in {"MANIFEST.md", "MD5SUMS", "FILE-COUNT.txt", "finalize.log"}
    )
    (out / "MANIFEST.md").write_text(
        "# R305 attempt 2 bank\n\nReference generation and provenance records are preserved.\n\n"
        + "\n".join(f"- {path.relative_to(out).as_posix()}" for path in manifest_files)
        + "\n"
    )
    checksum_files = sorted(
        path
        for path in out.rglob("*")
        if path.is_file()
        and path.name not in {"MD5SUMS", "FILE-COUNT.txt", "finalize.log"}
    )
    (out / "MD5SUMS").write_text(
        "".join(
            f"{md5(path)}  {path.relative_to(out).as_posix()}\n"
            for path in checksum_files
        )
    )
    (out / "FILE-COUNT.txt").write_text(
        f"tracked_files={len(checksum_files) + 3}\n"
        f"md5_verified_files={len(checksum_files)}\n"
        f"manifest_listed_files={len(manifest_files)}\n"
        "excluded_files=MD5SUMS,FILE-COUNT.txt,finalize.log\n"
    )
    print(json.dumps({"status": status, "run_rc": run_rc}, sort_keys=True))
    return 0 if complete else 2


if __name__ == "__main__":
    sys.exit(main())
