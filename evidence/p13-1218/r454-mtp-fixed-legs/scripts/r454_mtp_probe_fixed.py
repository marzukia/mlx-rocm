#!/usr/bin/env python3
"""R454 G2: one qwen35-4b MTP leg per process."""

import copy
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx


def md5_file(path):
    h = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stream_sha(ids):
    return hashlib.sha256(" ".join(str(i) for i in ids).encode()).hexdigest()


def generate_record(lm, mtp, ids, n, k, lmh):
    from mtp_draft import mtp_prefill, mtp_target_step

    mtp.reset()
    cache = lm.make_cache()
    started = time.perf_counter()
    hidden, logits = mtp_prefill(lm, ids, cache, lmh)
    tok = int(mx.argmax(logits))
    prefill_token = tok
    emitted_ids = []
    accepted = 0
    evaluated = 0
    proposed = 0
    rewind_tokens = 0
    while len(emitted_ids) < n:
        mtp.reset()
        chain_tok, chain_hid = tok, hidden
        drafts = []
        for _ in range(k):
            d_logits, chain_hid = mtp.forward(chain_tok, chain_hid)
            d_tok = int(mx.argmax(d_logits))
            drafts.append(d_tok)
            chain_tok = d_tok
        proposed += len(drafts)
        accepted_ids = []
        for d in drafts:
            evaluated += 1
            predicted = int(mx.argmax(logits))
            previous_hidden, previous_logits = hidden, logits
            mx.eval([c.state for c in cache])
            cache_state = copy.deepcopy([c.state for c in cache])
            hidden, logits = mtp_target_step(lm, lmh, d, cache)
            if predicted == d:
                accepted += 1
                accepted_ids.append(d)
            else:
                for cache_item, state in zip(cache, cache_state):
                    cache_item.state = state
                rewind_tokens += 1
                hidden, logits = previous_hidden, previous_logits
                break
        new_tok = int(mx.argmax(logits))
        emitted_ids.extend(accepted_ids)
        emitted_ids.append(new_tok)
        hidden, logits = mtp_target_step(lm, lmh, new_tok, cache)
        tok = new_tok
    wall_s = time.perf_counter() - started
    return {
        "wall_s": wall_s,
        "generated_token_ids": emitted_ids,
        "prefill_token_id": prefill_token,
        "stream_sha": stream_sha(emitted_ids),
        "draft_accepted": accepted,
        "draft_evaluated": evaluated,
        "draft_proposed": proposed,
        "draft_rewind_tokens": rewind_tokens,
        "draft_acceptance": accepted / evaluated if evaluated else None,
        "emitted_count": len(emitted_ids),
        "requested_count": n,
    }


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r454_mtp_probe.py K OUT_DIR")
    k = int(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    repo = Path(os.environ.get("R454_REPO", "<REPO>")).resolve()
    os.chdir(repo)
    sys.path.insert(0, str(repo / "harness"))
    import run as R
    from mtp_draft import (
        MTPDraft,
        load_mtp_weights,
        make_lm_head,
        mtp_generate,
    )

    expected_head = "5708a0027ab31b2afe987d608d0153f8447451f5"
    expected_wheel = "7561f76800808802b65e8e639e4d7b42"
    actual_head = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    wheel = md5_file(repo / "python/mlx/lib/libmlx.so")
    if actual_head != expected_head or wheel != expected_wheel:
        raise RuntimeError(f"provenance mismatch head={actual_head} wheel={wheel}")
    model_src = os.environ["R454_MODEL"]
    model, tokenizer, model_dir = R.load_engine(model_src)
    mx.clear_cache()
    mx.set_default_device(mx.gpu)
    mtp_w = load_mtp_weights(model_dir)
    if mtp_w is None:
        raise RuntimeError("MTP sidecar missing")
    lm = model.language_model
    lmh, embed = make_lm_head(lm)
    mtp = MTPDraft(mtp_w, lm.args)
    mtp.bind(embed, lmh)
    ids = R.encode(
        tokenizer, (R.BATTERY / "identity_prompt.txt").read_text(), chat=True
    )
    anchors = json.loads(
        (repo / "harness/pins/llama-mtp-anchors-9070xt-1214.json").read_text()
    )
    anchor_row = next(
        row for row in anchors["rows"] if row.get("spec") == f"draft-mtp k={k}"
    )
    mtp_generate(lm, mtp, ids, 8, k, lmh)
    pre_records = [generate_record(lm, mtp, ids, 1, k, lmh) for _ in range(3)]
    full_records = [generate_record(lm, mtp, ids, 256, k, lmh) for _ in range(3)]
    pre_med = statistics.median(r["wall_s"] for r in pre_records)
    full_med = statistics.median(r["wall_s"] for r in full_records)
    decode_wall_s = full_med - pre_med
    lane_rate = 255.0 / decode_wall_s if decode_wall_s > 0 else None
    matched_rate = 256.0 / decode_wall_s if decode_wall_s > 0 else None
    anchor_rate = anchor_row["decode_tok_s"]
    full_streams = {r["stream_sha"] for r in full_records}
    payload = {
        "status": "ok" if decode_wall_s > 0 and len(full_streams) == 1 else "invalid",
        "face": "qwen35-4b",
        "k": k,
        "model_src": model_src,
        "resolved_model": str(model_dir),
        "repo_head": actual_head,
        "wheel_so_md5": wheel,
        "binary_source": os.environ.get("R454_BINARY_SOURCE", "R454_G2"),
        "verify_correction": "target prediction before draft step; full pre-draft cache state restored on rejection",
        "prompt_tokens": len(ids),
        "prompt_sha256": hashlib.sha256(
            " ".join(str(i) for i in ids).encode()
        ).hexdigest(),
        "generation_window": 256,
        "warmup_tokens": 8,
        "measured_reps": 3,
        "pre_records": pre_records,
        "full_records": full_records,
        "pre_median_s": pre_med,
        "full_median_s": full_med,
        "decode_wall_s": decode_wall_s,
        "decode_tok_s_lane_255": lane_rate,
        "decode_tok_s_matched_256": matched_rate,
        "anchor_decode_tok_s": anchor_rate,
        "pct_of_anchor_lane_255": (
            100.0 * lane_rate / anchor_rate if lane_rate is not None else None
        ),
        "pct_of_anchor_matched_256": (
            100.0 * matched_rate / anchor_rate if matched_rate is not None else None
        ),
        "draft_accepted": sum(r["draft_accepted"] for r in full_records),
        "draft_evaluated": sum(r["draft_evaluated"] for r in full_records),
        "draft_proposed": sum(r["draft_proposed"] for r in full_records),
        "draft_rewind_tokens": sum(r["draft_rewind_tokens"] for r in full_records),
        "draft_acceptance_aggregate": (
            (
                sum(r["draft_accepted"] for r in full_records)
                / sum(r["draft_evaluated"] for r in full_records)
            )
            if sum(r["draft_evaluated"] for r in full_records)
            else None
        ),
        "emitted_count_aggregate": sum(r["emitted_count"] for r in full_records),
        "requested_count_aggregate": sum(r["requested_count"] for r in full_records),
        "stream_stable": len(full_streams) == 1,
        "stream_digest_scope": "SHA256 of space-joined emitted token IDs, excluding the prefill token",
        "anchor_file": "harness/pins/llama-mtp-anchors-9070xt-1214.json",
        "anchor_spec": anchor_row["spec"],
        "sidecar_md5": md5_file(Path(model_dir) / "mtp_weights.pkl"),
        "model_file_bytes": sum(
            p.stat().st_size
            for p in Path(model_dir).rglob("*.safetensors")
            if p.is_file()
        ),
    }
    (out / "result.json").write_text(json.dumps(payload, indent=2) + "\n")
    for record in full_records:
        print(
            "R454_MTP_REP "
            + json.dumps(
                {
                    key: record.get(key)
                    for key in (
                        "draft_accepted",
                        "draft_evaluated",
                        "draft_proposed",
                        "draft_rewind_tokens",
                        "emitted_count",
                    )
                },
                sort_keys=True,
            ),
            flush=True,
        )
    print(
        "R454_G2_LEG "
        + json.dumps(
            {
                key: payload[key]
                for key in (
                    "k",
                    "decode_tok_s_lane_255",
                    "decode_tok_s_matched_256",
                    "pct_of_anchor_lane_255",
                    "pct_of_anchor_matched_256",
                    "draft_acceptance_aggregate",
                    "draft_rewind_tokens",
                    "stream_stable",
                    "status",
                )
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0 if payload["status"] == "ok" else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"R454_G2_ERROR {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
