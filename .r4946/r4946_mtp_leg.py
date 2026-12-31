#!/usr/bin/env python3
"""R4946 MTP speculative-leg driver (k=1/2/3 on qwen35-4b).

Protocol mirrors harness/run.py mtp_gate: the shared MTPDraft module
(the 1-centered norm form), the identity prompt (chat), the warmup
(8 tokens, unmeasured), then per measured process the 1-token prefill
leg + the 256-token full leg (decode_tok_s = 255 / (full - pre), the
gauntlet formula). A separate unmeasured capture run records the token
stream + the draft acceptance counts. One process per measured run.

argv: k out_dir
env: R4946_REPO, R4946_EXPECTED_SO_MD5, R4946_MODEL_SRC, R4946_WARMUP_ONLY
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha_stream(tokens):
    return hashlib.sha256(" ".join(map(str, tokens)).encode()).hexdigest()[:16]


def prompt_sha(ids):
    return hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()


def capture_run(lm, mtp, ids, k, lmh, mtp_prefill, mtp_target_step):
    """The mtp_generate loop (the battery protocol) with token tracking."""
    mtp.reset()
    cache = lm.make_cache()
    hidden, logits = mtp_prefill(lm, ids, cache, lmh)
    tok = int(mx.argmax(logits))
    stream = [tok]
    accepted_total = 0
    generated_total = 0
    emitted = 0
    while emitted < 256:
        mtp.reset()
        chain_tok, chain_hid = tok, hidden
        drafts = []
        for _ in range(k):
            d_logits, chain_hid = mtp.forward(chain_tok, chain_hid)
            d_tok = int(mx.argmax(d_logits))
            drafts.append(d_tok)
            generated_total += 1
            chain_tok = d_tok
        accepted = 0
        for d in drafts:
            hidden, logits = mtp_target_step(lm, lmh, d, cache)
            if int(mx.argmax(logits)) == d:
                accepted += 1
                accepted_total += 1
                stream.append(d)
            else:
                break
        new_tok = int(mx.argmax(logits))
        stream.append(new_tok)
        hidden, logits = mtp_target_step(lm, lmh, new_tok, cache)
        emitted += accepted + 1
        tok = new_tok
    return stream, accepted_total, generated_total


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r4937_mtp_leg.py K OUT_DIR")
    k = int(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    expected_md5 = os.environ.get("R4946_EXPECTED_SO_MD5", "")
    if not expected_md5:
        raise RuntimeError("R4946_EXPECTED_SO_MD5 is required")
    repo = Path(os.environ.get("R4946_REPO", str(Path.cwd()))).resolve()
    os.chdir(repo)
    sys.path.insert(0, str(repo / "harness"))
    import run as R
    from mtp_draft import (
        MTPDraft,
        load_mtp_weights,
        make_lm_head,
        mtp_generate,
        mtp_prefill,
        mtp_target_step,
    )

    so = Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"
    wheel_md5 = md5_file(so)
    if wheel_md5 != expected_md5:
        raise RuntimeError(f"wheel md5 mismatch: {wheel_md5}")
    mx.clear_cache()
    mx.set_default_device(mx.gpu)
    model, tok, model_dir = R.load_engine(os.environ["R4946_MODEL_SRC"])
    mtp_w = load_mtp_weights(str(model_dir))
    if mtp_w is None:
        raise RuntimeError("mtp_weights.pkl sidecar missing")
    lm = model.language_model
    lmh, embed = make_lm_head(lm)
    mtp = MTPDraft(mtp_w, lm.args)
    mtp.bind(embed, lmh)
    ids = R.encode(
        tok, (repo / "harness/battery/identity_prompt.txt").read_text(), chat=True
    )
    print(
        "MTP-ENV "
        + json.dumps(
            {
                "k": k,
                "model_src": os.environ["R4946_MODEL_SRC"],
                "resolved_model": str(model_dir),
                "repo_head": subprocess.check_output(
                    ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
                ).strip(),
                "wheel_so_md5": wheel_md5,
                "prompt_tokens": len(ids),
                "prompt_sha256": prompt_sha(ids),
                "device": str(mx.default_device()),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if os.environ.get("R4946_WARMUP_ONLY", "0") == "1":
        mtp_generate(lm, mtp, ids, 8, k, lmh)
        print("MTP-WARMUP-ONLY-DONE", flush=True)
        return 0
    mtp_generate(lm, mtp, ids, 8, k, lmh)  # warmup, unmeasured
    pre = mtp_generate(lm, mtp, ids, 1, k, lmh)
    full = mtp_generate(lm, mtp, ids, 256, k, lmh)
    dw = full - pre
    if dw <= 0:
        raise RuntimeError(f"non-positive decode wall: pre={pre} full={full}")
    stream, accepted, generated = capture_run(
        lm, mtp, ids, k, lmh, mtp_prefill, mtp_target_step
    )
    payload = {
        "k": k,
        "status": "ok",
        "warmup_tokens": 8,
        "pre_wall_s": pre,
        "full_wall_s": full,
        "decode_wall_s": dw,
        "decode_tok_s": 255.0 / dw,
        "stream_sha": sha_stream(stream),
        "stream_tokens": len(stream),
        "draft_accepted": accepted,
        "draft_generated": generated,
        "draft_acceptance": accepted / generated if generated else None,
        "wheel_so_md5": wheel_md5,
        "prompt_tokens": len(ids),
        "prompt_sha256": prompt_sha(ids),
        "device": str(mx.default_device()),
    }
    (out / f"mtp-k{k}.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print("MTP-LEG " + json.dumps(payload, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
