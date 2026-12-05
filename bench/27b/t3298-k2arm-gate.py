#!/usr/bin/env python3
"""K=3 MTP spec-decode BENCHMARK probe (9B work model, smartphone prompt).

Extends mtp-bench5.py (K=2 arm) with a fifth mode. mtp-bench5.py is NOT K-generic (each K is a hard-coded branch:
draft-chain length, verify row count S=K+1, rejection-cascade depth, rollback trim), so the K=3 arm is a new file on
the same structure - one added mode "4" branch.

MLX_MTP=0 -> plain greedy (byte-identical path to the baseline).
MLX_MTP=1 -> spec-decode K=1, verify = two 1-token (T=1) target forwards.
MLX_MTP=2 -> spec-decode K=1, verify = ONE batched 2-token (S=2) forward.
MLX_MTP=3 -> spec-decode K=2, verify = ONE batched 3-token (S=3) forward.
MLX_MTP=4 -> spec-decode K=3, verify = ONE batched 4-token (S=4) forward.

Env-mode mapping: the MLX_MTP values live in the BENCH scripts, not the model. venv-fused2's mlx_lm (qwen3_5.py
MTP_INJECT_PATCH) only builds the 1-layer MTP drafter module (config mtp_num_hidden_layers: 1); it reads no MLX_MTP.
The spec-decode loop (draft/verify/reject) is driven here.

K=3 draft chain (MTP module runs three times, own KV cache advances by 3):
    emb1 = embed(prev_token)
    dh1  = mtp(h, emb1, mtp_cache)          # h = target pre-final-norm hidden
    draft1 = argmax(lm_head(dh1))
    emb2 = embed(draft1)
    dh2  = mtp(dh1, emb2, mtp_cache)        # feed MTP's post-norm output back
    draft2 = argmax(lm_head(dh2))
    emb3 = embed(draft2)
    dh3  = mtp(dh2, emb3, mtp_cache)
    draft3 = argmax(lm_head(dh3))
(vLLM Qwen3-Next MTP dataflow: the module's returned hidden is the hidden_states for the next draft step;
pre_fc_norm_hidden is applied on top.)

K=3 verify (from S_k, drafts D1, D2, D3): ONE batched [1,4] forward of [prev_token, D1, D2, D3]; S=4, cache advances
4.
    l0 (after prev_token), l1 (after D1), l2 (after D2), l3 (after D3)

T1917 acceptance probe (env-gated, this file):
  - mode 3 (S=3, K=2) TAPES: MTP6_TAPE in (1, hybrid, r5) routes the S=3 verify
    through gdn_fused_step_tape (the TMAX=3 instantiation; MLX_ROCM_GDN_T3=1 is
    set here - the unpatched wheel rejects T=3 in use_fallback = clean error).
    Commit = index-select on the state tape + trims (mirror of the mode-4
    commit/reject, K=2: commit row 1 after D1 / row 0 after prev_token, KV trim
    S-1-krow, mtp_cache trim K-krow, r5 deferred correction). MTP6_TAPE=0 =
    the legacy save/restore + re-forward path (unchanged).
  - MTP6_DRAFT_HEAD: int2 (default: int2 GEMV + 4-bit re-rank) | bf16 (the
    model's 4-bit QuantizedLinear lm_head direct) | bf16full (bf16 dequant of
    the 4-bit lm_head - the quantization bit-width probe, no new weights).
  - MTP6_HEAD_H: prenorm (default: the trunk pre-final-norm hidden) | postnorm
    (the trunk's final RMSNorm applied in-bench before the MTP module - the
    head input-feature probe, no retraining).
    t2 = argmax(l0)  (true greedy token after prev_token)
    if t2 == EOS: break (lossless: EOS not appended, mirror plain mode)
    if t2 == D1 (draft1 accepted):
        emit D1; t3 = argmax(l1) (true greedy token after D1)
        if t3 == EOS: break (emit D1, stop, EOS not appended)
        if t3 == D2 (draft2 accepted):
            emit D2; t4 = argmax(l2) (true greedy token after D2)
            if t4 == EOS: break (emit D2, stop, EOS not appended)
            if t4 == D3 (draft3 accepted): emit D3; state = after [prev,D1,D2,D3]
            else (draft3 rejected): emit t4; rollback S=4 (restore GDN to S_k, trim KV by 4), re-forward
            [prev_token],[D1],[D2],[t4] (S=1 each)
        else (draft2 rejected): emit t3; rollback S=4 (restore GDN to S_k, trim KV by 4), re-forward
        [prev_token],[D1],[t3] (S=1 each)
    else (draft1 rejected): emit t2; rollback S=4 (restore GDN to S_k, trim KV by 4), re-forward [prev_token],[t2]
    (S=1 each)
S=4 = T=4 <= 8 -> recurrent GDN kernel path (no C++ change); QMV M=4 has no fused M=4 specialization (the K=2 arm used
the QMV M=3 path) - expect a generic fallback for the verify step; the full-run numbers show the cost.

GDN state: save/restore exactly like mtp-bench3.py (functional-new-arrays, zero-copy save valid). For MLX_MTP=4 the
save point is BEFORE the batched 4-token forward. The MTP module's own KV cache is NOT rolled back on rejection (same
protocol as the K=2 arm; mtp-bench3-side.py is the full-state-restore K=1 variant).

Prints: TOKS, TOKS_S, verifies, D1ACC/D2ACC/D3ACC, D1PCT/D2PCT/D3PCT, TOK_PER_STEP, FIRST16, FIRST20, ALLTOKS, TEXT.
TOK_PER_STEP = 1 + (D1ACC+D2ACC+D3ACC)/VERIFIES (the K=2 arm's printed formula omitted the D2 term; corrected here).
"""

import os
import sys

import mlx.core as mx

# Size-gate split (12-02): helpers and the per-round body live in the sibling
# modules next to this driver; runpy.run_path gives us no package, so the
# driver puts its own directory on sys.path and imports them plainly.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from t3298_gate_helpers import MAX_TOKENS, PROMPT, _load_phase  # noqa: E402
from t3298_run_round import run_round  # noqa: E402


def main():
    mode = os.environ.get("MLX_MTP", "0")
    assert mode in ("0", "1", "2", "3", "4"), mode
    mtp_on = mode in ("1", "2", "3", "4")
    tape_mode = "0"
    if mode in ("3", "4"):
        # T1917: the mode-3 (S=3, K=2) tape arm mirrors the mode-4 tape setup; MLX_ROCM_GDN_T3=1 enables the
        # TMAX=3 instantiation (new wheel; the unpatched wheel's T=3 is rejected in use_fallback = clean
        # error, no OOB).
        tape_mode = os.environ.get("MTP6_TAPE", "1")
        assert tape_mode in ("0", "1", "hybrid", "r5", "slot", "slot2", "seq"), tape_mode
        if tape_mode in ("1", "hybrid", "r5", "slot", "slot2", "seq"):
            if tape_mode == "slot":
                # SLOT (Phase B): slot op snapshots commit rows; tape env OFF
                # so the model dispatch (SLOT branch first) selects gdn_fused_step_slot.
                os.environ["MLX_ROCM_GDN_SLOT"] = "1"
                os.environ["MLX_ROCM_GDN_TAPE"] = "0"
            elif tape_mode == "slot2":
                # SLOT2 (R1b, the fused sequential slot design): the slot2 op
                # (NON-UNROLLED slot2 kernel: ONE per-row phase for all M
                # rows; the per-row re-execution of the unrolled 4x phase
                # copies is amortized into one pass; the weight loads are
                # loop-invariant and hoisted by LICM; the conv_state_new
                # output feeds the model conv-state cache update - the
                # python-side concatenate + take_along_axis is not
                # dispatched: launch integration, -2 ops per GDN layer per
                # verify); tape env OFF so the model dispatch (SLOT2 branch
                # first) selects gdn_fused_step_slot2.
                os.environ["MLX_ROCM_GDN_SLOT2"] = "1"
                os.environ["MLX_ROCM_GDN_TAPE"] = "0"
            elif tape_mode == "seq":
                # SEQ (Phase 2, the sequential GDN kernel - the llama.cpp GDN
                # design port): the seq op (the slot contract + the
                # conv_state_new launch integration) on the COLUMN-PARALLEL
                # sequential kernel pair (2 launches per GDN layer per step;
                # the attn intermediate is op-internal); tape/slot/slot2
                # envs OFF so the model dispatch (SEQ branch first) selects
                # gdn_fused_step_seq.
                os.environ["MLX_ROCM_GDN_SEQ"] = "1"
                os.environ["MLX_ROCM_GDN_TAPE"] = "0"
            else:
                os.environ["MLX_ROCM_GDN_TAPE"] = "1"
            os.environ["MLX_ROCM_GDN_T3"] = "1"
        os.environ["MLX_ROCM_GDN_FUSE"] = "1"
    # T1917 head probe env gates (all no-retraining; model weights unchanged):
    # MTP6_DRAFT_HEAD: int2 (default) | bf16 (model 4-bit QuantizedLinear direct) | bf16full (bf16 dequant of the
    # 4-bit lm_head; bit-width probe).
    # MTP6_HEAD_H: prenorm (default) | postnorm (trunk final RMSNorm in-bench; input-feature probe).
    head = os.environ.get("MTP6_DRAFT_HEAD", "int2")
    assert head in ("int2", "int2w", "bf16", "bf16full"), head
    head_h = os.environ.get("MTP6_HEAD_H", "prenorm")
    assert head_h in ("prenorm", "postnorm"), head_h
    model, tok, lm, qh, t_load = _load_phase(mode, mtp_on, head, head_h)
    prompt_ids = tok.encode(PROMPT, add_special_tokens=False)
    # t3298 gate protocol: T3298_PREWARM=1 adds an unmeasured pass 0 (the
    # full real flow - prefill + MTP fill + 8 K=3 draft/verify decode
    # steps) before the measured rounds; T3298_ROUNDS=N measured passes
    # 1..N; T3298_CLEAR_BEFORE_DECODE=1 clears (the wheel clear_cache now
    # trims the driver memory pools; MLX_ROCM_NO_TRIM_ON_CLEAR=1 A/Bs the
    # legacy freelist-only clear) both before each round's prefill and
    # before each round's decode loop.
    T3298_ROUNDS = int(os.environ.get("T3298_ROUNDS", "1"))
    T3298_PREWARM = os.environ.get("T3298_PREWARM", "0") == "1"
    T3298_CLEAR = os.environ.get("T3298_CLEAR_BEFORE_DECODE", "0") == "1"
    T3298_CHUNKED = os.environ.get("T3298_CHUNKED", "1") == "1"
    T3298_CHUNK_SIZE = int(os.environ.get("T3298_CHUNK_SIZE", "512"))
    _total_rounds = T3298_ROUNDS + (1 if T3298_PREWARM else 0)

    for _round in range(_total_rounds):
        _is_prewarm = T3298_PREWARM and _round == 0
        _max_tokens = 8 if _is_prewarm else MAX_TOKENS
        if T3298_CLEAR:
            mx.clear_cache()
        if _is_prewarm:
            print("T3298-PREWARM-START", flush=True)
        run_round(
            _round,
            _is_prewarm,
            _max_tokens,
            lm=lm,
            tok=tok,
            qh=qh,
            t_load=t_load,
            mode=mode,
            mtp_on=mtp_on,
            tape_mode=tape_mode,
            head=head,
            head_h=head_h,
            prompt_ids=prompt_ids,
            T3298_CHUNKED=T3298_CHUNKED,
            T3298_CHUNK_SIZE=T3298_CHUNK_SIZE,
            T3298_CLEAR=T3298_CLEAR,
        )
        if _is_prewarm:
            import gc

            gc.collect()
            mx.clear_cache()
            print("T3298-PREWARM-DONE", flush=True)


if __name__ == "__main__":
    main()
