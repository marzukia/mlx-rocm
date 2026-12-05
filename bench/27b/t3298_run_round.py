"""Per-round decode body of the t3298 K=3 gate driver (size-gate split of
t3298-k2arm-gate.py, harness-permanence CI repair 12-02): the driver's nested
_t3298_run_round moved WHOLE and dedented - the 13 names it read through the
main() closure became parameters of the SAME names (read-only in the body),
so the loop body is the record decode loop verbatim.
"""

import hashlib
import json
import os
import sys
import time

import mlx.core as mx
from mlx_lm.models.cache import KVCache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from t3298_gate_helpers import (  # noqa: E402
    EOS,
    NgramFill,
    int2_argmax,
    report_census,
    report_d1pos,
    report_d3pos,
    report_margin,
    restore_gdn,
    save_gdn,
)


def run_round(
    _round,
    _is_prewarm,
    _max_tokens,
    lm,
    tok,
    qh,
    t_load,
    mode,
    mtp_on,
    tape_mode,
    head,
    head_h,
    prompt_ids,
    T3298_CHUNKED,
    T3298_CHUNK_SIZE,
    T3298_CLEAR,
):
    if mtp_on:
        mtp_cache = [KVCache()]
    cache = lm.make_cache()

    # T3298 gate: chunked prefill (1024) + per-chunk clear bounds the
    # driver-pool retention to ONE chunk's transient size-classes (the
    # wheel's GDN per-token prefill loop allocates repeated per-token
    # transients; chunk 1 warms the classes, chunks 2..n reuse them
    # instead of the driver caching 4096-token's worth). Single-forward
    # when T3298_CHUNKED=0 (plain-pp anchor comparability).
    _t3298_pre0 = time.time()
    _CH = T3298_CHUNK_SIZE
    if T3298_CHUNKED and len(prompt_ids) > _CH:
        _lg = []
        _hg = []
        for _i in range(0, len(prompt_ids), _CH):
            _ids = prompt_ids[_i : _i + _CH]
            _l, _h = lm(
                mx.array([_ids]),
                cache=cache,
                return_hidden=True,
                return_prenorm=True,
            )
            _lg.append(_l)
            _hg.append(_h)
            # eval THIS chunk now: the wheel buffers land in the buffer
            # cache only at eval, so the clear below must follow an eval.
            mx.eval(_l, _h)
            if T3298_CLEAR:
                mx.clear_cache()
        logits = mx.concatenate(_lg, axis=1)
        hidden = mx.concatenate(_hg, axis=1)
    else:
        logits, hidden = lm(
            mx.array([prompt_ids]),
            cache=cache,
            return_hidden=True,
            return_prenorm=True,
        )
    _t3298_pre1 = time.time()
    _t3298_ppt = _t3298_pre1 - _t3298_pre0
    print(
        "T3298-PREFILL chunked={} {:.3f}s pp={:.1f} t/s".format(
            "1" if T3298_CHUNKED else "0",
            _t3298_ppt,
            len(prompt_ids) / max(_t3298_ppt, 1e-6),
        ),
        flush=True,
    )
    lg = logits[0, -1]
    h = hidden[0, -1]
    draft1 = None
    draft2 = None
    draft3 = None
    prev_token = None
    out = []
    verifies = 0
    d1_acc = 0
    d2_acc = 0
    d3_acc = 0
    n_refwd = 0
    n_cdeferred = 0
    pending_c = None
    h_r = None

    # t1986 ngram-S3 probe: MTP6_NGRAM_S3=1 wires the mode-4 n-gram fill
    # (NgramFill) into the S=3 (mode 3) draft chain. Default off = the
    # canonical S=3 path runs verbatim (nfill stays None; fw1/fw2 stay True;
    # the reject trims below reduce to the fixed 1/2 constants). A fill hit
    # at draft position i skips i MTP forwards + head argmaxes; the verify
    # pass is unchanged (all emitted tokens remain target-greedy, lossless).
    ngram_s3 = mode == "3" and mtp_on and os.environ.get("MTP6_NGRAM_S3", "0") == "1"
    ng_n = int(os.environ.get("MTP6_NGRAM_N", "4"))
    nfill = NgramFill(prompt_ids, ng_n) if ngram_s3 else None
    nfill_len = 0
    n_ng = 0
    fw1 = True
    fw2 = True
    if ngram_s3:
        print(
            f"NGRAM_S3 ON n={ng_n:d}",
            flush=True,
        )

    def draft_tok(dh):
        if qh is not None and "wbf16" in qh:
            return int(mx.argmax(mx.matmul(dh, qh["wbf16"].T)[0, -1]))
        return int2_argmax(dh, qh) if qh is not None else int(mx.argmax(lm.lm_head(dh.astype(mx.bfloat16))[0, -1]))

    def hhead(x):
        # T1917 head input-feature probe (no retraining): postnorm feeds the MTP module the trunk's post-final-norm hidden (the final RMSNorm applied in-bench) instead of the pre-final-norm hidden.
        return lm.model.norm(x) if head_h == "postnorm" else x

    # MTP6_PREFILL_FILL (H4 decisive test, cloudy ruling 11-12): after the
    # trunk prefill, fill mtp_cache via the reference-class catch-up - one
    # lm.mtp forward per prompt position (h_{k-1} from the prefill
    # return_hidden, k=0 = zero h), so the MTP self-attention sees the full
    # prompt prefix + draft rows, matching the reference catch-up over
    # prompt+accepted (speculative.cpp:1669-1715). Default off = the record
    # behavior bit-exact (fresh/empty mtp_cache; bench:269) - G0 lossless
    # gate = the K2 canonical stream 64b1b6da must reproduce with the flag
    # off (verified w1_h4 G0: 64b1b6da, TPK 2.248).
    prefill_fill = mtp_on and (
        os.environ.get("MTP6_PREFILL_FILL", "0") == "1" or os.environ.get("MTP6_STREAM_FILL", "0") == "1"
    )
    stream_fill = mtp_on and os.environ.get("MTP6_STREAM_FILL", "0") == "1"
    n_fill_fwd = 0
    _fresh_sample = False
    d1pos_on = os.environ.get("MTP6_D1POS", "0") == "1"
    _d1pos = []
    # MTP6_MARGIN (R2 2901, 11-13 ruling): per-verify target top-2 logit gap,
    # band miss-margin readout (early 33-231 / late 512-1023). Requires MTP6_D1POS.
    # Default off = bit-inert (no extra host reads, no graph touch).
    margin_on = d1pos_on and os.environ.get("MTP6_MARGIN", "0") == "1"
    _dmarg = []
    # MTP6_D3POS (R3 2902, 11-13 ruling; D1POS pattern): per d3 attempt (d2 accepted)
    # record (pos, d3-accept, d3-tok, target-tok); mode-4 loop only. Default off = bit-inert.
    d3pos_on = os.environ.get("MTP6_D3POS", "0") == "1"
    _d3pos = []
    if prefill_fill:
        _tf = time.time()
        _hzero = mx.zeros(hidden.shape[-1], dtype=hidden.dtype)
        _dhfill = None
        for _k in range(len(prompt_ids)):
            _hprev = _hzero if _k == 0 else hidden[0, _k - 1]
            _embk = lm.model.embed_tokens(mx.array([[prompt_ids[_k]]]))
            _dhfill = lm.mtp(hhead(_hprev), _embk, mtp_cache)
        if os.environ.get("T3298_CENSUS_D1FIX") == "1":
            # D1 prewarm fix (CLOUDY 12-01): wait for the fill subgraph
            # AT THE FILL BOUNDARY - the deferred-drain class (the
            # 106,650-op subgraph otherwise completes at the round's
            # first decode hard sync = the d1 window of cycle i=0).
            # Eval-only: no numerics change.
            mx.eval(_dhfill)
        mx.eval()
        print(
            f"PREFILL_FILL rows={len(prompt_ids):d} in {time.time() - _tf:.2f}s (DPM AUTO, clock verbatim)",
            flush=True,
        )
        if os.environ.get("MTP6_DTYPE_PROBE", "0") == "1":
            # DTYPE-PROBE (span cost mechanism, H4 11-12): module weight dtypes
            # post-fill (the lazy MTP6_MOD_BF16 cast fires on the first lm.mtp
            # call = the first fill forward here).
            _m = lm.mtp
            _flag = getattr(type(_m), "_MTP6_BF16_CAST_DONE", "?")
            _wts = {
                "fc": _m.fc.weight.dtype,
                "q_proj": _m.layers[0].self_attn.q_proj.weight.dtype,
                "gate_proj": _m.layers[0].mlp.gate_proj.weight.dtype,
                "pre_fc_norm_hidden": _m.pre_fc_norm_hidden.weight.dtype,
            }
            print(f"DTYPE-PROBE post-fill cast_flag={_flag} { ({k: str(v) for k, v in _wts.items()}) }", flush=True)
            print(
                f"DTYPE-PROBE2 hzero={str(_hzero.dtype)} hidden00={str(hidden[0, 0].dtype)} cache_keys={str(mtp_cache[0].keys.dtype)} cache_values={str(mtp_cache[0].values.dtype)} cache_off={mtp_cache[0].size():d}",
                flush=True,
            )
    t1 = time.time()
    # t2241 step-decomposition instrumentation (worktree-local copy; record
    # bench 54ce16ac untouched): per-phase wall (perf_counter + mx.eval at
    # phase boundaries) + wall_ns stdout markers for kernel-trace correlation.
    # STEPDEC_OUT = JSON output path; STEPDEC_WARM/STEPDEC_WIN = 16/32 default.
    # Timing is only recorded for mode 3; token semantics are unchanged (the
    # added mx.eval calls sit at points where the queue is already drained by
    # the int() syncs of the record bench).
    stepdec_on = bool(os.environ.get("STEPDEC_OUT")) and mode == "3"
    ssteps = []
    # t34XX-L3e census leg (CLOUDY 12-01 WAVE-28): the per-cycle-forwards
    # census (the 1.66x CARRIER campaign). T3298_CENSUS=1 + mode 4. The
    # record path is untouched when the gate is off.
    census_on = bool(os.environ.get("T3298_CENSUS")) and mode == "4"
    c_cycs = []
    c_cyc0 = c_samp = c_d1 = c_d2 = c_d3 = c_vstart = c_vend = 0.0  # census timer scratch
    c_refills0 = c_f1 = c_f2 = 0
    c_inevent = False
    cw0 = cw1 = cw2 = cw3 = cw4 = cw5 = cw6 = cw7 = 0  # census ns stamps

    def _mk(tag, i):
        if stepdec_on:
            print(f"PHASE {time.time_ns():d} S{i:d} {tag}", flush=True)

    def _steprec(i, kind, **ph):
        rec = {"i": i, "kind": kind}
        for k, v in ph.items():
            rec[k + "_ms"] = v * 1e3
        rec["wall_ms"] = ph["wall"] * 1e3
        ssteps.append(rec)

    if T3298_CLEAR:
        mx.clear_cache()
        print(f"T3298-CLEAR-BEFORE-DECODE round={_round:d}", flush=True)
    for _ in range(_max_tokens):
        if nfill is not None:
            # Catch up the n-gram context over tokens emitted since the last
            # update (the verify-step emissions, incl. the r5 deferred
            # correction); the single-token step's t is updated at append
            # time below (before the lookups that consume it).
            for _tt in out[nfill_len:]:
                nfill.update(_tt)
            nfill_len = len(out)
        if draft1 is None:
            # Single-token step (from S_k)
            _i0 = len(out)
            _t_a = time.perf_counter() if stepdec_on else 0.0
            _mk("step_start", _i0)
            if census_on:
                c_cyc0 = time.perf_counter()
                cw0 = time.time_ns()
                c_refills0 = n_fill_fwd
                c_inevent = True
            if pending_c is not None:
                # R5: the correction is deferred; ctoken is row 0 of the next verify (already emitted at the reject). The draft chain re-anchors on the rejected row's pre-norm hidden (in the S=4 graph; zero extra target work).
                t = pending_c
                pending_c = None
                h = h_r
                h_r = None
                _fresh_sample = False
            else:
                t = int(mx.argmax(lg))
                if t == EOS:
                    break
                out.append(t)
                _fresh_sample = True
                if nfill is not None:
                    nfill.update(t)
                    nfill_len += 1
            if mtp_on:
                prev_token = t
                _mk("post_sample", _i0)
                if census_on:
                    c_samp = time.perf_counter()
                    cw1 = time.time_ns()
                fw1 = True
                fw2 = True
                # Draft token 1 (n-gram fill, else from AR state; the trunk hidden input goes through the MTP6_HEAD_H probe gate). A fill hit skips the MTP forward (fw1 = False -> the mtp_cache row accounting in the mode-3 reject trims).
                c1 = nfill.lookup(1, []) if ngram_s3 else None
                if c1 is not None:
                    n_ng += 1
                    draft1 = c1
                    fw1 = False
                else:
                    emb1 = lm.model.embed_tokens(mx.array([[t]]))
                    dh1 = lm.mtp(hhead(h), emb1, mtp_cache)
                    draft1 = draft_tok(dh1)
                _t_b = time.perf_counter() if stepdec_on else 0.0
                _mk("post_d1", _i0)
                if census_on:
                    c_f1 = 1 if (c1 is not None) else 0
                    c_d1 = time.perf_counter()
                    cw2 = time.time_ns()
                if mode in ("3", "4"):
                    # Draft token 2 (n-gram fill, else from MTP module given token1); a fill hit skips the forward (fw2 = False).
                    c2 = nfill.lookup(2, [draft1]) if ngram_s3 else None
                    if c2 is not None:
                        n_ng += 1
                        draft2 = c2
                        fw2 = False
                    else:
                        emb2 = lm.model.embed_tokens(mx.array([[draft1]]))
                        dh2 = lm.mtp(dh1, emb2, mtp_cache)
                        draft2 = draft_tok(dh2)
                _t_c = time.perf_counter() if stepdec_on else 0.0
                _mk("post_d2", _i0)
                if census_on:
                    c_f2 = 1 if (c2 is not None) else 0
                    c_d2 = time.perf_counter()
                    cw3 = time.time_ns()
                if mode == "4":
                    # Draft token 3 (from MTP module given token2; the ngram_s3 gate is mode-3-only, so this path is untouched)
                    emb3 = lm.model.embed_tokens(mx.array([[draft2]]))
                    dh3 = lm.mtp(dh2, emb3, mtp_cache)
                    draft3 = draft_tok(dh3)
                if census_on:
                    c_d3 = time.perf_counter()
                    cw4 = time.time_ns()
                # State stays S_k (no target forward)
                if stepdec_on:
                    mx.eval()
                    _t_e = time.perf_counter()
                    _steprec(
                        _i0,
                        "draft",
                        sample=_t_b - _t_a,
                        draft1=_t_c - _t_b,
                        draft2=_t_e - _t_c,
                        wall=_t_e - _t_a,
                    )
            else:
                # baseline: advance the state with t
                logits, hidden = lm(
                    mx.array([[t]]),
                    cache=cache,
                    return_hidden=True,
                    return_prenorm=True,
                )
                lg = logits[0, -1]
                h = hidden[0, -1]
        elif mode == "1":
            # Verify step (from S_k, draft D1). Two 1-token forwards.
            d = draft1
            draft1 = draft2 = draft3 = None
            verifies += 1
            logits, hidden = lm(
                mx.array([[prev_token]]),
                cache=cache,
                return_hidden=True,
                return_prenorm=True,
            )
            l0 = logits[0, -1]
            saved = save_gdn(cache)
            logits, hidden = lm(mx.array([[d]]), cache=cache, return_hidden=True, return_prenorm=True)
            l1, h1 = logits[0, -1], hidden[0, -1]
            t2 = int(mx.argmax(l0))
            if t2 == EOS:
                break
            if t2 == d:
                d1_acc += 1
                out.append(t2)
                lg, h = l1, h1
            else:
                restore_gdn(cache, saved)
                for c in cache:
                    if isinstance(c, KVCache):
                        c.trim(1)
                out.append(t2)
                logits, hidden = lm(mx.array([[t2]]), cache=cache, return_hidden=True, return_prenorm=True)
                lg, h = logits[0, -1], hidden[0, -1]
        elif mode == "2":
            # Verify step (from S_k, draft D1). BATCHED S=2.
            d = draft1
            draft1 = draft2 = draft3 = None
            verifies += 1
            saved = save_gdn(cache)
            logits, hidden = lm(
                mx.array([[prev_token, d]]),
                cache=cache,
                return_hidden=True,
                return_prenorm=True,
            )
            l0 = logits[0, 0]
            l1, h1 = logits[0, 1], hidden[0, 1]
            t2 = int(mx.argmax(l0))
            if t2 == EOS:
                break
            if t2 == d:
                d1_acc += 1
                out.append(t2)
                lg, h = l1, h1
            else:
                restore_gdn(cache, saved)
                for c in cache:
                    if isinstance(c, KVCache):
                        c.trim(2)
                out.append(t2)
                logits, hidden = lm(mx.array([[prev_token]]), cache=cache, return_hidden=True, return_prenorm=True)
                logits, hidden = lm(mx.array([[t2]]), cache=cache, return_hidden=True, return_prenorm=True)
                lg, h = logits[0, -1], hidden[0, -1]
        elif mode == "3":
            # Verify step (from S_k, drafts D1, D2). BATCHED S=3. T1917: tape arm (MTP6_TAPE in 1/hybrid/r5; MLX_ROCM_GDN_T3=1, the TMAX=3 instantiation) mirrors the mode-4 commit/reject with K=2: commit = index-select on the per-row state tape + trims (KV trim S-1-krow, mtp_cache trim K-krow); r5 = deferred correction (ctoken becomes row 0 of the next verify, the draft chain re-anchors on the rejected row's pre-norm h); hybrid/1 = ONE S=1 correction forward; MTP6_TAPE=0 = the legacy save/restore + re-forward (unchanged).
            _i0 = len(out)
            _t_a = time.perf_counter() if stepdec_on else 0.0
            _mk("vstart", _i0)
            d1, d2 = draft1, draft2
            draft1 = draft2 = draft3 = None
            verifies += 1
            saved = None  # bound for the tape-off legacy restore path only
            if tape_mode == "0":
                saved = save_gdn(cache)
            logits, hidden = lm(mx.array([[prev_token, d1, d2]]), cache=cache, return_hidden=True, return_prenorm=True)
            if stepdec_on:
                mx.eval(logits, hidden)
                _t_v = time.perf_counter()
            l0, l1, l2 = logits[0, 0], logits[0, 1], logits[0, 2]
            hb0, hb1, hb2 = hidden[0, 0], hidden[0, 1], hidden[0, 2]

            def commit(krow, prefix, saved=saved):  # B023: bind saved at def time
                # Select the per-row GDN state-tape row (the state AFTER row krow) and rebind the cache leaves to the tape slice (lazy; no copies, no sync). Same structure as the mode-4 commit; the S=3 tape rows are indices 0, 1.
                tape_avail = tape_mode in ("1", "hybrid", "r5", "slot", "slot2", "seq")
                if tape_avail:
                    try:
                        st0 = lm.model.layers[0].linear_attn.last_tape[0]
                        tape_avail = st0 is not None
                    except Exception:
                        tape_avail = False
                if tape_avail:
                    _cc = os.environ.get("MTP6_SLOT_COPY", "0")
                    _copy = tape_mode in ("slot", "slot2", "seq") and _cc in ("1", "2")
                    for i, c in enumerate(cache):
                        if hasattr(c, "cache"):
                            st, cstab = lm.model.layers[i].linear_attn.last_tape
                            # tape rows are B-squeezed: restore the B dim
                            _s1 = st[krow : krow + 1]
                            _s0 = cstab[krow : krow + 1]
                            if _copy:
                                c[1] = mx.astype(_s1, _s1.dtype)
                                c[0] = mx.astype(_s0, _s0.dtype)
                            else:
                                c[1] = _s1
                                c[0] = _s0
                    if _copy and _cc == "1":
                        mx.eval(*[c[1] for c in cache if hasattr(c, "cache")])
                    for c in cache:
                        if isinstance(c, KVCache):
                            c.trim(2 - krow)
                    return True
                else:
                    # legacy (MTP6_TAPE=0): canonical restore + trim ALL verify rows + re-forward of the accepted prefix.
                    restore_gdn(cache, saved)
                    for c in cache:
                        if isinstance(c, KVCache):
                            c.trim(3)
                    for pt in prefix:
                        lm(mx.array([[pt]]), cache=cache)
                    return False

            def reject(krow, lk, hb, ktrim, prefix, ctoken):
                nonlocal lg, h, n_refwd, pending_c, h_r, n_cdeferred
                committed = commit(krow, prefix)
                if os.environ.get("MTP6_MTPCACHE_TRIM", "1") == "1":
                    mtp_cache[0].trim(ktrim)
                if (
                    tape_mode in ("r5", "slot", "slot2", "seq")
                    and not (tape_mode == "slot" and os.environ.get("MTP6_SLOT_IMM", "0") == "1")
                    and committed
                ):
                    # R5: no S=1 correction re-forward; ctoken = row 0 of the next verify, draft re-anchors on the rejected row's h
                    pending_c = ctoken
                    h_r = hb
                    out.append(ctoken)
                    n_cdeferred += 1
                    return
                logits, hidden = lm(mx.array([[ctoken]]), cache=cache, return_hidden=True, return_prenorm=True)
                if tape_mode == "1":
                    lg, h = lk, hb
                else:
                    lg, h = logits[0, 0], hidden[0, 0]
                out.append(ctoken)
                n_refwd += 1

            # t1986: mtp_cache row accounting - n_fwd rows were pushed this step (one per real draft forward; an n-gram fill hit skips the push); a rejection keeps the accepted rows -> trim n_fwd - n_accepted. With fw1=fw2=True (ngram off) this reduces to the canonical 1 (d2 reject) / 2 (d1 reject) constants.
            n_fwd = int(fw1) + int(fw2)
            t2 = int(mx.argmax(l0))
            if d1pos_on:
                _d1pos.append((len(out), int(t2 == d1)))
                if margin_on:
                    _m1 = float(mx.max(l0))
                    _dmarg.append((len(out), int(t2 == d1), _m1 - float(mx.max(l0 - _m1))))
            if t2 == EOS:
                break
            if t2 == d1:
                d1_acc += 1
                out.append(t2)
                t3 = int(mx.argmax(l1))
                if t3 == EOS:
                    break
                if t3 == d2:
                    d2_acc += 1
                    out.append(t3)
                    # Full accept: the model's state (after row 1) is already in the leaves; no rebind, no trims.
                    lg, h = l2, hb2
                else:
                    # draft2 rejected: commit row 1 (after D1), correction token t3; mtp_cache trim = n_fwd - 1 accepted row.
                    reject(1, l1, hb1, max(0, n_fwd - int(fw1)), [prev_token, d1], t3)
            else:
                # draft1 rejected: commit row 0 (after prev_token), correction token t2; mtp_cache trim = all n_fwd rows.
                reject(0, l0, hb0, n_fwd, [prev_token], t2)
            if stream_fill:
                # Streaming catch-up (spec 874e8eff v2; reference overwrite
                # semantics): trim the remaining draft rows FIRST, then push
                # the target-pair rows in position order (prev, t2, t3).
                # fills/step = TPK by identity (cloudy correction 11-12).
                if t2 == d1:
                    mtp_cache[0].trim(2 if t3 == d2 else 1)
                if _fresh_sample:
                    # prev = the full-accept carry token (fresh sample, no
                    # ctoken): the reference re-encodes it as row 0 of this
                    # batch; its row was never pushed (single-token step has
                    # no fill) -> push it here with the carried h.
                    lm.mtp(hhead(h), lm.model.embed_tokens(mx.array([[prev_token]])), mtp_cache)
                    n_fill_fwd += 1
                    _fresh_sample = False
                lm.mtp(hhead(hb0), lm.model.embed_tokens(mx.array([[t2]])), mtp_cache)
                n_fill_fwd += 1
                if t2 == d1:
                    lm.mtp(hhead(hb1), lm.model.embed_tokens(mx.array([[t3]])), mtp_cache)
                    n_fill_fwd += 1
            if stepdec_on:
                mx.eval()
                _t_e = time.perf_counter()
                _mk("post_commit", _i0)
                _steprec(
                    _i0,
                    "verify",
                    sample=0.0,
                    draft1=0.0,
                    draft2=0.0,
                    verify=_t_v - _t_a,
                    commit=_t_e - _t_v,
                    wall=_t_e - _t_a,
                )
        else:
            # Verify step (from S_k, drafts D1, D2, D3). BATCHED S=4 (gdn_fused_step_tape: per-row state tapes). FIX#1: commit = index select on the state tape + trims (lazy cache-leaf rebind; NO save/restore, NO re-forward of accepted rows). MTP6_TAPE=0 -> savestate (canonical restore + re-forward of the accepted prefix).
            d1, d2, d3 = draft1, draft2, draft3
            draft1 = draft2 = draft3 = None
            verifies += 1
            saved = None  # bound for the tape-off legacy restore path only
            if tape_mode == "0":
                saved = save_gdn(cache)
            if census_on:
                c_vstart = time.perf_counter()
                cw5 = time.time_ns()
            logits, hidden = lm(
                mx.array([[prev_token, d1, d2, d3]]), cache=cache, return_hidden=True, return_prenorm=True
            )
            l0, l1, l2, l3 = logits[0, 0], logits[0, 1], logits[0, 2], logits[0, 3]
            # batched S=4 row pre-norm hiddens (pure tape reuses these for the next draft chain on rejected steps)
            hb0, hb1, hb2, hb3 = hidden[0, 0], hidden[0, 1], hidden[0, 2], hidden[0, 3]
            if census_on:
                mx.eval(l0, l1, l2, l3, hidden)
                c_vend = time.perf_counter()
                cw6 = time.time_ns()

            def commit(krow, prefix, saved=saved):  # B023: bind saved at def time
                # Select the per-row GDN state-tape row (the state AFTER row krow) and rebind the cache leaves to the tape slice (lazy; no copies, no sync). lengths is None in this model (advance() is a no-op), so no lengths fix-up.
                tape_avail = tape_mode in ("1", "hybrid", "r5", "slot", "slot2", "seq")
                if tape_avail:
                    try:
                        st0 = lm.model.layers[0].linear_attn.last_tape[0]
                        tape_avail = st0 is not None
                    except Exception:
                        tape_avail = False
                if tape_avail:
                    for i, c in enumerate(cache):
                        if hasattr(c, "cache"):
                            st, cstab = lm.model.layers[i].linear_attn.last_tape
                            # tape rows are B-squeezed: restore the B dim
                            # P3.2b gather fix (cloudy ruling 11-12): slice = lazy
                            # view (the mode-3 pattern, :638-639); the int-index
                            # take materialized the 2MB state row (gather_rows
                            # bimodal ~26us launch + ~505us DRAM, 48/step at T=4).
                            # Same shape ((1,) + row), zero behavior change on the
                            # S3 path (already slices), K3-path-only.
                            c[1] = st[krow : krow + 1]
                            c[0] = cstab[krow : krow + 1]
                    for c in cache:
                        if isinstance(c, KVCache):
                            c.trim(3 - krow)
                    return True
                else:
                    # savestate A/B (MTP6_TAPE=0): canonical restore + trim ALL verify rows + re-forward of the accepted prefix (the GDN restore makes the re-forward mandatory, so the kept rows must be dropped).
                    restore_gdn(cache, saved)
                    for c in cache:
                        if isinstance(c, KVCache):
                            c.trim(4)
                    for pt in prefix:
                        lm(mx.array([[pt]]), cache=cache)
                    return False

            def reject(krow, lk, hb, ktrim, prefix, ctoken):
                nonlocal lg, h, n_refwd, pending_c, h_r, n_cdeferred
                # Rejected step: commit the tape row (or canonical restore + re-forward), trim mtp_cache to the accepted prefix. r5: NO S=1 correction re-forward - ctoken becomes row 0 of the next verify and the draft chain re-anchors on the rejected row's pre-norm h (the llama.cpp/radiance structure); fallback (no tape) runs the legacy correction forward. Then choose (lg, h) for the next draft chain by mode: pure (MTP6_TAPE=1): lg = the batched row logits, h = the batched S=4 row h. hybrid: lg and h are the correction forward's own.
                committed = commit(krow, prefix)
                if os.environ.get("MTP6_MTPCACHE_TRIM", "1") == "1":
                    mtp_cache[0].trim(ktrim)
                if tape_mode in ("r5", "slot", "slot2", "seq") and committed:
                    # R5: no S=1 correction re-forward; ctoken = row 0 of the next verify, draft re-anchors on the rejected row's h
                    pending_c = ctoken
                    h_r = hb
                    out.append(ctoken)
                    n_cdeferred += 1
                    return
                logits, hidden = lm(mx.array([[ctoken]]), cache=cache, return_hidden=True, return_prenorm=True)
                if tape_mode == "1":
                    lg, h = lk, hb
                else:
                    lg, h = logits[0, 0], hidden[0, 0]
                out.append(ctoken)
                n_refwd += 1

            t2 = int(mx.argmax(l0))
            if d1pos_on:
                _d1pos.append((len(out), int(t2 == d1)))
                if margin_on:
                    _m1 = float(mx.max(l0))
                    _dmarg.append((len(out), int(t2 == d1), _m1 - float(mx.max(l0 - _m1))))
            if t2 == EOS:
                break
            if t2 == d1:
                d1_acc += 1
                out.append(t2)
                t3 = int(mx.argmax(l1))
                if t3 == EOS:
                    break
                if t3 == d2:
                    d2_acc += 1
                    out.append(t3)
                    t4 = int(mx.argmax(l2))
                    if d3pos_on:
                        _d3pos.append((len(out), int(t4 == d3), d3, t4))
                    if t4 == EOS:
                        break
                    if t4 == d3:
                        d3_acc += 1
                        out.append(t4)
                        # Full accept: model's state (after row 3) is already in the leaves; no rebind, no trims.
                        lg, h = l3, hb3
                    else:
                        # draft3 rejected: commit row 2 (after D2), then ONE S=1 forward of the correction (the accepted prefix costs zero - tape commit).
                        reject(2, l2, hb2, 1, [prev_token, d1, d2], t4)
                else:
                    # draft2 rejected: commit row 1 (after D1), forward t3.
                    reject(1, l1, hb1, 2, [prev_token, d1], t3)
            else:
                # draft1 rejected: commit row 0 (after prev_token), forward t2.
                reject(0, l0, hb0, 3, [prev_token], t2)
            if stream_fill:
                # Streaming catch-up (spec 874e8eff v2; reference overwrite
                # semantics): trim the remaining draft rows FIRST, then push
                # the target-pair rows in position order (prev, t2, t3, t4).
                # fills/step = TPK by identity (cloudy correction 11-12).
                if t2 == d1:
                    if t3 == d2:
                        mtp_cache[0].trim(3 if t4 == d3 else 2)
                    else:
                        mtp_cache[0].trim(1)
                if _fresh_sample:
                    lm.mtp(hhead(h), lm.model.embed_tokens(mx.array([[prev_token]])), mtp_cache)
                    n_fill_fwd += 1
                    _fresh_sample = False
                lm.mtp(hhead(hb0), lm.model.embed_tokens(mx.array([[t2]])), mtp_cache)
                n_fill_fwd += 1
                if t2 == d1:
                    lm.mtp(hhead(hb1), lm.model.embed_tokens(mx.array([[t3]])), mtp_cache)
                    n_fill_fwd += 1
                    if t3 == d2 and t4 == d3:
                        lm.mtp(hhead(hb2), lm.model.embed_tokens(mx.array([[t4]])), mtp_cache)
                        n_fill_fwd += 1
            if census_on and c_inevent and c_vend > 0:
                mx.eval()
                c_commit = time.perf_counter()
                cw7 = time.time_ns()
                cyc = {
                    "sample": (c_samp - c_cyc0) * 1e3,
                    "d1": (c_d1 - c_samp) * 1e3,
                    "d2": (c_d2 - c_d1) * 1e3,
                    "d3": (c_d3 - c_d2) * 1e3,
                    "gap": (c_vstart - c_d3) * 1e3,
                    "verify": (c_vend - c_vstart) * 1e3,
                    "commit": (c_commit - c_vend) * 1e3,
                }
                cyc["wall"] = sum(cyc.values())
                cyc["refills"] = n_fill_fwd - c_refills0
                cyc["f1"] = c_f1
                cyc["f2"] = c_f2
                c_cycs.append(cyc)
                c_inevent = False
                c_vend = 0.0
                print(
                    "CENSUS-CYC i={:d} sample={:.2f} d1={:.2f} d2={:.2f} d3={:.2f} gap={:.2f} verify={:.2f} commit={:.2f} wall={:.2f} f1={:d} f2={:d} refills={:d} t0={:d} t1={:d} t2={:d} t3={:d} t4={:d} t5={:d} t6={:d} t7={:d}".format(
                        len(c_cycs) - 1,
                        cyc["sample"],
                        cyc["d1"],
                        cyc["d2"],
                        cyc["d3"],
                        cyc["gap"],
                        cyc["verify"],
                        cyc["commit"],
                        cyc["wall"],
                        cyc["f1"],
                        cyc["f2"],
                        cyc["refills"],
                        cw0,
                        cw1,
                        cw2,
                        cw3,
                        cw4,
                        cw5,
                        cw6,
                        cw7,
                    ),
                    flush=True,
                )
    dt = time.time() - t1
    n = len(out)
    d1pct = 100.0 * d1_acc / verifies if verifies else 0.0
    d2pct = 100.0 * d2_acc / d1_acc if d1_acc else 0.0
    d3pct = 100.0 * d3_acc / d2_acc if d2_acc else 0.0
    tok_step = 1.0 + (d1_acc + d2_acc + d3_acc) / verifies if verifies else 0.0
    if stepdec_on:
        _payload = {
            "steps": ssteps,
            "n": n,
            "gen_s": dt,
            "verifies": verifies,
            "d1_acc": d1_acc,
            "d2_acc": d2_acc,
            "d3_acc": d3_acc,
            "n_refwd": n_refwd,
            "n_cdeferred": n_cdeferred,
            "tok_step": tok_step,
            "tok_s": n / max(dt, 1e-9),
            "alltoks_md5": hashlib.md5(" ".join(map(str, out)).encode()).hexdigest(),
        }
        with open(os.environ["STEPDEC_OUT"], "w") as f:
            json.dump(_payload, f)
        print("STEPDEC_JSON {}".format(os.environ["STEPDEC_OUT"]), flush=True)
    if ngram_s3:
        print(
            f"INFO NGRAM_S3 n={ng_n:d} NNG={n_ng:d}",
            flush=True,
        )
    if d1pos_on and _d1pos:
        report_d1pos(_d1pos)
    if margin_on and _dmarg:
        report_margin(_dmarg)
    if d3pos_on and _d3pos:
        report_d3pos(_d3pos)
    if mode in ("3", "4"):
        import mlx_lm.models.qwen3_5 as _m5

        print(
            "INFO TAPEMODE={} REFWDS={:d} CDEFERRED={:d} FILLFWD={:d} GDN_TAPE_CALLS={:d} GDN_SLOT_CALLS={:d} GDN_SLOT2_CALLS={:d} GDN_SEQ_CALLS={:d} HEAD={} HEAD_H={}".format(
                tape_mode,
                n_refwd,
                n_cdeferred,
                n_fill_fwd,
                getattr(_m5, "GDN_TAPE_CALLS", -1),
                getattr(_m5, "GDN_SLOT_CALLS", -1),
                getattr(_m5, "GDN_SLOT2_CALLS", -1),
                getattr(_m5, "GDN_SEQ_CALLS", -1),
                head,
                head_h,
            ),
            flush=True,
        )
    print(
        f"T3298-ROUND={_round:d} PREWARM={int(_is_prewarm):d} MTP={mode} LOAD={t_load:.2f} GEN={dt:.2f} TOKS={n:d} TOKS_S={n / max(dt, 1e-9):.2f} VERIFIES={verifies:d} D1ACC={d1_acc:d} D2ACC={d2_acc:d} D3ACC={d3_acc:d} D1PCT={d1pct:.1f} D2PCT={d2pct:.1f} D3PCT={d3pct:.1f} TOK_PER_STEP={tok_step:.3f}",
        flush=True,
    )
    if census_on and c_cycs:
        report_census(c_cycs, _round, _is_prewarm, verifies)
        c_cycs = []
    print("FIRST16:", " ".join(map(str, out[:16])), flush=True)
    print("FIRST20:", " ".join(map(str, out[:20])), flush=True)
    print("ALLTOKS:", " ".join(map(str, out)), flush=True)
    print("TEXT:", tok.decode(out), flush=True)
