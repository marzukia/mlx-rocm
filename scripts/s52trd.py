#!/usr/bin/env python3
# S5-2 RUN 3 STEP 1: the mmq M=1 depth-growth trace decomposition harness.
# Per-depth AR (M64 gate class / M128 depth-scaled) under the S4(1)
# SDK-injected rocprof, with per-call + per-layer wall-ns window
# instrumentation (t0 before submit, mx.eval, t1 after -- eval is
# synchronous, the S4(1) window method). c7run model glue reused
# byte-for-byte (import, not re-implementation): same GGUF/TOK/PROMPT,
# same CH=256 prefill, same greedy, same seed 42, MTP-OFF. The
# per-step wall mirrors c7run (perf_counter around argmax + forward)
# so the wall class is comparable to the record. WARMUP=100
# convention: steady = all steps for M64 (100>64), steps >=100 for
# M128 (the record's warmup-excl class).
# Bucket labels (the 410-tensor census class, per S4(1)): the in-model
# per-step gemm family = 403 lin (144 GDN proj + 64 attn proj of
# layers 0-63 + 195 mlp) + lmhead 1 + embed 1; the u64attn 4 + eh 1
# file tensors are UNUSED by the MTP-OFF vehicle (record); the small-N
# class (in_proj_a/b, N=48) is excluded from the gemm family (S4(1))
# and lands in the GDN layer-level (non-gemm) bucket.
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/home/andryo/c7flipab")
import c7run  # noqa: E402

import mlx.core as mx  # noqa: E402

TAG = sys.argv[1]
MAXTOK = int(sys.argv[2])
OUT = sys.argv[3]

WARMUP = 100
EOS = c7run.EOS

TRACING = False
LABEL = {}
WF = open(os.path.join(OUT, TAG + ".win"), "w")
WNC = [0]


def wlog(t0, t1, lab):
    WF.write("%.9f %.9f %s\n" % (t0, t1, lab))
    WF.flush()
    WNC[0] += 1


def patch_classes():
    okq = c7run.KQLinear.__call__

    def kq(self, x):
        if not TRACING:
            return okq(self, x)
        t0 = time.monotonic()
        y = okq(self, x)
        mx.eval(y)
        t1 = time.monotonic()
        wlog(t0, t1, "G|" + LABEL.get(id(self), "?"))
        return y

    c7run.KQLinear.__call__ = kq

    oke = c7run.KQEmbed.__call__

    def emb(self, idx):
        if not TRACING:
            return oke(self, idx)
        t0 = time.monotonic()
        y = oke(self, idx)
        mx.eval(y)
        t1 = time.monotonic()
        wlog(t0, t1, "E|EMBED")
        return y

    c7run.KQEmbed.__call__ = emb


def labelize(model):
    tmod = model.model
    LABEL[id(model.lm_head)] = "LMHEAD"
    LIDX = {}
    for i, layer in enumerate(tmod.layers):
        LIDX[id(layer)] = i
    # The per-layer windows must patch the class-level __call__: both layer
    # classes (qwen3_5.DecoderLayer and c7run.FullLayer64) define their OWN
    # __call__ in the class namespace, so a type-level call finds it and
    # NEVER consults the instance dict -- the instance-level
    # layer.__call__ = wc of the first session silently never fired
    # (zero L| windows in the .win file; 26240 = 64 x 410 windows).
    from mlx_lm.models.qwen3_5 import DecoderLayer as _DL
    for cls in (_DL, c7run.FullLayer64):
        oc = cls.__call__  # the class-level (Python) __call__

        def wc(self, *a, _o=oc, **kw):
            i = LIDX.get(id(self), -1)
            lab = "L|L%02d.%s" % (
                i, "GDN" if getattr(self, "is_linear", False) else "ATTN")
            if not TRACING:
                return _o(self, *a, **kw)
            t0 = time.monotonic()
            y = _o(self, *a, **kw)
            mx.eval(y)
            t1 = time.monotonic()
            wlog(t0, t1, lab)
            return y

        cls.__call__ = wc
    for i, layer in enumerate(tmod.layers):
        if getattr(layer, "is_linear", False):
            la = layer.linear_attn
            LABEL[id(la.in_proj_qkv)] = "L%02d.gdn_qkv" % i
            LABEL[id(la.in_proj_z)] = "L%02d.gdn_z" % i
            LABEL[id(la.out_proj)] = "L%02d.gdn_out" % i
        else:
            sa = layer.self_attn
            LABEL[id(sa.q_proj)] = "L%02d.attn_q" % i
            LABEL[id(sa.k_proj)] = "L%02d.attn_k" % i
            LABEL[id(sa.v_proj)] = "L%02d.attn_v" % i
            LABEL[id(sa.o_proj)] = "L%02d.attn_o" % i
        mlp = layer.mlp
        LABEL[id(mlp.gate_proj)] = "L%02d.mlp_g" % i
        LABEL[id(mlp.up_proj)] = "L%02d.mlp_u" % i
        LABEL[id(mlp.down_proj)] = "L%02d.mlp_d" % i


def main():
    global TRACING
    model_sha = hashlib.sha256(open(c7run.GGUF, "rb").read()).hexdigest()
    print("MODEL sha256=%s" % model_sha, flush=True)
    env = {k: os.environ.get(k) for k in
           ("MLX_KQFILE_MMQ_M1", "MLX_KQUANT_FILE_MR", "MLX_MMQ_J",
            "MLX_ROCM_RELEASE_SHADOW", "HIP_VISIBLE_DEVICES",
            "HCC_AMDGPU_TARGET")}
    print("ENV %s" % json.dumps(env), flush=True)
    weights = mx.load(c7run.GGUF)
    mx.eval([v for v in weights.values()])
    print("LOAD-OK n_tensors=%d" % len(weights), flush=True)

    tok_text = open(c7run.PROMPT, "r").read().replace("\n", " ")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(c7run.TOK)
    ids = tok.encode(tok_text).ids
    prompt_sha = hashlib.sha256(tok_text.encode("utf-8")).hexdigest()
    print("PROMPT bytes=%d tokens=%d sha256=%s" %
          (len(tok_text), len(ids), prompt_sha), flush=True)

    patch_classes()
    mx.random.seed(42)
    # The c7run main() build sequence, replicated exactly: the mtp_on=True
    # attempt (which allocates the MTP module, consumes RNG, and fails at
    # the first weight key) then the mtp_on=False build. Replicating the
    # failed attempt matters: the freed MTP buffers change the allocator
    # reuse pattern of the real build (the wheel's load-bearing zeros()
    # fill class, run-2 RCA) and a different build order diverges the
    # token stream from token 0 (the named md5 mismatch of the first
    # session: eb4aa060 vs 387b252b). The per-call instrumentation is
    # TRACING-off (passthrough) during prefill, so the first token must
    # match if this sequence is replicated.
    try:
        model = c7run.build(weights, mtp_on=True)
    except KeyError:
        model = c7run.build(weights, mtp_on=False)
    labelize(model)
    mx.eval([p for p in model.parameters()])
    print("BUILD-OK mtp_on=False n_layers=%d" %
          len(model.model.layers), flush=True)

    cache = model.make_cache()
    CH = 256
    logits = None
    for i in range(0, len(ids), CH):
        chunk = ids[i:i + CH]
        out = model(mx.array([chunk]), cache=cache)
        lr = out[0, -1]
        mx.eval(lr)
        logits = lr
        del out
    for c in cache:
        if hasattr(c, "to_quantized"):
            c.to_quantized(group_size=64, bits=8)
    mx.eval([c for c in cache if hasattr(c, "to_quantized")])
    print("PREFILL-OK", flush=True)

    toks = list(ids)
    step_times = []
    margins = []
    maxlogs = []
    for i in range(MAXTOK):
        lrow = logits if logits.ndim == 1 else logits[0, -1]
        mx.eval(lrow)
        ln = np.asarray(mx.astype(lrow, mx.float32))
        s0 = time.perf_counter()
        nt = int(np.argmax(ln))
        toks.append(nt)
        part = np.partition(ln, -2)
        margins.append(float(part[-1] - part[-2]))
        maxlogs.append(float(np.max(np.abs(ln))))
        if nt == EOS and i > 8:
            print("EOS at step %d" % i, flush=True)
            break
        t = mx.array([[nt]])
        TRACING = True
        t0s = time.monotonic()
        logits = model(t, cache=cache)
        mx.eval(logits)
        t1s = time.monotonic()
        TRACING = False
        wlog(t0s, t1s, "S|%d" % i)
        step_times.append(time.perf_counter() - s0)
        print("STEP %d wall=%.4f" % (i, step_times[-1]), flush=True)

    outt = toks[len(ids):]
    wall = float(sum(step_times))
    n_out = len(outt)
    st = np.array(step_times)
    st_w = st[WARMUP:] if len(st) > WARMUP else st
    m = np.array(margins)
    ml = np.array(maxlogs)
    first100 = hashlib.md5(",".join(str(t) for t in outt[:100]).encode()).hexdigest()
    full = hashlib.md5(",".join(str(t) for t in outt).encode()).hexdigest()
    print("DONE-STATS %s" % json.dumps({
        "tag": TAG, "env": env, "model_sha256": model_sha,
        "prompt_sha256": prompt_sha, "prompt_tokens": len(ids),
        "n_out": n_out, "decode_wall_s": wall,
        "tps_all": n_out / wall if wall > 0 else 0.0,
        "tps_wu_excl": (len(st_w) / float(sum(st_w))
                        if len(st_w) and sum(st_w) > 0 else 0.0),
        "ms_step_p50_all": 1000 * float(np.percentile(st, 50)),
        "ms_step_p50_wu": (1000 * float(np.percentile(st_w, 50))
                           if len(st_w) else None),
        "ms_step_p95_wu": (1000 * float(np.percentile(st_w, 95))
                           if len(st_w) else None),
        "ms_step_min": 1000 * float(st.min()),
        "ms_step_max": 1000 * float(st.max()),
        "margin_median": float(np.median(m)),
        "margin_count_lt_0.1": int(np.sum(m < 0.1)),
        "margin_count_lt_0.5": int(np.sum(m < 0.5)),
        "maxabs_logit": float(ml.max()),
        "md5_first100": first100, "md5_full": full,
        "win_count": WNC[0],
    }), flush=True)
    np.save(os.path.join(OUT, TAG + ".steppwall.npy"), st)
    with open(os.path.join(OUT, TAG + ".ids.txt"), "w") as f:
        f.write(" ".join(str(t) for t in outt))
    WF.close()
    print("TRD-DONE win_count=%d" % WNC[0], flush=True)


if __name__ == "__main__":
    main()
