"""Helper module for the t3298 K=3 gate driver (t3298-k2arm-gate.py).

Size-gate split of the driver (harness-permanence CI repair, 12-02): the
protocol constants, the n-gram fill class, the GDN save/restore tape-protocol
helpers, the int2 draft-head helpers and the cached load phase moved out
WHOLE (bodies byte-verbatim; lint fixes only). Both siblings sit next to the
driver and are imported plainly (the driver puts this directory on sys.path).
Env contract unchanged: the constants below are read at import time, exactly
as in the pre-split file.
"""

import os
import time

import mlx.core as mx
from mlx_lm import load

MODELS = os.environ.get("MODELS", "/models")

MODEL = os.environ.get("MTP_MODEL", f"{MODELS}/qwen3-9b-mlx")
# t1996: MTP6_PROMPT env override (default = the canonical smartphone prompt, verbatim).
# The t1436 llama.cpp anchor protocol used the 1-token prompt "Hello" on a diverse
# non-degenerate trajectory (2.15/3 acceptance, no loop); matching it is the most
# comparable non-degenerate trajectory for the S=3 re-measurement.
PROMPT = os.environ.get(
    "MTP6_PROMPT",
    "Explain in great detail how a modern smartphone works, from the hardware components to the "
    "operating system, covering every subsystem. Be exhaustive.",
)
MAX_TOKENS = int(os.environ.get("MTP_MAX_TOKENS", "1024"))
EOS = 248044


class NgramFill:
    """Zero-cost n-gram continuation fill (MTP6_NGRAM_S3, mode 3 S=3 arm; the
    same class as the mode-4 NgramFill in mtp-bench6-dg.py). Mirrors
    common_ngram_map_draft semantics (llama.cpp ngram-map.cpp:222-400):
    key = trailing (n-1) confirmed context tokens + candidate prefix (the
    'sampled' role); the adopted draft = the most frequent token FOLLOWING
    the key in the context (min_hits = 1, llama.cpp:333). On a hit NO draft
    forward runs; the MTP module KV cache (mtp_cache) then lags by the
    skipped rows (stale-attention approximation, same class as the known
    un-trimmed mtp_cache divergence). Context = prompt +
    confirmed generated tokens (candidates never enter the context)."""

    def __init__(self, ctx, n):
        self.n = n
        self.seq = list(ctx)
        self.m = {}
        for i in range(len(self.seq) - self.n):
            self._add(i)

    def _add(self, i):
        key = tuple(self.seq[i : i + self.n])
        v = self.m.get(key)
        if v is None:
            self.m[key] = {self.seq[i + self.n]: 1}
        else:
            v[self.seq[i + self.n]] = v.get(self.seq[i + self.n], 0) + 1

    def update(self, t):
        self.seq.append(t)
        if len(self.seq) >= self.n + 1:
            self._add(len(self.seq) - self.n - 1)

    def lookup(self, i, cands):
        # i = 1-based draft position; cands = [c1..c_{i-1}]
        if len(self.seq) < self.n:
            return None
        pat = self.seq[-(self.n - i + 1) :] + list(cands)
        v = self.m.get(tuple(pat))
        if not v:
            return None
        # most frequent continuation; deterministic tie-break = smallest id
        return min(v.items(), key=lambda kv: (-kv[1], kv[0]))[0]


def save_gdn(cache):
    return [(i, c[0], c[1], c.lengths) for i, c in enumerate(cache) if hasattr(c, "cache")]


def restore_gdn(cache, saved):
    for i, conv, ssm, lengths in saved:
        cache[i][0] = conv
        cache[i][1] = ssm
        cache[i].lengths = lengths


def quantize_int2(w, chunk=8192):
    """Int2 g128-group asymmetric quantization of the bf16 lm_head weights
    (quarter-split 2-bit packing, radiance port): per 128-group, s =
    max((hi-lo)/3, 1e-8), z = clamp(round(-lo/s), 0, 3), q =
    clamp(round(w/s + z), 0, 3); byte j holds v0..v3 for x indices j,
    j+Q, j+2Q, j+3Q (Q = K/4). Returns (packed u8 [N, K/4], scale f32
    [N, K/128] = s, zs f32 [N, K/128] = z*s)."""
    N, K = w.shape
    NG, Q = K // 128, K // 4
    packed = mx.zeros((N, Q), dtype=mx.int32)
    scale = mx.zeros((N, NG), dtype=mx.float32)
    zs = mx.zeros((N, NG), dtype=mx.float32)
    for i in range(0, N, chunk):
        j = min(i + chunk, N)
        wf = w[i:j].astype(mx.float32).reshape(j - i, NG, 128)
        lo = wf.min(axis=2)
        hi = wf.max(axis=2)
        s = mx.maximum((hi - lo) / 3.0, 1e-8)
        z = mx.minimum(mx.maximum(mx.round(-lo / s), 0.0), 3.0)
        q = (
            mx.minimum(
                mx.maximum(mx.round(wf / s[..., None] + z[..., None]), 0.0),
                3.0,
            )
            .astype(mx.int32)
            .reshape(j - i, K)
        )
        packed[i:j] = q[:, :Q] | (q[:, Q : 2 * Q] << 2) | (q[:, 2 * Q : 3 * Q] << 4) | (q[:, 3 * Q :] << 6)
        scale[i:j] = s
        zs[i:j] = z * s
    return packed.astype(mx.uint8), scale, zs


def int2_argmax(x, qh):
    """Int2 draft head: int2 g128-asym dequant GEMV (mx.fast.lm_head_int2)
    + exact bf16 re-rank of the global top-32 candidates (in-kernel per-64-column
    top-8 emission). Returns the argmax token id."""
    x = x.reshape(1, -1)
    K = x.shape[1]
    NG = K // 128
    xf = x.reshape(NG, 128).astype(mx.float32)
    sx = mx.sum(xf, axis=1)
    _op = mx.fast.lm_head_int2_wide if os.environ.get("MTP6_DRAFT_HEAD", "bf16") == "int2w" else mx.fast.lm_head_int2
    logits, cval, ccol = _op(x, qh["packed"], qh["scale"], qh["zs"], sx)
    perm = mx.argsort(cval.reshape(-1))
    idx = mx.take(ccol.reshape(-1), perm[-32:])
    if "w" in qh:
        cols = mx.take(qh["w"], idx, 0)
    else:
        # Re-dequantize exactly the 32 candidate rows (bit-exact vs the target's 4-bit head; avoids keeping a
        # 2 GB bf16 copy).
        cols = mx.dequantize(
            mx.take(qh["wq"], idx, 0),
            mx.take(qh["s4"], idx, 0),
            mx.take(qh["b4"], idx, 0),
            group_size=qh["gs"],
            bits=qh["bits"],
        )
    exact = mx.sum(x.astype(mx.float32) * cols.astype(mx.float32), axis=1)
    return int(mx.take(idx, mx.argmax(exact)))


_LOAD_CACHE = {}


def _load_phase(mode, mtp_on, head, head_h):
    """Load + MTP module + draft-head build, module-level cache (same-process
    cert harness, cloudy order 2026-11-13): one model load shared across the
    AR + MTP phases = one allocator/pool state. Standalone behavior unchanged
    (fresh process = empty cache; the record path is bf16 head, where the
    head-gated qh build is inert). mtp_cache is NOT cached: per-run state,
    created in main()."""
    key = (
        MODEL,
        head,
        head_h,
        os.environ.get("CH_MTP_4BIT", "0"),
        os.environ.get("MTP_Q4K", "0"),
        os.environ.get("MTP_Q4K_GGUF", ""),
        os.environ.get("MTP4_SIDECAR", ""),
    )
    if key in _LOAD_CACHE:
        model, tok, lm, qh, t_load = _LOAD_CACHE[key]
        if mtp_on:
            assert lm.mtp is not None, "no mtp module (cache reuse)"
        return model, tok, lm, qh, t_load
    t0 = time.time()
    mx.clear_cache()  # guard 2 (cloudy 11-10): known-good pattern, clear before load
    model, tok = load(MODEL)
    t_load = time.time() - t0
    lm = model.language_model
    mx.eval(model.parameters())
    if mtp_on:
        assert lm.mtp is not None, "no mtp module (config.mtp_num_hidden_layers?)"
        if os.environ.get("MTP_Q4K", "0") == "1" and os.environ.get("CH_MTP_4BIT", "0") == "1":
            # MTP_Q4K arm (2811-11-11, 2810): reference-numeric dequant MTP
            # module. F32-layout module (plain Linear); norms from the gguf
            # f32 (bit-exact vs the reference dump, G1-verified); 8 weight
            # matrices = gguf Q4_K/Q6_K/Q8_0 bit-exact dequant (bf16).
            # No 4-bit sidecar; skips the 4-bit arm below.
            import mtpq4k_dequant as _q4k

            _gguf = os.environ.get(
                "MTP_Q4K_GGUF", ""
            )  # required for the gguf dequant arm (no box-path default in the repo)
            if not _gguf:
                raise SystemExit("MTP_Q4K_GGUF unset - the gguf dequant arm needs the explicit path")
            _side = os.environ.get("MTP4_SIDECAR_F32") or os.path.join(MODEL, "model-mtp.safetensors")
            _tq = time.time()
            lm.mtp = _q4k.build_q4k_module(lm.args, 1, _gguf, _side)
            mx.eval(lm.mtp.parameters())
            print(f"MTPQ4K_ARM {os.path.basename(_gguf)} {time.time() - _tq:.1f}s", flush=True)
        elif os.environ.get("CH_MTP_4BIT", "0") == "1":
            # 4-bit MTP module arm: rebuild the quant module, load the 4-bit
            # sidecar (bench3-side pattern; file NOT renamed, path overridable.
            # CH_MTP_4BIT, not MTP_4BIT - that one is read by the wheel at
            # model-init, before load(), which would mismatch the globbed
            # bf16 sidecar).
            import safetensors.numpy as _sfn
            from mlx_lm.models.qwen3_5 import MTPModule

            _side = os.environ.get("MTP4_SIDECAR") or os.path.join(MODEL, "model-mtp-4bit.safetensors")
            assert os.path.exists(_side), _side
            lm.mtp = MTPModule(lm.args, 1, quant=True)

            def _setp(mod, path, val):
                cur = mod
                for p in path.split(".")[:-1]:
                    cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
                setattr(cur, path.split(".")[-1], val)

            for _k, _v in _sfn.load_file(_side).items():
                if not _k.startswith("mtp."):
                    continue
                _kk = _k[4:]
                if _kk.endswith(".qweight"):
                    _base = _kk[: -len(".qweight")] + ".weight"
                elif _kk.endswith(".bias"):
                    _base = _kk[: -len(".bias")] + ".biases"
                else:
                    _base = _kk
                _setp(lm.mtp, _base, mx.array(_v))
            mx.eval(lm.mtp.parameters())
            print(f"MTP4_ARM {os.path.basename(_side)}", flush=True)
    qh = None
    if head in ("int2", "int2w", "bf16full"):
        # T1917: the draft-head probe arms (MTP6_DRAFT_HEAD) are available to mode 3 (S=3, K=2) as well as
        # mode 4 (S=4, K=3); int2 build (FIX#2, int2 g128-asymmetric draft head, MTP6_DRAFT_HEAD=bf16 to A/B
        # the model 4-bit head) and bf16full (bf16 dequant, no new weights). int2w = the vectorized int2
        # kernel (base opt-in, same qh build, wide op).
        if head in ("int2", "int2w") and hasattr(mx.fast, "lm_head_int2_wide" if head == "int2w" else "lm_head_int2"):
            tq0 = time.time()
            _h = lm.lm_head
            if type(_h).__name__ == "QuantizedLinear":
                w_bf16 = mx.dequantize(_h.weight, _h.scales, _h.biases, group_size=_h.group_size, bits=_h.bits)
            else:
                w_bf16 = _h.weight
            packed, scale, zs = quantize_int2(w_bf16)
            mx.eval(packed, scale, zs)
            n_rows, n_cols = w_bf16.shape
            if type(_h).__name__ == "QuantizedLinear":
                # 16 GB card: do NOT keep the 2 GB bf16 copy; re-rank by re-dequantizing the 32 candidate rows.
                del w_bf16
                mx.clear_cache()
                qh = {
                    "packed": packed,
                    "scale": scale,
                    "zs": zs,
                    "wq": _h.weight,
                    "s4": _h.scales,
                    "b4": _h.biases,
                    "bits": _h.bits,
                    "gs": _h.group_size,
                }
            else:
                qh = {"packed": packed, "scale": scale, "zs": zs, "w": w_bf16}
            print(
                f"INT2_BUILD {time.time() - tq0:.1f}s N={n_rows:d} K={n_cols:d} "
                f"(packed {packed.nbytes / (1024 * 1024):d} MB)",
                flush=True,
            )
        elif head == "bf16full":
            # T1917 bit-width probe arm: the full-precision (bf16 dequant) draft head; NO new weights
            # (dequant of the model's 4-bit lm_head), no retraining.
            tq0 = time.time()
            _h = lm.lm_head
            if type(_h).__name__ == "QuantizedLinear":
                w_bf16 = mx.dequantize(_h.weight, _h.scales, _h.biases, group_size=_h.group_size, bits=_h.bits)
            else:
                w_bf16 = _h.weight
            qh = {"wbf16": w_bf16}
            mx.eval(qh["wbf16"])
            print(
                f"BF16FULL_BUILD {time.time() - tq0:.1f}s N={w_bf16.shape[0]:d} K={w_bf16.shape[1]:d} "
                f"({w_bf16.nbytes / (1024 * 1024):d} MB)",
                flush=True,
            )
        # head == "bf16": qh stays None; draft_tok uses the model's (4-bit quantized) lm_head directly.

    _LOAD_CACHE[key] = (model, tok, lm, qh, t_load)
    return model, tok, lm, qh, t_load


def report_d1pos(_d1pos):
    """D1POS band read (MTP6_D1POS record print)."""
    _mid = len(_d1pos) // 2
    _h1 = sum(m for _, m in _d1pos[:_mid]) / max(_mid, 1)
    _h2 = sum(m for _, m in _d1pos[_mid:]) / max(len(_d1pos) - _mid, 1)
    _all = sum(m for _, m in _d1pos) / len(_d1pos)
    print(
        f"D1POS n={len(_d1pos):d} ALL={_all:.4f} FIRSTHALF={_h1:.4f} SECONDHALF={_h2:.4f} POS0={_d1pos[0][0]:d}",
        flush=True,
    )


def report_margin(_dmarg):
    """MARGIN band read (MTP6_MARGIN record print); _band stays nested."""
    # R2 2901 read: early-miss margin class (high-margin deterministic ->
    # row-content/mechanics; moderate -> module context-length sensitivity).
    _alls = sorted(v for _, _, v in _dmarg)
    _med = _alls[len(_alls) // 2]

    def _band(p0, p1):
        mm = sorted(v for p, h, v in _dmarg if p0 <= p < p1 and not h)
        if not mm:
            return "n=0"

        def q(f):
            return mm[min(len(mm) - 1, int(len(mm) * f))]

        frac = sum(1 for v in mm if v > _med) / len(mm)
        return f"n={len(mm):d} p25={q(0.25):.3f} p50={q(0.5):.3f} p75={q(0.75):.3f} frac>med={frac:.2f}"

    print(
        f"MARGIN n={len(_dmarg):d} MED={_med:.3f} EARLY[{_band(33, 231)}] LATE[{_band(512, 1024)}]",
        flush=True,
    )


def report_d3pos(_d3pos):
    """D3POS band + miss-pair read (MTP6_D3POS record print)."""
    # R3 2902 read: late-band D3c (pre-registered bands >= 0.65 / < 0.60)
    # + the d3-miss (d3-tok, target-tok) pair class (top-10).
    _mid = len(_d3pos) // 2
    _h1 = sum(m for _, m, _, _ in _d3pos[:_mid]) / max(_mid, 1)
    _h2 = sum(m for _, m, _, _ in _d3pos[_mid:]) / max(len(_d3pos) - _mid, 1)
    _all = sum(m for _, m, _, _ in _d3pos) / len(_d3pos)
    _cnt = {}
    for _, h, a, b in _d3pos:
        if not h:
            _cnt[(a, b)] = _cnt.get((a, b), 0) + 1
    _top = sorted(_cnt.items(), key=lambda x: (-x[1], x[0]))[:10]
    print(
        "D3POS n={:d} ALL={:.4f} FIRSTHALF={:.4f} SECONDHALF={:.4f} MISSn={:d} TOP10={}".format(
            len(_d3pos),
            _all,
            _h1,
            _h2,
            sum(_cnt.values()),
            ",".join(f"({a:d},{b:d})x{c:d}" for (a, b), c in _top),
        ),
        flush=True,
    )


def report_census(c_cycs, _round, _is_prewarm, verifies):
    """CENSUS-TABLE per-phase summary (T3298_CENSUS record print)."""
    import statistics as _st

    _phs = ["sample", "d1", "d2", "d3", "gap", "verify", "commit", "wall"]
    _tot = sum(c["wall"] for c in c_cycs) or 1.0
    _line = f"CENSUS-TABLE round={_round:d} prewarm={int(_is_prewarm):d} cycles={len(c_cycs):d} verifies={verifies:d}"
    for _ph in _phs:
        _vals = sorted(c[_ph] for c in c_cycs)
        _line += (
            f" {_ph}[mean={sum(_vals) / len(_vals):.2f} med={_st.median(_vals):.2f} "
            f"max={_vals[-1]:.2f} pct={100.0 * sum(_vals) / _tot:.1f}]"
        )
    _line += " f1hit={:.1f} f2hit={:.1f} refills_mean={:.2f}".format(
        100.0 * sum(c["f1"] for c in c_cycs) / len(c_cycs),
        100.0 * sum(c["f2"] for c in c_cycs) / len(c_cycs),
        sum(c["refills"] for c in c_cycs) / len(c_cycs),
    )
    print(_line, flush=True)
    c_cycs = []
