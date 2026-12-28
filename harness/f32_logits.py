"""f32 final-projection wrapper (parity fix, op order 12-08; 12-09 rewrite).

The engine stores the lm_head GEMM output in the model dtype (bf16/fp16 for
the gauntlet models). At phi4-class logit magnitudes (~40), bf16 ulp =
0.25 nats - coarser than typical greedy-decode gaps, so argmax flips
against f32-surface engines (llama.cpp). This wrapper runs ONLY the final
projection in f32: weights keep their quant class (4-bit stays 4-bit),
one cached f32 copy of the vocab table per model instance, f32 logits out.

12-09 rewrite (gauntlet-1209 findings): the first cut captured `tied` from
the FIRST model of a class into a closure and assumed the inner attribute
name - a stale tied=True leaked to later non-tied models of the same class
(mistral/llama31 garbage: lm_head ran as the embed table) and the assumed
inner name crashed language_model-style wrapper classes (gemma4). Now:
per-instance state (WeakKeyDictionary - freed models release their f32
table), the LM module is found by descending explicit `language_model`
wrapper classes, extra kwargs (input_embeddings, per_layer_inputs) forward.

Cost: +vocab*hidden*4 bytes VRAM per model instance (phi4 ~2.4GB), decode
+~5-8% on the 4-bit models (lm_head is the largest per-step GEMM).

Last-position-only logits option (the cloudy 01:17Z authorisation, the
round-15 branch-1 fix, the work-reduction class): the downstream consumer
(the library's generate_step, `logits = logits[:, -1, :]`) uses only the
last position at the prefill shape. With the env flag
MLX_ROCM_LAST_POS_LOGITS=1 (default off = the flag-absent control), a
prefill call (n > 1 positions) projects ONLY the last row and returns
(1, 1, V) - the consumer's slice is transparent to that shape, and the
last-position logits are bit-identical to the full projection (the
acceptance gate: the output stream stays identical, the work reduction
only). The n == 1 (decode) step is unchanged by construction. The option
is in the model-call path (this wrapper, the class-agnostic _lm_module
descent - not phi3-only, not the measurement harness), so the generation
step uses it. The removed work is the full-position projection (the
round-15 excess: 98.68 ms/call on the standalone class at the phi4
978-position shape, the f32 vocab read over all positions).
"""

import os
import weakref

import mlx.core as mx

from mlx import nn

_state = (
    {}
)  # id(lm) -> {"ref": weakref to lm, "inner", "lm_holder", "softcap", "cache"}


def _sweep_state():
    for k in [
        k for k, v in _state.items() if v["ref"] is not None and v["ref"]() is None
    ]:
        del _state[k]


def _f32_weights(holder, w_src):
    """Packed quantized weights (uint32 + scales/biases) must be DEQUANTIZED
    before casting - astype on the packed bytes is not the weight. Pass bits
    explicitly from the holder: the validator infers bits=4 from uint32
    packing and breaks on q8 files (768-word packing of a 3072-col table)."""
    if w_src.dtype == mx.uint32 and hasattr(holder, "scales"):
        return mx.dequantize(
            w_src,
            holder.scales,
            getattr(holder, "biases", None),
            getattr(holder, "group_size", 32),
            bits=getattr(holder, "bits", None),
            dtype=mx.float32,
        )
    return w_src.astype(mx.float32)


def _lm_module(model):
    """Descend explicit wrapper classes (gemma4/qwen35: the outer Model just
    forwards to a child `language_model`) until the module that performs
    the lm projection."""
    m = model
    for _ in range(4):
        child = getattr(m, "language_model", None)
        if child is not None and isinstance(child, nn.Module):
            m = child
            continue
        return m
    return m


def _inner(m):
    for name in ("model", "gpt2", "transformer"):
        child = getattr(m, name, None)
        if isinstance(child, nn.Module):
            return child
    raise AttributeError(
        f"f32 logits hook: inner model module not found on {type(m).__name__}"
    )


def wrap_f32_logits(model):
    lm = _lm_module(model)
    cls = type(lm)
    if not getattr(cls, "_f32_logits_wrapped", False):

        def f32_call(self, inputs, cache=None, **kw):
            st = _state[id(self)]
            hidden = st["inner"](inputs, cache=cache, **kw)
            holder = st["lm_holder"]
            w_src = holder.weight
            flag_val = os.environ.get("MLX_ROCM_LAST_POS_LOGITS", "0")
            packed_flag = os.environ.get("MLX_ROCM_PACKED_WORD_OUTPUT", "0")
            dbg = os.environ.get("MLX_ROCM_LAST_POS_DEBUG", "0") == "1"
            packed = (
                packed_flag == "1"
                and w_src.dtype == mx.uint32
                and hasattr(holder, "scales")
            )
            key = (id(w_src), w_src.shape)
            w32 = None if packed else st["cache"].get(key)
            if w32 is None and not packed:
                w32 = _f32_weights(holder, w_src)
                st["cache"][key] = w32
            # the debug print (the cloudy ordered control: the flag value read
            # at call time + the returned logits shape per arm, the wiring
            # proof): gated on MLX_ROCM_LAST_POS_DEBUG=1, off by default.
            if dbg:
                print(
                    f"B-LPXDBG-CALL flag={flag_val} "
                    f"packed_word_output={packed_flag} "
                    f"hidden_shape={tuple(hidden.shape)}",
                    flush=True,
                )
            # the last-position-only logits option (the docstring above):
            # the prefill shape (n > 1) projects ONLY the last row; the
            # consumer's [:, -1, :] slice is transparent to the (1, 1, V)
            # shape, and the last-position logits are bit-identical to the
            # full projection. The n == 1 (decode) step is unchanged.
            if flag_val == "1" and hidden.ndim == 3 and hidden.shape[1] > 1:
                hidden = hidden[:, -1:, :]
            if packed:
                out = mx.quantized_matmul(
                    hidden.astype(mx.float32),
                    w_src,
                    scales=holder.scales,
                    biases=getattr(holder, "biases", None),
                    transpose=True,
                    group_size=holder.group_size,
                    bits=holder.bits,
                    mode=getattr(holder, "mode", "affine"),
                )
            else:
                out = mx.matmul(hidden.astype(mx.float32), w32.T)
            b = getattr(holder, "bias", None)
            if b is not None:
                out = out + b.astype(mx.float32)
            cap = st["softcap"]
            if cap is not None:
                out = mx.tanh(out / cap) * cap  # gemma logit_softcap, replicated in f32
            if dbg:
                print(
                    f"B-LPXDBG-RETURN flag={flag_val} "
                    f"packed_word_output={packed_flag} "
                    f"out_shape={tuple(out.shape)}",
                    flush=True,
                )
            return out

        cls.__call__ = f32_call
        cls._f32_logits_wrapped = True
    tied = getattr(getattr(lm, "args", None), "tie_word_embeddings", None)
    inner = _inner(lm)
    if tied:
        holder = inner.embed_tokens
    else:
        holder = lm.lm_head
    _sweep_state()

    # Release the state entry (and its strong refs: inner module, lm holder,
    # cached f32 vocab) as soon as the wrapped model is garbage-collected.
    # Without this the entry pins the whole previous model (+ the f32 copy)
    # until the NEXT model's wrap call, which OOMs the 8 GiB dequant-cache
    # gauntlet on the next load (op order 12-09 night: fully unload each
    # model before the next proceeds).
    def _release(id_lm, _state=_state):
        def _cb(_ref):
            _state.pop(id_lm, None)

        return _cb

    try:
        ref = weakref.ref(lm, _release(id(lm)))
    except TypeError:
        ref = None
    _state[id(lm)] = {
        "ref": ref,
        "inner": inner,
        "lm_holder": holder,
        "softcap": getattr(lm, "final_logit_softcapping", None),
        "cache": {},
    }
    return model
