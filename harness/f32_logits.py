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

12-12: the unconditionally-tied class (gemma2: head = embed_tokens.as_linear,
ModelArgs has no tie_word_embeddings field) - the args-field tie detect
misses it; the lm_head-absent fallback takes inner.embed_tokens (the
12-12 scale probe used the MLX_ROCM_F32_LOGITS=0 kill switch around it).

Cost: +vocab*hidden*4 bytes VRAM per model instance (phi4 ~2.4GB), decode
+~5-8% on the 4-bit models (lm_head is the largest per-step GEMM).
"""

import weakref

import mlx.core as mx
import mlx.nn as nn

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
            key = (id(w_src), w_src.shape)
            w32 = st["cache"].get(key)
            if w32 is None:
                w32 = _f32_weights(holder, w_src)
                st["cache"][key] = w32
            out = mx.matmul(hidden.astype(mx.float32), w32.T)
            b = getattr(holder, "bias", None)
            if b is not None:
                out = out + b.astype(mx.float32)
            cap = st["softcap"]
            if cap is not None:
                out = mx.tanh(out / cap) * cap  # gemma logit_softcap, replicated in f32
            return out

        cls.__call__ = f32_call
        cls._f32_logits_wrapped = True
    tied = getattr(getattr(lm, "args", None), "tie_word_embeddings", None)
    inner = _inner(lm)
    if tied:
        holder = inner.embed_tokens
    elif hasattr(lm, "lm_head"):
        holder = lm.lm_head
    else:
        # Unconditionally-tied class (gemma2, the 12-12 scale-probe finding):
        # the head is embed_tokens.as_linear - no top-level lm_head, and
        # ModelArgs carries no tie_word_embeddings field, so the args-field
        # tie detect misses the class. The softcap rides
        # final_logit_softcapping (the wrapper state reads it from the model).
        if not hasattr(inner, "embed_tokens"):
            raise AttributeError(
                f"f32 logits hook: no lm_head and no embed_tokens on {type(lm).__name__}"
            )
        holder = inner.embed_tokens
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
