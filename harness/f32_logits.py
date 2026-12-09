"""f32 final-projection wrapper (parity fix, op order 12-08, cloudy fix-order item 1).

The engine stores the lm_head GEMM output in the model dtype (bf16 for the
gauntlet models). At phi4-class logit magnitudes (~40), bf16 ulp = 0.25 nats -
coarser than typical greedy-decode gaps, so argmax flips against f32-surface
engines (llama.cpp). This wrapper runs ONLY the final projection in f32:
model weights keep their quant class (4-bit stays 4-bit), one cached f32 copy
of the vocab table, f32 logits out.

Cost: +vocab*hidden*4 bytes VRAM (phi4 ~2.4GB), decode +~5-8% on the 4-bit
models (lm_head is the largest per-step GEMM).
"""
import mlx.core as mx

_f32_cache = {}


def _f32_weights(holder, w_src):
    """Packed quantized weights (uint32 + scales/biases) must be DEQUANTIZED
    before casting - astype on the packed bytes is not the weight (q4 packs
    8 values per uint32: a (vocab, hidden) table arrives as (vocab, hidden/8))."""
    if w_src.dtype == mx.uint32 and hasattr(holder, "scales"):
        return mx.dequantize(
            w_src, holder.scales, getattr(holder, "biases", None),
            getattr(holder, "group_size", 32), dtype=mx.float32)
    return w_src.astype(mx.float32)


def wrap_f32_logits(model):
    cls = type(model)
    if getattr(cls, "_f32_logits_wrapped", False):
        return model
    orig_call = cls.__call__
    tied = getattr(getattr(model, "args", None), "tie_word_embeddings", None)

    def f32_call(self, inputs, cache=None):
        hidden = self.model(inputs, cache)
        if tied:
            holder = self.model.embed_tokens
            w_src = holder.weight
            b = None
        else:
            holder = self.lm_head
            w_src = holder.weight
            b = getattr(self.lm_head, "bias", None)
        key = (id(w_src), w_src.shape)
        w32 = _f32_cache.get(key)
        if w32 is None:
            w32 = _f32_weights(holder, w_src)
            _f32_cache[key] = w32
        out = mx.matmul(hidden.astype(mx.float32), w32.T)
        if b is not None:
            out = out + b.astype(mx.float32)
        return out

    cls.__call__ = f32_call
    cls._f32_logits_wrapped = True
    return model
