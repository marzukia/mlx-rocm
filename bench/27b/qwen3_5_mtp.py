# Copyright © 2026 Apple Inc.
"""MTP drafter sidecar for the qwen3_5 tree of record (qwen3_5_tree.py).

Size-gate split of qwen3_5_tree.py (harness-permanence CI repair, 12-02):
MTPDecoderLayer + MTPModule moved out whole, bodies byte-verbatim (the only
edit is quoting the TextModelArgs annotations - that dataclass lives in the
tree file and is only ever passed in at call time). Loaded BY FILE PATH by
qwen3_5_tree.py - which is itself loaded by file path as
mlx_lm.models.qwen3_5 by the inject wrapper - under the synthetic module name
"mlx_lm.models.qwen3_5_mtp". The parent package mlx_lm.models is already
imported at that point, so the relative imports below resolve into the wheel
package exactly as they do in the tree file.
"""

import os
from typing import TYPE_CHECKING

import mlx.core as mx
import mlx.nn as nn

from .base import create_attention_mask
from .qwen3_next import Qwen3NextAttention as Attention
from .qwen3_next import Qwen3NextMLP as MLP
from .qwen3_next import Qwen3NextSparseMoeBlock as SparseMoeBlock

if TYPE_CHECKING:
    from .qwen3_5_tree import TextModelArgs  # annotation-only (lives in the tree file)


# MTP_INJECT_PATCH: MTP drafter module (mlx-lm PR #990 MTPModule, vendored via
# vllm_mlx/spec_decode/mtp/head.py, verbatim upstream). Predicts token t+2 from
# (prenorm hidden at t, embedding of token t+1); shared lm_head applies after.
class MTPDecoderLayer(nn.Module):
    def __init__(self, args: "TextModelArgs", quant: bool = False):
        super().__init__()
        self.self_attn = Attention(args)
        if quant:
            a = self.self_attn
            for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
                old = getattr(a, n)
                setattr(
                    a,
                    n,
                    nn.QuantizedLinear(
                        old.weight.shape[1], old.weight.shape[0], bias=False, bits=int(os.environ.get("MTP_QBITS", "4"))
                    ),
                )
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        if getattr(args, "num_experts", 0) > 0:
            self.mlp = SparseMoeBlock(args)
        else:
            m = MLP(args.hidden_size, args.intermediate_size)
            if quant:
                for n in ("gate_proj", "up_proj", "down_proj"):
                    old = getattr(m, n)
                    nl = nn.QuantizedLinear(
                        old.weight.shape[1], old.weight.shape[0], bias=False, bits=int(os.environ.get("MTP_QBITS", "4"))
                    )
                    setattr(m, n, nl)
            self.mlp = m

    def __call__(self, x, mask=None, cache=None):
        r = self.self_attn(self.input_layernorm(x), mask, cache)
        h = x + r
        return h + self.mlp(self.post_attention_layernorm(h))


class MTPModule(nn.Module):
    # MTP6_MOD_BF16 (W1 phase 1, change B): one-shot lazy-cast guard
    # (class-level: one mtp instance per model, one model per process).
    _MTP6_BF16_CAST_DONE = False

    def __init__(self, args: "TextModelArgs", n_layers: int, quant: bool = False):
        super().__init__()
        self.pre_fc_norm_hidden = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.pre_fc_norm_embedding = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        if quant:
            self.fc = nn.QuantizedLinear(
                args.hidden_size * 2, args.hidden_size, bias=False, bits=int(os.environ.get("MTP_QBITS", "4"))
            )
        else:
            self.fc = nn.Linear(args.hidden_size * 2, args.hidden_size, bias=False)
        self.layers = [MTPDecoderLayer(args, quant=quant) for _ in range(n_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, hidden_states: mx.array, embedding: mx.array, cache=None):
        # MTP6_MOD_BF16: one-time lazy cast on first use (after load's
        # mx.eval has pinned the trunk array layout on the f32 sidecar
        # state - the load-site cast placement is layout-perturbing, see
        # cast_bf16).
        if os.environ.get("MTP6_MOD_BF16", "0") == "1" and not MTPModule._MTP6_BF16_CAST_DONE:
            MTPModule._MTP6_BF16_CAST_DONE = True
            self.cast_bf16()
        if hidden_states.ndim == 1:
            hidden_states = hidden_states.reshape(1, 1, -1)
        if embedding.ndim == 1:
            embedding = embedding.reshape(1, 1, -1)
        e = self.pre_fc_norm_embedding(embedding)
        h = self.pre_fc_norm_hidden(hidden_states)
        fused = self.fc(mx.concatenate([e, h], axis=-1))
        if cache is None:
            cache = [None] * len(self.layers)
        mask = create_attention_mask(fused, cache[0])
        for layer, c in zip(self.layers, cache, strict=False):
            fused = layer(fused, mask, c)
        return self.norm(fused)

    def cast_bf16(self):
        # MTP6_MOD_BF16 (W1 phase 1, change B): cast all 15 sidecar f32
        # module keys to bf16 (module weights bf16 at first use). LAZY
        # placement is load-bearing (measured 11-12): the load-site
        # (sanitize) cast changes the heap layout before the trunk arrays
        # are pinned by mx.eval -> the trunk numerics perturb (prompt-
        # forward logits non-deterministic under the bf16 sidecar layout).
        # Post-eval: trunk arrays keep their addresses; the 15 module
        # leaves are rebound to fresh bf16 arrays (f32 originals freed).
        # DEFAULT OFF (no call site) -> module stays f32, byte-identical
        # base behavior. N1 WALK-SCOPE FIX (12-02, the cert load death):
        # the walk is scoped to the f32 sidecar keys - QuantizedLinear
        # leaves are SKIPPED (their qweight/scales are packed/bf16, not
        # f32; casting them under quant=True was the cert load death
        # class, the 11-19 sidecar re-enable x MTP6_MOD_BF16 incident).
        # Change C (MTP6_SLOT_SKIPCS) is PARKED for this
        # session (cloudy ruling 01:58Z).
        cast = 0

        def walk(m):
            nonlocal cast
            if isinstance(m, (list, tuple)):
                for v in m:
                    if isinstance(v, (nn.Module, list, tuple, mx.array)):
                        walk(v)
                return
            for k, v in m.items():
                if isinstance(v, nn.QuantizedLinear):
                    continue  # N1: the quant leaves are not f32 sidecar keys
                if isinstance(v, mx.array):
                    setattr(m, k, v.astype(mx.bfloat16))
                    cast += 1
                elif isinstance(v, (nn.Module, list, tuple)):
                    walk(v)

        walk(self)
        mx.eval(self.parameters())
        return cast
