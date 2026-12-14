"""Shared MTP draft module (op order 12-14: the norm fix + the MTP legs).

The Qwen MTP checkpoints store the norm weights in the 1-centered form
(scale = 1 + stored value; the mlx main-model sanitize and the gguf
conversion both add 1.0). This module loads all 7 norms as 1.0 + w
(the 12-14 root-cause fix: the raw-value load gave the input-independent
draft head, 0/64 draft-1 match; the gguf cross-check confirmed the form:
projections match at 3e-8, all norms sit exactly 1.0 off).

Shape-driven (the mtp.* weight shapes) so the same module serves every
Qwen MTP family (3.5 / 3.6 / 3.8); head_dim is the family's attention
head dim (256 for the 3.5/3.6 line, passed explicitly).
"""
import pickle
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.cache import ConcatenateKVCache


def load_mtp_weights(model_dir):
    """The mtp_weights.pkl sidecar (the mtp.* tensors, bf16, the
    extract-mtp sidecar). Returns None when absent (the leg reports the
    missing sidecar, does not skip silently)."""
    p = Path(model_dir) / "mtp_weights.pkl"
    if not p.exists():
        return None
    return pickle.load(open(p, "rb"))


def make_lm_head(lm):
    """The target logits path (tied embedding: the embed-as-linear head;
    untied: the lm_head). Returns (lmh, embed)."""
    embed = lm.model.embed_tokens
    if lm.args.tie_word_embeddings:
        return (lambda h: embed.as_linear(h)), embed
    return lm.lm_head, embed


class MTPDraft(nn.Module):
    """The Qwen MTP draft layer (the mtp.* weights, one decoder layer)."""

    def __init__(self, mtp_w, model_args, head_dim=256):
        super().__init__()
        self.head_dim = head_dim
        hs = mtp_w["mtp.fc.weight"].shape[0]
        nq = mtp_w["mtp.layers.0.self_attn.q_proj.weight"].shape[0]
        nk = mtp_w["mtp.layers.0.self_attn.k_proj.weight"].shape[0]
        self.n_q_heads = nq // (2 * head_dim)
        self.n_kv_heads = nk // head_dim
        self.fc = nn.Linear(mtp_w["mtp.fc.weight"].shape[1], hs, bias=False)
        self.fc.weight = mx.array(mtp_w["mtp.fc.weight"])
        # the 1-centered norm form: scale = 1 + stored value (the 12-14 fix)
        self.pre_fc_norm_embedding = nn.RMSNorm(hs)
        self.pre_fc_norm_embedding.weight = mx.array(
            1.0 + mtp_w["mtp.pre_fc_norm_embedding.weight"]
        )
        self.pre_fc_norm_hidden = nn.RMSNorm(hs)
        self.pre_fc_norm_hidden.weight = mx.array(
            1.0 + mtp_w["mtp.pre_fc_norm_hidden.weight"]
        )
        self.input_layernorm = nn.RMSNorm(hs)
        self.input_layernorm.weight = mx.array(
            1.0 + mtp_w["mtp.layers.0.input_layernorm.weight"]
        )
        self.q_proj = nn.Linear(hs, nq, bias=False)
        self.q_proj.weight = mx.array(mtp_w["mtp.layers.0.self_attn.q_proj.weight"])
        self.k_proj = nn.Linear(hs, nk, bias=False)
        self.k_proj.weight = mx.array(mtp_w["mtp.layers.0.self_attn.k_proj.weight"])
        self.v_proj = nn.Linear(hs, nk, bias=False)
        self.v_proj.weight = mx.array(mtp_w["mtp.layers.0.self_attn.v_proj.weight"])
        self.o_proj = nn.Linear(nq, hs, bias=False)
        self.o_proj.weight = mx.array(mtp_w["mtp.layers.0.self_attn.o_proj.weight"])
        self.q_norm = nn.RMSNorm(head_dim)
        self.q_norm.weight = mx.array(
            1.0 + mtp_w["mtp.layers.0.self_attn.q_norm.weight"]
        )
        self.k_norm = nn.RMSNorm(head_dim)
        self.k_norm.weight = mx.array(
            1.0 + mtp_w["mtp.layers.0.self_attn.k_norm.weight"]
        )
        self.post_attention_layernorm = nn.RMSNorm(hs)
        self.post_attention_layernorm.weight = mx.array(
            1.0 + mtp_w["mtp.layers.0.post_attention_layernorm.weight"]
        )
        self.gate_proj = nn.Linear(
            hs, mtp_w["mtp.layers.0.mlp.gate_proj.weight"].shape[0], bias=False
        )
        self.gate_proj.weight = mx.array(mtp_w["mtp.layers.0.mlp.gate_proj.weight"])
        self.up_proj = nn.Linear(
            hs, mtp_w["mtp.layers.0.mlp.up_proj.weight"].shape[0], bias=False
        )
        self.up_proj.weight = mx.array(mtp_w["mtp.layers.0.mlp.up_proj.weight"])
        self.down_proj = nn.Linear(
            mtp_w["mtp.layers.0.mlp.down_proj.weight"].shape[0], hs, bias=False
        )
        self.down_proj.weight = mx.array(mtp_w["mtp.layers.0.mlp.down_proj.weight"])
        self.norm = nn.RMSNorm(hs)
        self.norm.weight = mx.array(1.0 + mtp_w["mtp.norm.weight"])
        self.mtp_cache = None
        from mlx_lm.models.rope_utils import initialize_rope

        self.rope = initialize_rope(
            int(head_dim * model_args.partial_rotary_factor),
            base=model_args.rope_theta,
            traditional=False,
            scaling_config=model_args.rope_scaling,
            max_position_embeddings=model_args.max_position_embeddings,
        )
        self.embed = None
        self.lmh = None

    def bind(self, embed, lmh):
        self.embed = embed
        self.lmh = lmh

    def reset(self):
        self.mtp_cache = ConcatenateKVCache()

    def forward(self, token_id, hidden_prev):
        """One draft step: the (embed, hidden) concat -> fc -> the
        attention layer (the q-gate interleave, the rope at the mtp chain
        position) -> the mlp -> the norm -> the shared head logits + the
        chain hidden (the module output, the next draft's input)."""
        emb = self.embed(mx.array([token_id]))
        hp = mx.array(hidden_prev).reshape(1, -1)
        x = mx.concat(
            [self.pre_fc_norm_embedding(emb), self.pre_fc_norm_hidden(hp)],
            axis=-1,
        )
        h = self.fc(x)
        h_sa = h
        h = self.input_layernorm(h)
        if self.mtp_cache is None:
            self.reset()
        # the q_proj carries the query + the output gate (the attn_output_gate):
        # per-head interleaved (the model's Qwen3NextAttention layout)
        qg = self.q_proj(h).reshape(1, self.n_q_heads, 2 * self.head_dim)
        q, gate = mx.split(qg, 2, axis=-1)
        q = self.q_norm(q.reshape(1, self.n_q_heads, self.head_dim))
        k = self.k_norm(
            self.k_proj(h).reshape(1, self.n_kv_heads, self.head_dim)
        )
        v = self.v_proj(h).reshape(1, self.n_kv_heads, self.head_dim)
        q = self.rope(q, offset=self.mtp_cache.offset)
        k = self.rope(k, offset=self.mtp_cache.offset)
        q = q[:, :, None, :]
        k = k[:, :, None, :]
        v = v[:, :, None, :]
        keys, values = self.mtp_cache.update_and_fetch(k, v)
        keys = mx.repeat(keys, self.n_q_heads // self.n_kv_heads, axis=1)
        values = mx.repeat(values, self.n_q_heads // self.n_kv_heads, axis=1)
        attn = mx.fast.scaled_dot_product_attention(
            q, keys, values, scale=1.0 / (self.head_dim**0.5)
        )
        h = (
            self.o_proj(attn.reshape(1, -1) * mx.sigmoid(gate.reshape(1, -1)))
            + h_sa
        )
        h_att = h
        h = self.post_attention_layernorm(h)
        g = self.gate_proj(h)
        u = self.up_proj(h)
        h = h_att + self.down_proj(g * mx.sigmoid(g) * u)
        h = self.norm(h)
        logits = self.lmh(h)
        return logits[0], h.reshape(1, -1)[0]


def mtp_prefill(lm, ids, cache, lmh):
    """The batched prefill (the MTP input is the PRE-final-norm hidden;
    the target logits use the post-norm hidden)."""
    x = mx.array([list(ids[:-1])], dtype=mx.int32)
    inner = lm.model
    orig_norm = inner.norm
    inner.norm = nn.Identity()
    h_pre = inner(x, cache)
    inner.norm = orig_norm
    h_post = orig_norm(h_pre)
    return h_pre[0, -1], lmh(h_post)[0, -1]


def mtp_target_step(lm, lmh, token_id, cache):
    """One target verify step (the norm-swap: the pre-final-norm hidden
    for the MTP input, the post-norm hidden for the target logits)."""
    x = mx.array([[token_id]], dtype=mx.int32)
    inner = lm.model
    orig_norm = inner.norm
    inner.norm = nn.Identity()
    h_pre = inner(x, cache)
    inner.norm = orig_norm
    h_post = orig_norm(h_pre)
    logits = lmh(h_post)
    return h_pre[0, -1], logits[0, -1]


def mtp_generate(lm, mtp, ids, n, n_drafts, lmh):
    """The MTP decode (the battery protocol: the draft chain uses the MTP
    layer's own hidden state, greedy, the sequential verify - the
    first-draft-reject round ends at the rejection; the wall covers the
    prefill + the decode steps)."""
    mtp.reset()
    cache = lm.make_cache()
    t0 = time.perf_counter()
    hidden, logits = mtp_prefill(lm, ids, cache, lmh)
    tok = int(mx.argmax(logits))
    emitted = 0
    while emitted < n:
        mtp.reset()
        chain_tok, chain_hid = tok, hidden
        drafts = []
        for _ in range(n_drafts):
            d_logits, chain_hid = mtp.forward(chain_tok, chain_hid)
            d_tok = int(mx.argmax(d_logits))
            drafts.append(d_tok)
            chain_tok = d_tok
        accepted = 0
        for d in drafts:
            hidden, logits = mtp_target_step(lm, lmh, d, cache)
            if int(mx.argmax(logits)) == d:
                accepted += 1
            else:
                break
        new_tok = int(mx.argmax(logits))
        hidden, logits = mtp_target_step(lm, lmh, new_tok, cache)
        emitted += accepted + 1
        tok = new_tok
    return time.perf_counter() - t0
