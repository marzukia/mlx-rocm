"""longrope freq-set selection patch (parity fix, cloudy ruling 12-09, fix order 1).

The upstream mlx_lm SuScaledRoPE builds ONE freq array
(_freqs = long_factor * base_freqs, rope_utils.py) and applies it at every
position, at every sequence length. The HF reference (transformers
_compute_longrope_parameters + longrope_frequency_update) selects PER
FORWARD: seq_len > original_max_position_embeddings -> long freqs, else
short freqs (short_factor * base_freqs; phi4-mini short_factor is all 1.0).
The cos/sin scale (_scale, HF attention_factor - same formula both paths)
is unchanged by this patch.

Evidence (12-09, lane box, full 32-layer model, gauntlet 128+8-token seq):
f32 mirror with engine long freqs vs transformers = 0.20-0.38 nat top30
logit diff from position 1 on; with HF-selected freqs = 0.00001
(bit-agreement). This was the owner of the phi4 id128 red (the 0.5-nat
step-7 reshuffle the 12-08 terminal measured).

Generic + config-driven (no model special-case): applies to every
SuScaledRoPE instance whose config has longrope/su scaling with a
short_factor set that differs from long_factor. Instances whose stored
_freqs do not match the config-derived long array are left unpatched
(recorded).

Kill-switch: MLX_ROCM_ROPE_FREQS=0 restores the upstream single-array
behavior.
"""

import os

PATCH_VERSION = "1.0"


def _walk_rope_modules(model):
    """Yield every SuScaledRoPE instance reachable in the model tree.
    Descends through nn.Module children, plain lists (e.g. model.layers)
    and dicts alike."""
    from mlx_lm.models.rope_utils import SuScaledRoPE

    def rec(m):
        c = getattr(m, "children", None)
        if c is None:
            return
        try:
            items = c() if callable(c) else c
            pairs = list(items.items()) if hasattr(items, "items") else list(items)
        except Exception:  # noqa: BLE001
            return
        for pair in pairs:
            child = pair[1] if isinstance(pair, tuple) else pair
            if isinstance(child, SuScaledRoPE):
                yield child
            elif isinstance(child, (list, tuple)):
                for item in child:
                    if isinstance(item, SuScaledRoPE):
                        yield item
                    elif hasattr(item, "children"):
                        yield from rec(item)
            elif hasattr(child, "children"):
                yield from rec(child)

    yield from rec(model)


def wrap_rope_freq_select(model, model_dir):
    """Install the HF long/short freq-set selection over every SuScaledRoPE
    in the model. Returns a provenance dict for the run manifest."""
    from pathlib import Path

    import mlx.core as mx
    from mlx_lm.models.rope_utils import SuScaledRoPE
    from mlx_lm.utils import load_config

    status = {"version": PATCH_VERSION, "applied": 0, "skipped": 0, "status": "active"}
    if os.environ.get("MLX_ROCM_ROPE_FREQS", "1") == "0":
        status["status"] = "kill-switch off"
        return status

    cfg = load_config(Path(model_dir))
    rs = cfg.get("rope_scaling") or {}
    rtype = rs.get("type")
    if rtype not in ("longrope", "su"):
        status["status"] = f"not applicable (rope_scaling type {rtype!r})"
        return status
    long_f = rs.get("long_factor")
    short_f = rs.get("short_factor")
    if long_f is None or short_f is None:
        status["status"] = "not applicable (no factor arrays in config)"
        return status
    long_f = [
        float(x) for x in (long_f if isinstance(long_f, (list, tuple)) else [long_f])
    ]
    short_f = [
        float(x) for x in (short_f if isinstance(short_f, (list, tuple)) else [short_f])
    ]
    if long_f == short_f:
        status["status"] = (
            "not applicable (short == long, single array already correct)"
        )
        return status
    base_theta = float(cfg.get("rope_theta", 10000.0))
    cfg_orig_max = cfg.get("original_max_position_embeddings") or rs.get(
        "original_max_position_embeddings"
    )

    # class-level call swap (idempotent): pick the freq array per forward,
    # then delegate to the original __call__ unbound (all other logic -
    # scale, dims, passthrough - stays in the upstream kernel path)
    if not getattr(SuScaledRoPE, "_lmx_freq_select_wrapped", False):
        orig_call = SuScaledRoPE.__call__

        def freq_call(self, x, offset=0):
            if not hasattr(self, "_lmx_short_freqs"):
                return orig_call(self, x, offset=offset)
            try:
                off = int(offset.max())
            except AttributeError:
                off = int(offset)
            seq = off + x.shape[-2]
            self._freqs = (
                self._lmx_long_freqs
                if seq > self._lmx_orig_max
                else self._lmx_short_freqs
            )
            return orig_call(self, x, offset=offset)

        SuScaledRoPE.__call__ = freq_call
        SuScaledRoPE._lmx_freq_select_wrapped = True

    for rope in _walk_rope_modules(model):
        if getattr(rope, "_lmx_rope_freqs_patch", None):
            status["applied"] += 1
            continue
        dim = rope.dim
        n = dim // 2
        if len(long_f) < n or len(short_f) < n:
            status["skipped"] += 1
            status["status"] = "skipped: factor arrays shorter than rope dim"
            continue
        idx = mx.arange(0, dim, 2, dtype=mx.float32) / dim
        base_f = base_theta**idx  # same formula as SuScaledRoPE.__init__
        long_arr = mx.array(long_f[:n], dtype=mx.float32) * base_f
        short_arr = mx.array(short_f[:n], dtype=mx.float32) * base_f
        # sanity: the stored engine array must equal the config-derived long
        # array, else the config is not what this instance was built with
        dev = float(
            mx.max(
                mx.abs(long_arr - rope._freqs) / mx.maximum(mx.abs(rope._freqs), 1e-30)
            ).item()
        )
        if dev > 1e-4:
            status["skipped"] += 1
            status["status"] = (
                f"skipped: stored _freqs deviate {dev:.2e} from config long array"
            )
            continue
        omax = int(
            getattr(rope, "original_max_position_embeddings", cfg_orig_max)
            or cfg_orig_max
            or 4096
        )
        rope._lmx_long_freqs = long_arr
        rope._lmx_short_freqs = short_arr
        rope._lmx_orig_max = omax
        rope._lmx_rope_freqs_patch = PATCH_VERSION
        status["applied"] += 1
    status["orig_max"] = omax if status["applied"] else None
    return status
