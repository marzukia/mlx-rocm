"""R453c round-2 step 1: print the actual dtypes of all four operands at the
parity call site (candidate harness f32_logits.py:137-152) BEFORE any edit."""
import os
import sys

import mlx.core as mx

repo = os.environ.get("R70_REPO", ".")
os.chdir(repo)
sys.path.insert(0, os.path.join(repo, "harness"))
import f32_logits  # noqa: E402
import run as R  # noqa: E402

face = sys.argv[1]
model_src = sys.argv[2]
mx.set_default_device(mx.gpu)
model, tok, model_dir = R.load_engine(model_src)
lm = f32_logits._lm_module(model)
inner = f32_logits._inner(lm)
tied = getattr(getattr(lm, "args", None), "tie_word_embeddings", None)
holder = inner.embed_tokens if tied else getattr(lm, "lm_head")

# one forward to get a real hidden (the exact object the call site sees)
ids = R.encode(tok, "The quick brown fox jumps over the lazy dog. " * 2, chat=False)
ids = ids[:64]
logits = model(mx.array([ids]))
mx.eval(logits)
hidden = inner(mx.array([ids]))
mx.eval(hidden)

print(
    "DTYPE-READ face=%s model=%s" % (face, model_dir),
    flush=True,
)
print(
    "  activations: pre_cast=%s post_cast(f32)=float32" % hidden.dtype,
    flush=True,
)
print("  packed weight: dtype=%s shape=%s" % (holder.weight.dtype, holder.weight.shape), flush=True)
print("  scales: dtype=%s" % (holder.scales.dtype if hasattr(holder, "scales") else "ABSENT"), flush=True)
print("  biases: %s" % ("dtype=%s" % holder.biases.dtype if getattr(holder, "biases", None) is not None else "None"), flush=True)
print("  bits=%s group_size=%s mode=%s" % (holder.bits, holder.group_size, getattr(holder, "mode", "affine")), flush=True)
print(
    "  packed_word_output_gate: uint32=%s has_scales=%s"
    % (holder.weight.dtype == mx.uint32, hasattr(holder, "scales")),
    flush=True,
)
del logits, hidden
print("DTYPE-READ-DONE face=%s" % face, flush=True)
