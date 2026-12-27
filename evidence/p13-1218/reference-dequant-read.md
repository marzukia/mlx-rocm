# R50 reference-dequant read

- ABSENT: `git ls-files | grep -i ggml` returned zero paths; `find . -maxdepth 4 -type d -iname '*ggml*'` returned zero directories; `git submodule status` returned zero entries; `.gitmodules` is absent. The cited `ggml/src/ggml-impl.h`, `ggml/src/ggml-quats.c`, and `ggml/src/ggml-rocm/` sources are not in this checkout.
- Non-reference contrast quote: `mlx/io/gguf_quants.cpp:75-77` says `Extracts (weight, scales, biases) from Q8_0 tensors.` Lines 82-87 define a 32-weight, 34-byte block and allocate `float16_t` scales and biases. This is MLX's GGUF reader, not the vendored reference engine source, and is not used to answer the reference questions.
- Q1: NOT_EVALUABLE_VENDORED_TREE_ABSENT — no reference file:line evidence establishes whether a full-width rounded weight copy is materialised or dequantisation occurs per block into float registers.
- Q2: NOT_EVALUABLE_VENDORED_TREE_ABSENT — no reference file:line evidence establishes where scale/delta values live during the multiply or whether they are rounded to the activation type.
- Q3: NOT_EVALUABLE_VENDORED_TREE_ABSENT — no reference file:line evidence establishes ROCm tensor-core operand packing versus f16/bf16 conversion at load.
- Verdict: CLOUDY'S SENTENCE MUST_BE_CORRECTED_AT_OP_LINE. The cited reference source is absent, so the sentence is not supported by repository evidence and no reference behavior is inferred.
- No card, engine change, GPU, or PR was made. Scopes 0.
