# R4960 mixed-reference diagnostic

VERDICT: HOLD. The new payload does not meet byte exactness.

- Reference SHA256: `ec73931cfe7852fd96989c480e4f5587481ff4b4f911fdc13c675e1aa3e35821`; prompt tokens 1021; prompt SHA256 `2621dc4effbd5326801785b7da2b452bc735a5d344bf6550a0289f604999a93b`; exact frozen IDs true.
- Packed arm: 0/5 matches at code head `458bc6fc94dde22b4387564e619ea10ec0c80054`, wheel MD5 `d0d21322e66f56b01fa518a46b32f8e4`.
- Unpacked arm: 0/5 matches under the same code-head and wheel bindings.
- The earlier full-float32 reference `51f7b0029908300036173ba383433d46ee41514b79bb8a2d418665d17b102efd` also matches 0/5 of each arm. A corrected special-token runner reproduced that hash with the frozen prompt.
- Vehicle: Q4_1 transformer tensors, float32 norms, and a separate float32 output head. This preserves the packed earlier-layer quantization class but is not a claim of full engine parity.
- The F16-norm attempt aborted in `ggml_cuda_op_bin_bcast`; its log and export manifest are preserved in the raw archive.
- Raw archive handle: `r4960-mixed-q4-1-raw.tar.gz`; MD5 `cba0e4722864a6b7e48d8b586c9d7f5f`; SHA256 `1b106e53fc7d8ff478c5f18323c288c5336fd04e70a07e40d29bbd0f1549d393`.
- Product branch and PR #23 are unchanged. No merge, deploy, anchor, gate, history rewrite, or vLLM change is made.
