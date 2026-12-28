# Full-output control — PR #23

## Verdict
`PASS` for the phi4-mini whole-output control on exact PR head `39a50e7d70a6e6586a6f3645ed914e8bd9369250`. This is not a gate re-admission or merge approval.

## Provenance
- Engine diff: `mlx/backend/rocm/quantized/qmm.hip`, 3 insertions and 4 deletions.
- Wheel: `0.32.3.dev20261228+39a50e7`; libmlx.so MD5 `b86f30ec5071bd42b29398f738d87a84`; SHA-256 `3e7ff7aea7721be7c3f783e72d980da0d40f06d986631f3f68739035f99b71ee`.
- Probe: original MD5 `cd39cdaad94304d38d1a6418f44639d0`; 512-token window; two repeats; graded and fast paths.
- Prompt: 978 tokens; SHA-256 `959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da`.
- Operator orders: `1586897846748323982`, `1586903297946681345`, and `1586913766992379916`.
- Raw regime: the full probe log is retained outside the repository; its original MD5 and size are recorded in `RAW-LOG-MANIFEST.json`.

## Results
- Full token streams: 512/512 tokens in both paths and both repeats; all paths match `true`; bit-identical repeats `true`.
- Full-stream problems: none. Tail problems: none. Tail-end garbage: `false`; decoded tail text was inspected.
- Stream pin match: `true`. Frozen logits pin match: `false` for both paths; digest changed versus original: `true`.
- Raw JSON: `phi4-mini.json`. Scrubbed log excerpt: `probe-tail.log`.

## Scope
The full-output control passes, but frozen logits exactness remains blocked. No gate, anchor, answer-key, board row, merge, deploy, or vLLM change is made.
