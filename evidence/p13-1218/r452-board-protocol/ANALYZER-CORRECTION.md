# R452a analyzer correction

- The first analyzer flattened every full-generation and eight-token stream digest into one set and incorrectly reported `FAIL_STREAM_MOVE` while the runner's per-process stream gate had passed.
- `R452A-ANALYSIS-ORIGINAL.json` preserves that result. `R452A-ANALYSIS.json` applies the same pre-registered determinism read to the correct unit: the complete rep-plus-output-gate digest set must be identical across processes within each face.
- No repetition, arm, branch, threshold, or acceptance read was added or changed. The corrected analysis returns `COMPLETE` with 12 result files and 435 s elapsed.
