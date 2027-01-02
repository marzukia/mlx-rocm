# MTP next-lever brief

Objective: raise qwen35-4b MTP k=1, k=2, and k=3 above 80% of their frozen anchors while preserving byte exactness.

Comparison points: candidate `c3b59f3e41380f4197f0df079bae2b6d766290e2` and rollback `def837d62b47c7724a214c6cce86abdec73148cd`; reviewed record `9c775f573bcba751b0f86a6745574cdaf51d66a1`.

Required work:

- Run five distinct processes per leg and arm, rotated arm order, and steady medians of at least five samples with the same harness and frozen pins.
- Capture raw reference and arm payloads, code and library fingerprints, prompt and token gates, stream hashes, and draft acceptance.
- Measure decode tok/s and eval time with every denominator named. Do not claim a gain without a same-harness A/B.
- Execute targeted tests in a provisioned pytest environment and preserve runner exit code, independent OS wait status, and session fingerprints.
- Write one result file per leg and arm and a terminal card on a fresh branch. Push hosted GitHub and the bare mirror with matching readbacks, record the card link, leave no untracked files, and stop. No CI wait, polling loop, inbox chat, merge, or deploy.

Read scope: use only the previously allowed matrix and projection excerpts and filtered `MAPPING.csv` rows. Do not read full `MAPPING.md`, the auto-attached fleet memory view, unrelated evidence directories, `pr14/`, `docs/`, `benchmarks/`, full-tree scans, or whole-binary symbol dumps.

Acceptance gates: all three MTP legs at or above 80% of their frozen anchors, byte-exact external reference behavior, targeted pytest pass with independent OS status, no face below its pre-work baseline, zero identifier hits, and verified CI and check status. Merge or deploy only after those gates pass.
