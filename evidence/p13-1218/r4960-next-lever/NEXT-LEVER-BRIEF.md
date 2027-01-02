# Next-lever brief — packed final projection and MTP decode

Objective: test the packed final-projection and MTP structural lever without changing product code, anchors, gates, answer key, merge, deploy, database, remote history, or vLLM.

Comparison points: candidate `c3b59f3e41380f4197f0df079bae2b6d766290e2` and rollback `def837d62b47c7724a214c6cce86abdec73148cd`; reviewed record `b6fe7b13906492f5205fbcf9b1d88fac2369c37a`.

Required work:

- Run the same-harness A/B with five distinct processes per arm, rotated arm order, and steady medians of at least five samples. Record selected kernel paths, code and library fingerprints, prompt and token gates, and stream hashes.
- Capture raw reference and arm logits. Require `128256/128256` exact elements for packed-versus-unpacked equality and investigate the full-f32 reference mismatch separately; do not call the external exactness gate passed while it differs.
- Measure full decode and MTP k=1, k=2, and k=3 with generated-token and eval-time denominators named for every rate. Include draft acceptance and raw stream evidence for MTP.
- Execute targeted tests in a provisioned pytest environment and preserve runner exit code, independent OS wait status, and session fingerprints.
- Write one result file per run and a terminal card with per-face reference prefill and decode columns, deficit columns, device line, run count, and minutes derived from START/DONE lines and surviving result files.

Read scope: use only the previously allowed matrix and projection excerpts and filtered `MAPPING.csv` rows. Do not read full `MAPPING.md`, the auto-attached fleet memory view, unrelated evidence directories, `pr14/`, `docs/`, `benchmarks/`, full-tree scans, or whole-binary symbol dumps.

Acceptance gates: decode at or above 80% of the frozen pins on every required face and MTP leg, byte-exact external reference behavior, targeted pytest pass with independent OS status, no face below its pre-work baseline, zero identifier hits, and verified CI and check status. Merge or deploy only after those gates pass.

Delivery: bank the terminal card on a fresh branch, push hosted GitHub and the bare mirror with matching readbacks, record the card link, leave no untracked files, and stop. No CI wait, polling loop, inbox chat, merge, or deploy.
