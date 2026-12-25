# R450 decode-matrix round terminal

STATUS: OUTPUT_GATE_FAIL_SCORE_MOVE; WALL_ARMS_NOT_RUN; DRY_ABORT_NAMED.

## Ordered build and output gate

- Cloudy's zero-card read was banked first at record `6c38dbc4`; the candidate was build-worthy on the byte-floor pricing, not on a measured saving.
- The isolated candidate source is based on merged main `5708a0027ab31b2afe987d608d0153f8447451f5` with only `harness/f32_logits.py` changed by the `MLX_ROCM_PACKED_WORD_OUTPUT=1` branch. Candidate harness MD5 is `80cda9160219d6d3a02b53aad8b9b230`.
- Native build started at `2026-12-25T05:15:19Z` and finished at `2026-12-25T05:18:17Z`: 178 s, rc=0. ROCm configuration, symbol, dependency, and import gates all passed. Candidate `libmlx.so` MD5 is `12f75a993fd75f7d383a052674b660ff`; control wheel MD5 is `7561f76800808802b65e8e639e4d7b42`.
- Four output-gate processes ran from `2026-12-25T05:18:44Z` to `2026-12-25T05:19:05Z`: 21 s. Every process returned rc=0, reported `valid=true`, and had dependency provenance `PROVEN`.
- Phi4 token streams match across arms (`adc48af7fc0a03dc`), but last-logits SHA256 differs: control `db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4`, candidate `ab0d19e165ba08a953f0b03e45e7f08444b4573cfb8a448f422969750bdb90bc`.
- Mistral token streams match across arms (`1f9c64a3064d39df`), but last-logits SHA256 differs: control `99f46d9930f80cc168fcdec84eb3962f009c46943a231435cd5d9a5e8fb01a64`, candidate `7dc1f59d23f3fba05f717aaf33dfacda2f889338d8869f592ec634ef7bea9a11`.
- The ordered output gate therefore fails on score move in both faces. No steady wall arms were started. The candidate and control wheels differ, so the cause is `UNRESOLVED`; this is not attributed to the flag alone.
- Operator question: reject the packed word-output candidate, or authorize a new output-gate basis and the same-session wall arms.

## DRY rc=134 abort

- The DRY log's Python traceback names `/var/tmp/r449-tools/r449_decode_probe.dry.py:393`, `cap_logits = model(mx.array([[cur]]), cache=cache)`.
- The runtime error is `hipHostMalloc (host shadow) failed: operation not permitted when stream is capturing.` The native call site is `mlx/backend/rocm/allocator.cpp:978` in `RocmAllocator::ensure_host_shadow`; the throw is at line 984. `Buffer::raw_ptr` reaches that function at line 1118.
- Class: ROCm HIP graph capture host-shadow allocation failure, not a decode-wall or kernel failure. The log has zero actual captured-node records; its one capture-line grep hit is the `B-CAPTURE-START` label.
- Impact: the R449 capture instrument is untrusted for the remaining five faces until the capture allocation is fixed or a new instrument is approved.

## Time and evidence

- Ordered round elapsed time is 199 s: 178 s build plus 21 s output gate. Wall-arm card time is 0 s. The earlier R449 125 s is not included in this R450 total.
- Scrubbed build artifacts are under `buildlog/`; output-gate artifacts are under `output-gate/`; the DRY artifacts and analysis are under `dry-abort/`. `RAW-FILE-LIST.json` records the raw sources and scrub regime.
- `output-gate/ANALYSIS.json` and `dry-abort/ABORT-ANALYSIS.json` are generated from the preserved artifacts. No PR, merge, answer-key change, frozen-gate change, or vLLM touch was made.
