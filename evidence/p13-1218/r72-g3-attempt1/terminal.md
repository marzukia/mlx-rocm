# R72 G3 partial terminal

STATUS: FAIL_G1_EXTENDED_PARTIAL. Session 2026-12-20T06:05:01Z to 06:05:50Z, elapsed 49 s. The session stopped at the mistral process-2 G1-extended gate; the required four-process battery did not complete. No wall was scored.

- Probe: identity sections ran before the timed rep loop. The tracked probe omits the `counter_offsets` payload block; all eight arm payloads have no `counter_offsets` key. Per-rep fields remain present.
- Wheels: board `7f741814096164ab1883328c11882965` at `0.32.3.dev20261219+6312ad6c`; candidate `6552c32444b5a7a4edced958511af1e9` at `0.32.3.dev20261220+8f686719`.
- Pair checks: mistral process 1 PASS; llama31 process 1 PASS; phi4-mini process 1 PASS. These are identity-pair checks, not completed battery passes.
- Per-arm rc: mistral board process 1 rc=0 and process 2 rc=2; mistral candidate processes 1 and 2 rc=0. Llama31 board process 1 rc=2; llama31 candidate process 1 rc=0. Phi4-mini board and candidate process 1 rc=0.
- Stop evidence: mistral board process 2 returned `RuntimeError: [malloc_async] Unable to allocate 117440512 bytes (HBM full after cache reclaim)` during identity generation. Its 8-token stream, logits, and tokens are absent. The candidate returned the expected stream `1f9c64a3064d39df` and logits `99f46d9930f80cc168fcdec84eb3962f009c46943a231435cd5d9a5e8fb01a64`. `pair-check-mistral-7b-process2.json` reports `FAIL_G1_EXTENDED` for stream, logits, and tokens.
- Partial allocation rates from `partial-results.json`: mistral board failed processes 1/2 and failed reps 1/11 attempted; mistral candidate 0/2 and 0/20. Llama31 board 1/1 and 1/4 attempted; llama31 candidate 0/1 and 0/10. Phi4-mini board and candidate each 0/1 and 0/10. These are partial observations, not final death-rate verdicts.
- `partial-results.json` reports `INCOMPLETE_OR_G1_EXTENDED_FAIL` and `wall_scored=false`. Missing process records are retained in its error list. No final `PACKED_READ_CLASS_DELETE` or `NO_MEASURED_DEATH_RATE_WIN` verdict is claimed.

No PR, answer-key change, precision move, anchor change, vLLM touch, speed sentence, or sixth attention build.
