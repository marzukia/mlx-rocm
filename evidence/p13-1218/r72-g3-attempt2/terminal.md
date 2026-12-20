# R72 G3 attempt 2 terminal

STATUS: PACKED_READ_CLASS_DELETE_LATE_PREFLIGHT. Session 2026-12-20T06:15:11Z to 06:17:47Z, elapsed 156 s. The measured battery completed, but Cloudy's pre-flight card arrived after launch; see `late-preflight-note.md`.

- Wheels: board `7f741814096164ab1883328c11882965` at `0.32.3.dev20261219+6312ad6c`; candidate `6552c32444b5a7a4edced958511af1e9` at `0.32.3.dev20261220+8f686719`.
- Gate record: `g3-results.json` reports `PACKED_READ_CLASS_DELETE`, `wall_scored=false`, `candidate_allocation_failures=0`, and no analyzer errors.
- Identity: mistral has two complete value pairs and `NO_BOARD_BASELINE` at processes 2 and 4, with no value mismatches. Llama31 and phi4-mini each have four complete pairs and no mismatches.
- Mistral rates: board failed processes 2/4 and failed reps 0/40 attempted; candidate 0/4 and 0/40. Llama31 rates: board failed processes 3/4 and failed reps 3/22 attempted; candidate 0/4 and 0/40. Phi4-mini board and candidate each failed processes 0/4 and failed reps 0/40.
- All 24 arm payloads omit the `counter_offsets` key. Per-rep fields and per-arm rc records are retained.
- Pre-flight status: LATE_CARD_AFTER_LAUNCH. This is not the pre-flight-compliant terminal; attempt 3 carries the required pre-flight evidence.

No wall sentence, PR, answer-key change, precision move, anchor change, vLLM touch, or sixth attention build.
