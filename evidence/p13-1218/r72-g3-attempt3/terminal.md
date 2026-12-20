# R72 G3 attempt 3 terminal

STATUS: PACKED_READ_CLASS_DELETE. Pre-flight-compliant session 2026-12-20T06:19:11Z to 06:21:45Z, elapsed 154 s. No wall was scored.

- Pre-flight: 24 resolved commands and six `DRY_RUN_OK` allocations completed before launch. Every dry allocation requested and produced 117440512 B. Analyzer MD5 `eeee53d08ac35ebef9e4215f603696bf`; probe MD5 `c4bdaf076961e64d3c359eaa7e611f37`.
- Wheels: board `7f741814096164ab1883328c11882965` at `0.32.3.dev20261219+6312ad6c`; candidate `6552c32444b5a7a4edced958511af1e9` at `0.32.3.dev20261220+8f686719`.
- Gate record: `g3-results.json` reports `PACKED_READ_CLASS_DELETE`, `wall_scored=false`, `candidate_allocation_failures=0`, and no analyzer errors.
- Mistral rates: board failed processes 3/4 and failed reps 2/24 attempted; candidate 0/4 and 0/40. Board rc by process `[2, 2, 0, 2]`; candidate rc `[0, 0, 0, 0]`.
- Llama31 rates: board failed processes 1/4 and failed reps 1/34 attempted; candidate 0/4 and 0/40. Board rc by process `[0, 2, 0, 0]`; candidate rc `[0, 0, 0, 0]`.
- Phi4-mini rates: board and candidate each failed processes 0/4 and failed reps 0/40; all rc values are zero.
- Identity: mistral has two complete value pairs and `NO_BOARD_BASELINE` at processes 2 and 4, with no value mismatches. Llama31 and phi4-mini each have four complete pairs and no mismatches.
- All 24 measured arm payloads omit the `counter_offsets` key. Per-rep fields, pair checks, dry records, and per-arm rc records are retained.

No wall sentence, PR before Cloudy G4, answer-key change, precision move, anchor change, vLLM touch, or sixth attention build.
