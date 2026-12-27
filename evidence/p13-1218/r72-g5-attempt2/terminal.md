# R72 G5 attempt 2 terminal

STATUS: G5_GRADED_SHAPE_PASS. Pre-flight-compliant GPU session 2026-12-20T06:57:12Z to 06:58:24Z, elapsed 72 s. Wall scoring is enabled for this gate.

- Pre-flight attempt 2 resolved 12 measured commands and completed six dry allocations with rc=0 before launch. Attempt 1 is preserved under preflight-attempt1/ after the candidate mistral dry run stopped on the probe counter-layout fallback. The corrected probe restored the proven optional-symbol and field mapping.
- Wheels: board 7f741814096164ab1883328c11882965 at 0.32.3.dev20261219+6312ad6c; candidate 6552c32444b5a7a4edced958511af1e9 at 0.32.3.dev20261220+8f686719. Board head 6312ad6caa61cd0ac3103a50b44f91c49a9c48e5; candidate head 8f68671939cc51b19cc868ba5c9e446c1154cfc8.
- Shape gate: PASS. Phi4 board pooled median 154.56567401997745 ms is inside 152.4-157.8 ms. Process medians are 154.05246219597757 ms and 158.72069098986685 ms; cross-process scatter 4.668228793889284 ms is inside the 5.5 ms limit.
- Phi4 wall band: PASS. Candidate minus board pooled median delta is +0.21521199960261583 ms; absolute delta is inside the 5.45 ms band.
- Gate record: g5-results.json reports G5_GRADED_SHAPE_PASS, wall_scored=true, candidate_allocation_failures=0, overcap_walls_present=true, and no analyzer errors.
- Identity: mistral process 1 PASS; mistral process 2 NO_BOARD_BASELINE after board rc=2 and candidate rc=0. Llama31 processes 1 and 2 PASS. Phi4-mini processes 1 and 2 PASS. No value mismatches were found in the five completed pairs.
- Mistral allocation record: board failed processes 1/2 and failed reps 1/12 attempted; candidate failed processes 0/2 and failed reps 0/20. Llama31 and phi4-mini have zero failed processes and zero failed reps on both arms.
- All 12 measured raw payloads, six pair checks, dry records, per-arm rc records, scripts, and the corrected probe are retained. Personal home paths were replaced with $HOME in the tracked copies; SCRUB-PRE.md preserves the pre-scrub digests and git authorship is unchanged.

No speed or anchor claim, PR, merge, answer-key change, precision move, or vLLM touch.
