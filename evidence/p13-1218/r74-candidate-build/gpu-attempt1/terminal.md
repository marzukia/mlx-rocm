# R74 GPU gate terminal

STATUS: DEAD_BROKEN_KERNEL. Session 2026-12-20T05:13:57Z to 05:14:09Z, 12 s. No wall scored.

- Board process 1: rc=0; wheel MD5 7f741814096164ab1883328c11882965; version 0.32.3.dev20261219+6312ad6c; repo head 6312ad6caa61cd0ac3103a50b44f91c49a9c48e5; one-token stream 3cb65cad26f0a517; full stream adc48af7fc0a03dc; logits db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4; layout_proof=missing as expected on the board base; route_line=present.
- Candidate process 1: rc=0; wheel MD5 e176e8c6644f2f09772f20e83d4a5cae; version 0.32.3.dev20261220+854b80b2; repo head 854b80b2121855731afca040f9dfb30aec7ee4c7; tokens [0, 0, 0, 0, 0, 0, 0, 0]; one-token stream 5feceb66ffc86f38; full stream 4683c7ec07d165c4; logits a98347c4d4be5f0c4cba13b0db318bfd8139c987dfe745b223f880a71f193dd4; layout_proof=present; route_line=present.

GATE: the candidate emitted an all-zero stream, so DEAD_BROKEN_KERNEL fired exactly as pre-registered. Cloudy rejected candidate 854b80b. Build attempt 1 hit its 150 s timeout and is VOID but counted; attempt 2 completed in 75 s with rc=0 and wheel version 0.32.3.dev20261220+854b80b2, MD5 e176e8c6644f2f09772f20e83d4a5cae.

No PR, answer-key change, precision move, anchor change, or vLLM touch.
