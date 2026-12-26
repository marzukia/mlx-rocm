# R454 G5b wheel-control terminal card

- **RULING-4510 WHEEL-CONTROL COMPLETE: 4/4 RESULT FILES. BOARD UNTOUCHED; NO SCORE PASS OR MERGE IS CLAIMED.**
- Four processes were run as ordered: packed=0 on the board wheel for phi4-mini, mistral-7b and gemma-4-e4b, plus one packed=1 phi4-mini drift repeat on the candidate wheel. Each arm has one process; within-process three-SE is reported, and a new between-process three-SE is not estimable.
- Reference G5b-4 three-process control SE values are retained as context only: phi4-mini 0.016392809 ms/token, mistral-7b 0.012965602 ms/token, gemma-4-e4b 0.012217274 ms/token.

- gemma-4-e4b board-packed0: median decode 20.205329 ms/token; lane 49.491894 tok/s = 45.910847% of anchor (matched 49.588747 tok/s = 46.000693%); within-process three-SE 0.123832397 ms/token; stream 983936ba9bae06ec; logits 60d21dde88772e34b7df2c608233627166a728e06fd8826bcd02ce3409015fbe.
- mistral-7b board-packed0: median decode 11.338644 ms/token; lane 88.193967 tok/s = 80.911897% of anchor (matched 88.366558 tok/s = 81.070237%); within-process three-SE 0.211696098 ms/token; stream 1f9c64a3064d39df; logits 99f46d9930f80cc168fcdec84eb3962f009c46943a231435cd5d9a5e8fb01a64.
- phi4-mini board-packed0: median decode 13.471463 ms/token; lane 74.230986 tok/s = 66.455672% of anchor (matched 74.376252 tok/s = 66.585722%); within-process three-SE 0.228380698 ms/token; stream adc48af7fc0a03dc; logits db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4.
- phi4-mini candidate-packed1-drift: median decode 10.911142 ms/token; lane 91.649435 tok/s = 82.049628% of anchor (matched 91.828788 tok/s = 82.210195%); within-process three-SE 0.211159011 ms/token; stream adc48af7fc0a03dc; logits 84b883eeb91365d5908537f3fb0bf49005ecb425af8da4e51089ecb0154f7a60.
- gemma-4-e4b board-wheel control minus prior G5b-4 packed=0 mean: -0.058877540 ms/token (prior 20.264206716, new 20.205329176).
- mistral-7b board-wheel control minus prior G5b-4 packed=0 mean: 0.010025397 ms/token (prior 11.328618605, new 11.338644002).
- phi4-mini board-wheel control minus prior G5b-4 packed=0 mean: -0.013124543 ms/token (prior 13.484587836, new 13.471463293).

- Candidate packed=1 drift repeat delta versus the prior G5b-4 candidate mean: -0.002551614 ms/token (absolute 0.002551614 ms/token); prior candidate between-process three-SE 0.014535644 ms/token; this is a cross-session drift measurement, not a new paired win.
- The answer key was not re-pinned. The known logits divergence is retained as a score-surface change. No board manifest row was edited.
