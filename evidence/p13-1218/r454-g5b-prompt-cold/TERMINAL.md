# R454 G5b prompt-side cold-excluded terminal card

- **RULING-4511 PROMPT-SIDE RUN COMPLETE: 4/4 RESULT FILES. COLD REP 0 IS RETAINED AND EXCLUDED FROM STEADY MEDIANS. BOARD AND ANSWER KEY UNTOUCHED; NO SCORE PASS OR MERGE IS CLAIMED.**
- Four same-wheel processes measured phi4-mini and gemma-4-e4b with packed=0 and packed=1. Gemma was selected for the 4-bit arm because its prior absolute candidate-minus-control prefill shift was larger than mistral-7b's.
- Prior G5b-4 candidate-minus-control prefill shifts: phi4-mini 267.232914 ms, gemma-4-e4b -16.242182 ms, mistral-7b -10.114846 ms.
- Each new arm has one process. Between-process SE is not estimable; per-rep walls, cold labels, steady medians and within-process three-SE are retained. Paired same-session deltas are the only lever comparison.

- gemma-4-e4b candidate: median prefill 358.321253 ms; prompt 2740.557508 tok/s = 70.130444% of anchor; cold reps 1; steady reps 3; within-process three-SE 1.308753 ms; stream 983936ba9bae06ec; logits ccf51c2f12ab6b6d5736c9892328a50d33f19c5ed73531f309e4f432db14b818.
- gemma-4-e4b control: median prefill 335.583338 ms; prompt 2926.247786 tok/s = 74.882230% of anchor; cold reps 1; steady reps 3; within-process three-SE 3.164925 ms; stream 983936ba9bae06ec; logits 60d21dde88772e34b7df2c608233627166a728e06fd8826bcd02ce3409015fbe.
- phi4-mini candidate: median prefill 620.742114 ms; prompt 1575.533507 tok/s = 16.396265% of anchor; cold reps 1; steady reps 3; within-process three-SE 4.226496 ms; stream adc48af7fc0a03dc; logits 84b883eeb91365d5908537f3fb0bf49005ecb425af8da4e51089ecb0154f7a60.
- phi4-mini control: median prefill 200.285506 ms; prompt 4883.029324 tok/s = 50.816719% of anchor; cold reps 1; steady reps 3; within-process three-SE 0.336398 ms; stream adc48af7fc0a03dc; logits db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4.
- gemma-4-e4b candidate per-rep prefill walls (ms): cold=1629.982140; steady=357.382535; steady=358.321253; steady=358.877535.
- gemma-4-e4b control per-rep prefill walls (ms): cold=1111.112536; steady=333.853853; steady=337.506679; steady=335.583338.
- phi4-mini candidate per-rep prefill walls (ms): cold=1773.814903; steady=616.855555; steady=620.742114; steady=621.355055.
- phi4-mini control per-rep prefill walls (ms): cold=843.261181; steady=200.308150; steady=199.961002; steady=200.285506.
- phi4-mini paired prefill delta: candidate minus control 420.456608 ms (209.928624%); prior G5b-4 control mean 218.956914 ms, candidate mean 486.189827 ms.
- gemma-4-e4b paired prefill delta: candidate minus control 22.737915 ms (6.775639%); prior G5b-4 control mean 339.602218 ms, candidate mean 323.360037 ms.

- The answer key was not re-pinned. The known logits divergence is retained as a score-surface change. No board manifest row was edited.
