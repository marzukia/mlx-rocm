# R175 figure and board corrections

BOARD ARITHMETIC: 6 arms clear 80; verified-clear = (clear) - (discounted) = 6 - 2 = 4. The four are llama31-8b 148.01%, llama32-3b 99.31%, qwen35-4b 96.92%, and mistral-7b 100.20%. The remaining rows are 1 fail and 2 not-verified (gemma-4-e4b and nemotron-e4b). Every percentage is a graded reading wall, not bare prefill.

RIDER: the qwen35-4b row at 96.92% carries `regression_label=CORRECTNESS_REGRESSION_STREAM_MOVE`, `accepted_idfull_match=False`, and `stream_bank_match=False` in the same record. The pin table has idfull=False for qwen35-4b on both wheels 3c4975f2 and d673edea, so this is the PIN-VINTAGE class: a stable stream differing from a stale pin, not a fresh regression. The accepted-pin refresh is an operator act and was not re-staged here.

FIGURE CORRECTION: 145.0205 ms = 6,743.88 tok/s = 70.18%. The earlier ruling.md values 6,744.3 tok/s and 70.19% used a rounded intermediate and tipped the decimal.

SESSION-LABEL RULE: the 145.0205 ms figure is the R168 rotated paired-round candidate mean, arm=candidate, job_form=identity_run_gen_tokens_1. The 143.1739 ms figure is the R168b seven-face candidate-battery median, arm=candidate, same job_form. They are separate session/arm readings and are never averaged.

TOKEN-COUNT DISCLOSURE: llama31-8b has 1022 versus 1021 tokens; mistral-7b has 1079 versus 1077 tokens. The pass/fail set is unmoved.

The subtraction column remains context only. The closed alternative is 131.2485 ms = 77.55%, 4.03 ms short; the graded figure stays the as-is 145.0205 ms wall.
