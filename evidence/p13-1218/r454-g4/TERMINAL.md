# R454 G4 prompt and estimator read

MEASUREMENT COMPLETE WITH RETRIES. PHI4-MINI PROMPT RATE IS BELOW 80%; THE MISTRAL ESTIMATOR DIFFERENCE IS 30.657290 ms AND TRIGGERS RESTATEMENT.

Attempt 1 ran 45 s and returned rc=1 because two HF snapshots were absent under offline mode. The offline retry ran 12 s and passed both faces. The aligned Mistral retry ran 14 s and passed with matching direct and subtracted streams. Total attempt time is 71 s; no failed attempt is hidden.

- llama32-3b: 8987.843190 prompt tok/s from 1022 tokens at 113.709149 ms; 106.382634% of the frozen anchor; target_met=True; anchor prompt_n=1021; measured prompt_n=1022.
- phi4-mini: 7376.773425 prompt tok/s from 978 tokens at 132.578289 ms; 76.768620% of the frozen anchor; target_met=False; anchor prompt_n=978; measured prompt_n=978.
- mistral-7b: 3987.163170 prompt tok/s from 1079 tokens at 270.618471 ms; 94.979946% of the frozen anchor; target_met=True; anchor prompt_n=1077; measured prompt_n=1079.
- llama31-8b: 4326.703028 prompt tok/s from 1022 tokens at 236.207568 ms; 150.248395% of the frozen anchor; target_met=True; anchor prompt_n=1021; measured prompt_n=1022.
- gemma-4-e4b: 5307.635671 prompt tok/s from 982 tokens at 185.016467 ms; 135.821579% of the frozen anchor; target_met=True; anchor prompt_n=982; measured prompt_n=982.
- qwen35-4b: 3873.038800 prompt tok/s from 1005 tokens at 259.486169 ms; 97.601905% of the frozen anchor; target_met=True; anchor prompt_n=1005; measured prompt_n=1005.
- nemotron-e4b: 5300.528721 prompt tok/s from 982 tokens at 185.264537 ms; 116.901079% of the frozen anchor; target_met=True; anchor prompt_n=982; measured prompt_n=982.

Mistral direct versus subtracted: direct 351.106068 ms and 88.292407 tok/s; subtracted 381.763358 ms and 81.202136 tok/s; direct minus subtracted -30.657290 ms. Streams match on every steady rep=True. Threshold branch: RESTATE_ABSOLUTE_DECODE_PERCENTAGES.

The direct comparison uses the same 32-token generation and 31 decode steps as the subtracted estimator. The absolute difference exceeds 25 ms, so absolute decode percentages require restatement with the measured bias before a margin verdict.
