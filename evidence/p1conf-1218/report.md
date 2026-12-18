# P0 terminal (12-18, cloudy P0 order): the measurement definition reconciliation, no GPU, code words with line numbers

## (1) The battery's timed region (gate2 prefill_tok_s)
- run.py:463-468: the timed region wraps identity_run(model, tokenizer, prefill_ids, 1) (time.perf_counter before and after).
- run.py:252-258: identity_run = generate_step(out, model, max_tokens=1), the full generator consumed.
- generate.py (the venv, the banked class): the generator with max_tokens=1 = the 977-token prefill chunk (the prefill_step_size=2048 loop, generate.py:434-449, one chunk for the 978-token prompt) + the 1-token _step on the 978th token (generate.py:451) + the first decode step enqueued (next_y = _step(y), generate.py:455-456) + the sync of the first token (generate.py:461-462, mx.eval(y)). The generator breaks at n=1 (generate.py:463-464); the enqueued decode step is NOT synced (the mx.async_eval at generate.py:457 is in flight at the region end).
- Numerator: run.py:474, prefill_tok_s = len(prefill_ids) / prefill_med = 978 (phi4; per-face prompt length).
- THE BATTERY'S PREFILL WALL = the 977-token chunk + the 1-token step (the 978th token as a separate 1-token forward: the same _step function as a decode step - the 1-token forward + the KV update + the logsumexp + the argmax) + the first token's sync. The 1-token step costs ~ the face's ms_per_step (the banked decode step: the identical _step work).

## (2) The anchor side (llama.cpp f10ff3b, the 12-09 banked class)
- harness/pins/llama-anchors-9070xt-1209.json: the prefill_ms field = llama.cpp's eval_time (the prompt processing: the whole prompt in ONE graph pass, 978 tokens for phi4; prompt_n=978, prefill_ms=101.778, prefill_tok_s=9609.1). The decode/eval overhead (the per-token sampling) is the separate sample_time class, NOT inside prefill_ms.
- THE ANCHOR'S PREFILL = the 978-token prompt in one pass: no 1-token tail split, no decode step, no first-token sampling.

## (3) The one-line verdict
The two sides do NOT measure exactly the same work: the battery's wall includes the 1-token step (~ the face's ms_per_step, phi4 13.7 ms) that the anchor's prefill does not (the anchor processes the 978th token inside the prompt pass). The battery-vs-profile definition is identical (both wrap the same generate_step first-yield region: the 977-chunk + the 1-token step + the sync; the numerator 978 in both) - the 30 ms (173.8 vs 140.7) is NOT a definition difference (the P1CONF stated-gap branch: 7.0 ms cache residue + 26.0 ms unexplained, not "the machine", the clock samples ride as data only).
THE CORRECTION: the honest prefill wall (the anchor's work) = the measured wall - the 1-token step (the face's banked ms_per_step - the identical _step function, generate.py:451 vs :456).

## (4) The 7-face prefill board restated on the settled definition (from the banked jsons only, zero new runs; the ebar-1218 scoreboard, the d0af30e class, the banked median prefill wall - the 12-18 db23de31 class is within 2% on phi4: 173.8 vs 171.9)
| face | banked wall (ms) | ms_per_step (ms) | corrected wall (ms) | corrected tok/s | reference (the 12-09 anchor) | banked % | corrected % |
|---|---|---|---|---|---|---|---|
| gemma-4-e4b | 207.9 | 19.838 | 188.1 | 5222 | 3907.8 | 120.8% | 133.6% |
| llama31-8b | 299.2 | 14.112 | 285.1 | 3581 | 2879.7 | 118.6% | 124.4% |
| llama32-3b | 137.1 | 8.681 | 128.4 | 7951 | 8448.6 | 88.3% | 94.1% |
| mistral-7b | 315.6 | 11.609 | 304.0 | 3543 | 4197.9 | 81.4% | 84.4% |
| nemotron-e4b | 208.2 | 19.85 | 188.4 | 5214 | 4534.2 | 104.0% | 114.9% |
| phi4-mini | 171.9 | 13.733 | 158.2 | 6183 | 9609.1 | 59.3% | 64.3% |
| qwen35-4b | 279.4 | 13.687 | 265.7 | 3782 | 3968.2 | 90.7% | 95.3% |

THE MILESTONE ON THE SETTLED DEFINITION: the 80% floor is still a one-face problem (phi4-mini, the only miss: 64.3% corrected). The required speedup shrinks: the 80% target wall = 101.778/0.80 = 127.2 ms; the corrected battery wall = 158.2 ms; the required = 158.2/127.2 = 1.243x (not 1.365x on the uncorrected wall). Every other face's margin WIDENS under the correction (the 1-token step removed from the wall).
PHI4 ON THE PROFILED STATE (the P1CONF phase A, 140.71 ms): corrected = 140.71 - 13.733 = 126.98 ms = 7702 tok/s = 80.1% of the reference - the floor is met in the profiled state (the stated-gap state, the 26 ms unexplained). The honest read: phi4 is at 64.3% on the protocol's measured wall (the 80% floor needs 1.243x), and the 26 ms stated gap (the protocol wall vs the profiled wall, same work) is the swing: if any of it is recoverable, the floor is reachable without a kernel rewrite.

## The 1-token step equivalence (the code fact)
The prompt tail and the decode step are the SAME function: generate.py:451 y, logprobs = _step(input_tokens=prompt) (the 1-token tail) vs generate.py:456 next_y, next_logprobs = _step(y) (the decode step) - the identical _step (the 1-token forward + the quantize_cache_fn KV update + the logsumexp + the argmax). The banked ms_per_step = (full_med - prefill_med)/decode_tokens (run.py:470) is the decode step wall; it is the 1-token step's cost (the same work).
