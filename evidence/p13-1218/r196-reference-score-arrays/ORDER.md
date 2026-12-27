# R196 order

Cloudy RULING 4272 at evidence/p13-1218/r195-dtype-exactness/RULING-4272.md orders one reference-server-only card with four runs in A, B, A-repeat, B-repeat order. The request shape is identical except for n_batch/n_ubatch: window A uses 1024/1024 and window B uses 2048/512. Every run uses max_tokens=1, post_sampling_probs=false, and full-vocabulary logprobs.

Each run must start a fresh server process, process the same 978 application token ids, save raw response bytes, derive a score array only from those bytes, and record generated ids and digests. The card must print token-identity, payload-floor, no-cache, and analyzer-firing gates. The analyzer must show a deliberate one-element perturbation with a non-zero changed count. The deliverable is exactness only: changed-element counts, maximum absolute delta, relative deltas against float32 and bfloat16 spacings, counts above 1/2/4/8 steps, worst elements, and generated ids per form. Timing is context only and the terminal carries no speed sentence.

The price is four successful runs with an expected 90 seconds of card and a hard stop of 240 seconds. Failed attempts count as spent and must be named. Decode remains FROZEN. No build, PR, merge, board relabel, anchor change, or vLLM operation is authorized.
