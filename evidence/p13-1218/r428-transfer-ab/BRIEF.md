# R428 transfer A/B brief

- Authority: Cloudy RULING-4482, ordered 2026-12-24. This is a Cloudy-ordered diagnostic; no additional operator tap is required.
- Source: `/var/tmp/r424-lane3` at `88bccd9fb5fd575242236bd992eeb91e15114faf`; library MD5 `bcef4da3ccaaac8b82aa09d71307c2d0`. No build is ordered.
- Design: phi4-mini, llama31-8b, qwen35-4b, and mistral-7b; three pairs per face; 24 timed runs. Each arm has 11 total repetitions, one cold repetition excluded and 10 steady repetitions retained. The first arm alternates OFF/ON within each face. One GPU lock covers the session.
- Switch truth: ON exports `MLX_FA_IDENTITY_SKIP=1`; OFF unsets it. `MLX_FA_IDENTITY_COUNTER`, `MLX_FA_RESCALE_ABLATE`, and `MLX_FA_V_DOUBLE_BUFFER` are unset. Every arm log must print the expected flag and identity-skip summary; the parser sums skipped, executed, and total chunks and requires OFF skipped=0 and ON skipped>0.
- Output gate: the proven probe generates eight tokens and records logits for every arm. Require count=8, nonempty stream and logits digests, and matching OFF/ON output digests within each pair.
- Primary statistic: for each pair, compute the mean of the 10 repetition-matched OFF-minus-ON differences; overall gain is the mean of the three pair means. Print pair SEM across the three pair means before any bar comparison. The untouched OFF between-process SEM is the sample SEM across the three OFF arm means.
- Acceptance: per face PASS only when gain is at least 2.0 ms, gain is at least three untouched-OFF SEMs, all three pair means are positive, every arm and output gate passes, and gain is not below `-3 * paired SEM` (no regression beyond the paired band). Median-of-pairs is secondary context.
- Price: approximately 3 minutes of card; hard stop 900 seconds. No build, no PR head move, no merge, and no vLLM touch.
