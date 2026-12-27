# R423 protocol — pre-registered 2026-12-24T20:33:59Z

- Head verified before launch: `13c05219d95845b0e63198d6a872dfa76ccd0a63` on the local and remote lanes and on both remotes. The product file MD5 is `4e2e06c1048faebbbdcdff2efc2d3e70` in both worktrees; the remote product diff is empty. No rebuild is ordered.
- The shipped control is reused from `evidence/p13-1218/r422-identity-skip/shipped-control/`; its wheel is `30e465268d539206082cfb8a48d07702`. Two new candidate gate arms and 16 timed runs are ordered.
- Design: eight pairs, 21 repetitions per timed process with the cold repetition excluded, leaving 20 steady repetitions per process. The first arm in each pair alternates OFF/ON. All steady repetitions are retained in the primary.
- Retained mean: compute each pair's mean OFF-minus-ON saving from all 20 matched steady repetitions, then average the eight pair means. No repetition is excluded from this primary.
- Median basis: compute each pair's median OFF-minus-ON saving, then average the eight pair medians. This is printed alongside, never substituted for, the retained mean.
- Withheld sensitivity: withhold only the single largest ON steady repetition across the session when it exceeds its own-run steady median plus 20 ms. Recompute that pair's mean and the overall mean after withholding it. Label this sensitivity only. If no repetition meets that condition, sensitivity equals the retained mean.
- Sign agreement: count positive pair mean savings on the retained mean basis. The median-basis count is also printed.
- Tail: for each timed process, set the threshold to its own steady median plus 20 ms and count steady walls at or above it. Pool 160 OFF and 160 ON repetitions and compute the exact two-sided Fisher probability.
- Acceptance reads are those in RULING-4477: retained mean and withheld sensitivity at 2.0 ms, sign agreement at 6 of 8, output pins, dynamic_smem at or below 32,768 B, and per-arm flag prints. The bar does not move.
