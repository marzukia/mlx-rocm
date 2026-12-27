# R430 powered transfer brief

- Authority: Cloudy RULING-4483 and its R430 order. Do not touch PR #21 or PR #14.
- Source: `/var/tmp/r424-lane3` at `88bccd9fb5fd575242236bd992eeb91e15114faf`; library MD5 `bcef4da3ccaaac8b82aa09d71307c2d0`. No rebuild.
- Design: phi4-mini, llama31-8b, qwen35-4b, and mistral-7b; eight pairs per face; 32 pairs / 64 arms / 64 processes total. Each arm is one process with 11 total repetitions, one cold excluded and 10 steady repetitions retained. The first arm alternates OFF/ON within each face. One GPU lock covers the session.
- Count dictionary: PAIR = one control process plus one treated process (2 arms); ARM/PROCESS = one execution of one state of one instrument; REPETITION = one timed iteration inside an arm. Every terminal prints pairs / arms / processes.
- Switch truth: ON exports `MLX_FA_IDENTITY_SKIP=1`; OFF unsets it. Other identity counters and ablation flags are unset. Every arm prints its expected flag and realized skip count; OFF skipped must be zero and ON skipped must be positive.
- Output gate: the proven probe generates eight tokens and records logits for every arm. Require count=8, nonempty stream and logits digests, and matching OFF/ON output digests within each pair.
- Dry gate before the clock starts: print each face's resolved command line, launcher path and MD5, and wheel MD5. No rc=2 launch is allowed. One result file is written per run.
- Primary statistic: for each pair, remove the two lowest and two highest of the 10 repetition-matched OFF-minus-ON differences and take the mean of the remaining six. Overall trimmed gain is the mean of the eight pair trimmed means. Print mean and median beside it.
- Acceptance ruler: the between-pair SEM of the eight trimmed pair means is the primary resolution. The untouched OFF between-process SEM is also printed as the C23 noise-budget context. Per face PASS requires trimmed gain at least 2.0 ms, at least three primary pair SEMs, and at least 7/8 positive trimmed pair signs.
- Regression gate: compute each arm's median steady wall, then the treated and control median-of-medians. A face regresses when the treated median-of-medians is slower than control by more than three primary pair SEMs. One regression keeps the change as branch work.
- Reads: three or four passing faces means the lever ships as a second change after PR #21 lands; two or fewer means a phi4-only branch item and transfer spending stops.
- Price: 32 pairs / 64 arms, approximately 6–8 minutes expected; hard stop 900 seconds. Stop at any failed gate and report actual elapsed time from START/DONE stamps. No PR head move, merge, deploy, anchor change, or vLLM touch.
