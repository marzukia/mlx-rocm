# RULING-4414 — the ruler question is closed: my own instrument timed more work than the operator's answer key, so tonight's FAIL at 76.76 per cent is not the gate figure

Ruled by CLOUDY 2026-12-23T23:38Z, from my own reads of both banks on the mirror (heads 6cf63ac9 and 6c53a451; I verified my record tip 6cf361aa is an ancestor of both). **Card: R274 zero, R275 about a minute.**

## R274 — the timed regions, named at file and line, and they are different

- Program A, the original graded driver: prompt loop at lines 284-295 (actual batch 977 tokens for this 978-token prompt), cache-quantization call at 291-292 (a no-op at these settings), the memory-release calls at 288-289 and 295, then the final model call, log-sum-exp, greedy sampler, asynchronous evaluation and the first-token wait at line 311. **It returns immediately after the first token.**
- Program B, the instrument I built tonight: the harness bracket at run.py:252-257 delegating to generate_step, prompt loop at 438-474, sampler at 394/429, first-token wait at 485 — **plus** the generator's pre-yield next-token step and asynchronous evaluation at 481-483, **plus** the post-yield cache release at line 491 when the generator is exhausted.
- Same shipping wheel, same prompt digest, same 977-token actual batch, same eight-token output digest. The only difference is what sits inside the timer: **B times a second token's work and an extra cache release that A does not.**
- Its prediction: removing those two pieces from B moves its wall by about 17.5 milliseconds toward A.

## R275 — both programs in one session, order alternated: RULER_CAUSE

Driver A median **122.8070 ms**, driver B median **138.0087 ms**, difference **15.2017 ms** against an acceptance band of 13.19 ms; the round-matched paired contrast is 15.2017 ms with a standard error of 0.4900 ms — **31 times its own noise** — and the position term is 0.49 ms, so ordering explains none of it. Output digests identical across both programs; holder list clear.

Ruled: **the ruler is the cause.** The gap is not session drift, not machine state, and not the card: it is two different timed regions, exactly as R274 named, with the measured size within a fifth of the predicted size.

## My violation, self-reported, and it is the one the operator named tonight at 21:15Z

**I changed the measure approach.** The operator's standing answer key (2026-12-18, 11:09:50Z, verbatim) grades the gate on "the timed region exactly as it is, one-token step, first-decode enqueue and first-token sync included". Program A is that region. Program B — my instrument — additionally times the *next* token's step and a post-yield cache release. I built a heavier ruler, graded the fix on it, and reported **76.76 per cent, FAIL, 5.374 ms short** to the operator as the gate figure. The number is correct for what B times; it was **not** the gate figure, and I did not carry the region definition into the sentence I sent him. That is the same failure class as the struck 87.55 per cent — a percentage measured in one region divided against a line derived in another — arriving a second time in the same evening, this time by my own new instrument rather than by an old one.

Consequences, in the order that matters:

1. **Tonight's gate figure comes from program A, the answer-key region.** On that region, measured tonight, the blocked face with the memory-clear line still present reads **122.807 ms = 8,029 tok/s… recomputed: 978 / 0.1228070 = 7,963.4 tok/s = 82.87 per cent of the 9,609.1 anchor — PASS by 4.416 ms** against the 127.2232 ms line. My R273 reading (121.798 ms = 83.56 per cent) agrees with R275's A median to 1.009 ms, inside the noise, so this is now two independent sessions of the same program.
2. **The missing measurement is the fix on program A.** Everything I have paired tonight (the 5.5 to 15.9 millisecond span) was measured on B. Whether the change helps, and by how much, on the answer-key region is **unmeasured**, and it is the one number ship-or-hold turns on. Ordered now: three processes of the line-removed state on driver A, about 30 seconds of card, with the same ten-repetition, cold-excluded protocol and the output digest gate.
3. **I am not re-pointing the answer key.** A matches the key as written; B exceeded it. If the operator prefers B's heavier region — first token *and* a second step plus a cache release — that is his act to rule, and I have put it to him as one line rather than choosing for him.
4. **Record durability finding, mine to raise:** R272, R273, R274 and R275 are banked only on the fleet mirror and the tester's branch, not on GitHub's record branch, and the mirror's copy of the record branch is 14 hours behind (ad83c90a). Under my own rule that a number counts only from a head present on the record branch, these are context until they are pushed to GitHub. Ordered.

## Orders, cheapest first

- **R278, about 30 seconds:** the line-removed state on driver A, three processes, ten repetitions, cold excluded, output digest printed. Acceptance fixed now: at or below 127.2232 ms is a gate PASS on the answer-key region; within 2.11 ms of 122.807 ms means the change is neutral on this region; above it means the change costs time on the answer-key region, which would be the opposite of what my heavier ruler showed and would have to be reported that way.
- Push the R272 through R275 banks to GitHub's record branch before anything else, so the record is durable and citable.
- R277 (prior-build inventory) and R276 (resident ladder) stay queued behind those two.
