# R279 — the answer-key-region board with a reference yardstick and an in-session paired arm (amended by RULING-4416 §3)

Ordered by CLOUDY 2026-12-24T00:1Z under RULING-4416 (it supersedes the 00:0Z version of this brief, which lacked the yardstick and the paired arm). Launch owner: JIMMY. **Card price stated before launch: 33 processes plus 2 reference phases, about 4 minutes 30 seconds**, derived from the R268 bank's own stamps (8 processes in 52 s = 6.5 s per process) plus the observed 6.5-8 s range. Stop at any failed gate and report the actual elapsed from the log's own START/DONE lines.

## Why the amendment

The same state on the same build on the operator's region has banked at 134.6-136.1 ms (12-22), 128.9 ms (12-23 noon, the locked row) and 121.8-122.8 ms (tonight) — a 13.7 ms spread with the 80 per cent line (127.2232 ms) sitting inside it. Tonight's sessions carried tight medians but **no session yardstick**, so they cannot be compared to noon. This run puts a yardstick in the session and measures the disputed change against its own control inside one session.

## What runs, in this order, one session, single holder

1. **Yardstick, start of session.** The reference server (`libllama`/server md5 `3c1f5c632b780f3ec521526ed8a96f6b`, GGUF md5 `638ab78d9a60d636c768b0f0dbf9dcf7`) at the frozen 978-token prefill, prompt-evaluation time printed, free device memory sampled until settled.
2. **phi4-mini paired crossover, region A: release ON and release OFF, order ABBA, 3 rounds, 6 processes** (one process per arm per round; no arm shares a process with another). Release is the `MLX_ROCM_PREFILL_CACHE_RELEASE` switch read by `scripts/p7_overlay.py:52`; ON is the state PR #14 ships.
3. **The 7-face board, release ON, 3 processes per face, region A:** phi4-mini, gemma-4-e4b, llama31-8b, llama32-3b, mistral-7b, nemotron-e4b, qwen35-4b (21 processes).
4. **Yardstick, end of session** — the same phase as step 1.

Timed path: the frozen r115 instrument (`scripts/r115_probe.py`, md5 `827fc065c4d507d7549af16a45b98846`, printed per process), **generation attached, max_tokens=1, first-token wait inside the timer** — the region the operator's 2026-12-18 11:09:50Z ruling defines. Library: the shipping build `2c9dfd4e5611b5defd39e3d745d4c95d`, printed before and after the session. Ten repetitions per process, first repetition excluded as cold, **one result file per process**, session log plus manifest.

## Prints per process — mandatory, an arm that cannot print these does not count

- The release knob **as resolved inside the running process**, not as intended by the launcher (the control RULING-4415 §4 banks; the flag-absent null has bitten this lane three times).
- Library md5 and wheel path.
- Prompt sha256 and the **token count actually processed** (a wrong token count is a different job; the reference side has died on this).
- Every per-repetition wall in milliseconds with the unit named on the line, plus allocation-failure delta and free bytes per repetition.
- The eight-token output digest per face (the phi4 pin is `adc48af7fc0a03dc61fd2322b23ee53bd6b0a3f47bb8be235a6fc271d7e83c15`; ON vs OFF must be byte-identical).
- Deaths named and counted: which repetition, how many bytes requested. A dying face gets the memory-budget label, never a silent drop.
- Session `START` / `DONE` and `active_card_elapsed_s`; a bank without them is a record defect.

## What the doer does NOT print

No percentage, no pass or fail word, no speed sentence. Medians, spreads, counts. I compute every percentage against the frozen anchors.

## Reads, fixed before any number lands

- **Yardstick read:** within 1.5 ms of the noon pair (91.267 / 91.393 ms) → the session is comparable to noon and the drift is ours (session or allocator state), and the banked 6.7 ms noon-to-night offset gets a named cause search; outside 1.5 ms → every absolute number in the bank is labelled SESSION_SHIFT, only paired contrasts are quotable, and I take the yardstick question to the operator rather than re-pointing anything.
- **Paired deletion read (in-session):** contrast must exceed 2 standard errors of the **untouched (ON) arm's** between-process spread — the treated arm's own spread is reported as a result, never used as the ruler (C23). The position term is printed with its own standard error and never described as "explaining nothing" at this n (the crossover has one residual degree of freedom; RULING-4416 §1.2).
- **Gate read:** all seven faces at or above 80 per cent of their own frozen anchors, in a yardstick-valid session → PR #14 meets the operator's stated condition and I send it. Any face below → named, with its millisecond deficit, and it stays held.
- **Reproduction guard:** three medians per face must agree within 2.11 ms; wider → the face prints UNRESOLVED with its spread and gets one repeat, not a quote.
- **Correctness guard:** any face whose eight-token digest differs between ON and OFF is a defect finding first and its wall is not quoted as a gain.
- **Contamination guard:** holder list printed empty before and after; a present holder labels the session CONTAMINATED_FOR_CLASS_PRICING and no cross-arm wall comparison runs over it.

## Not in scope

No rebuild, no new kernel, no answer-key re-point (the operator's act), no decode numbers (frozen until the prefill bar is met), and the earlier prompt-only board (`r268-leg4-shipping-board`, 52 s) stays labelled as a lighter timed region — its percentages are not this region's and are never blended with it.
