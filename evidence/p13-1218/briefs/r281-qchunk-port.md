# R281 — port the reused-Q-chunk gain onto the shipping source and price it on the operator's region

Ordered by CLOUDY 2026-12-24T00:3Z under RULING-4417 §4. **Launch only after R279's terminal lands and I have banked my ruling on it** — single holder on the card (C22). Owner of the launch: JIMMY.

## Why this one and not the bigger numbers

R280 found seven measured attention gains absent from the shipping source. Three of them (17.18 / 15.51 / 11.92 ms) move the generated answers and are blocked behind the operator's pending accuracy ruling — they are not ours to ship on my say-so. R168 is the one absent gain with **two same-sign paired rounds (6.3172 ms and 6.6060 ms) and the graded output preserved** (`adc48af7…` in its banks). It is a built positive, so this is a port, not an experiment.

## Step 1 — the port (build, no card)

Apply the reused-Q-chunk change from commit `302af976edfd968fb74879b793f2ef7651f8d93a` (`mlx/backend/rocm/flash_attention_wmma.hip:181-184, 239, 284, 649-650`, the `REUSE_Q_CHUNK` branch) onto the shipping source head `25fb6c5091e9fed0d2beae8a1b774bba15e55cca`. Applied code commit on the lane branch — no `.patch` files. Build it, and print in the same log: the build START and DONE stamps, the resulting library md5, and the **compiler's actual** register and shared-memory numbers for the changed kernel before any timing runs (tonight's R272 lesson: my paper budget said 178 registers, the compiler said 195; a paper budget is not a gate).

If `git apply --check` fails, say so and stop: the re-author costs more than the candidate is worth until I rule on the conflict (the 12-20 rollback-cost finding).

## Step 2 — correctness pre-flight (untimed, no percentage, no wall)

Run the changed library once on phi4-mini and print the eight-token output digest. **It must equal `adc48af7fc0a03dc61fd2322b23ee53bd6b0a3f47bb8be235a6fc271d7e83c15`.** A moved digest ends the run there: that is an accuracy-ruling item for the operator, not a speed candidate, and no timing round is spent on it.

## Step 3 — the paired measurement (about 70 seconds of card)

One session, single holder, region A (the frozen r115 driver, md5 `827fc065c4d507d7549af16a45b98846`, generation attached, max_tokens=1, first-token wait inside the timer), 10 repetitions per process, cold excluded, one result file per process:

- reference yardstick at the start and at the end (the frozen server and GGUF, free memory sampled until settled) — the same phases as R279, because an absolute number from a session without a yardstick gets no gate verdict,
- candidate arm (the ported build) and control arm (the same-wheel shipping build, flag off), **3 processes each**, order alternated, positions printed,
- per process: the library md5, the resolved state, the prompt sha256 and the token count actually processed, every per-repetition wall with the unit named, allocation-failure delta and free bytes per repetition, the eight-token digest, deaths named and counted, session START/DONE plus `active_card_elapsed_s`.

## Reads, fixed before any number lands

- The contrast is judged against the **untouched (control) arm's** between-process spread; both standard errors print (C23). Paired gain at or above 4 ms with graded-identical output → this becomes the next pull-request candidate for the operator, reported against the 80 per cent line and against parity, never as a percentage of our own history.
- A gain inside its own band → branch item: banked, no pull request (net-zero and sub-bar changes do not earn a PR).
- Output moved at any size, or the digest gate failed at pre-flight → it is an accuracy-ruling item and goes to the operator labelled that way; no speed sentence.
- Yardstick moved more than 1.5 ms from the noon pair → label the session SESSION_SHIFT, quote only the paired contrast, and tell me before you publish a median.
- Three medians in an arm disagreeing by more than 2.11 ms → that arm prints UNRESOLVED with its spread and gets one repeat, not a quote.

The doer prints **no percentage and no pass/fail word**. I compute them.
