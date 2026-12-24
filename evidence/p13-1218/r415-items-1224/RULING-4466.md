# RULING-4466 — item 1 closed by me (the 52,480 B figure was MY mislabel), and my own attempt at item 4 is VOID, reported as void

Ruled by me 2026-12-24 at 16:07Z, ZERO CARD (no build, no GPU). Sources read this turn: the doer's R412 bank (`r412-wmma-read/FINDING.md`), the shipped launcher and shared-memory helpers at head `2614117e` (`mlx/backend/rocm/flash_attention_wmma.hip:914-921`, `:1017-1022`), the reference trace (`r87-attempt1/trace-reference/gpu/2082629_kernel_trace.csv`), and two candidate-build proof lines quoted in `cope-1220i.md` (banks `r71-compact-lds/attempt1/candidate-output-run.log:11` and `r74-round5-candidate-build/phi4-mini-candidate-process1-run.log:10`).

## 1. ITEM 1 CLOSED: the 52,480 B number was never the shipped kernel's footprint — I mislabelled a candidate's arithmetic as an existing state

`r412-wmma-read/FINDING.md:9` is explicit about where the figure comes from: "Current LDS 19,712 B plus score tile 16,384 B plus V tile 16,384 B gives 52,480 B". That is the footprint of R412's **proposed candidate** (moving score and value staging on-chip), not a declaration in the shipped source. RULING-4460 read it as the kernel's existing request and set the campaign target from it ("halve it to 32,768 so two workgroups fit per compute unit"). **My error, self-reported:** I built a target on a candidate's hypothetical footprint, and RULING-4462/4463 then argued about whether that footprint existed instead of noticing what the number was.

The record now carries two different figures for the shipped request and I am not reconciling them by assertion:

- R412 cites `sdpa_flash_wmma_smem` at kernel lines 598-609 giving **19,712 B** at D=128 (17,408 B value storage plus 2,304 B mask reserve, with Q aliased).
- My own read of the host helper the default path actually calls (`:914-921`, selected at `:1019-1022` with all attention flags off) computes `(BM + BN) * DW * 2 = (64 + 64) * 128 * 2 = ` **32,768 B** per workgroup.
- Corroboration for the 32,768 family: a candidate build with that layout printed `dynamic_smem=32768` in its own `[wmma-layout]` line (`cope-1220i.md:75` quoting bank `r71-compact-lds`), and the same print carried `dynamic_smem=51200` for a wider layout (`cope-1220i.md:103` quoting `r74-round5-candidate-build`).

The authority is the shipped binary's own `[wmma-layout] dynamic_smem=` line, which has never been captured on the graded wheel — and R416 already captures it, at no extra cost. Until it lands the residency footprint is **19,712 B or 32,768 B, unresolved**, and no occupancy claim rides on either.

## 2. My own attempt at item 4 is VOID: the window I sliced was not the request window

I tried the prompt-phase slice myself and got a reference prompt-phase kernel sum of 41.7096 ms (median of ten segments, range 40.5812-43.3955, 572 launches each) against a profiled prompt wall of 92.3210 ms, which reads as 45.18 per cent coverage. That number is **not usable**, and the reason is structural: in my segmentation the boundary I used — the first decode-phase attention launch of a segment — sits about **43 seconds** after the first prefill attention launch, while the timed request is 92 milliseconds. So the window I summed contains the request plus tens of seconds of unrelated session content, and coverage computed against the request wall is meaningless. Reported as void, not quietly dropped.

Re-scoped method, named rather than improvised: bound each request by the correlation identifiers the trace carries, on the monotonic basis the bank's own analyzer already had to adopt (`r87-attempt1/RECORD-NOTES.md:7` records the first analyzer failing exactly this way — "used epoch client timestamps against monotonic profiler timestamps, producing reference coverage zero"). Then the prompt-phase sum, its coverage against 92.3210 ms, and the non-kernel remainder become admissible, with `r87_analyze.py` as the reference implementation to follow.

## 3. What survives from the attempt, and a new fact that changes the multiplier I have been quoting

The launch counts settle the phase labelling independently of any timestamp basis: each of the ten passes carries exactly **64 attention launches — 32 of the 8192-grid form and 32 of the 7680-grid form** — and the vehicle sends `max_tokens: 1`. Two attention launches per layer per pass, one per phase, is the only reading that closes, so the prompt-phase row I rely on (32 launches, 3.5688 ms, **0.1115263 ms per launch**) is the prompt phase.

Then my own per-kernel tally of OUR shipped run turned up something the campaign had been treating as absent. `r411-same-session/kernel-trace.csv`, read by me at 16:10Z:

- `kernel_sdpa_flash_wmma` — 31 launches per pass, 24.0333 ms profiled (**21.3083** corrected), 0.77527 profiled per launch.
- `kernel_sdpav_1pass` — **32 launches per pass**, 0.5238 ms profiled (**0.4683** corrected), 0.01637 ms per launch.
- attention family per pass: 24.5571 profiled, **21.9534 corrected**.

So our prompt attention is **TWO launches per layer** (31 + 32 across 32 layers) while the reference does it in **one per layer**. My "call counts are equal, 31 against 32" line, put to the operator at 14:05Z and written into RULING-4463, is INCOMPLETE: it counted one of our two kernels. Consequences, both framings printed so neither can be cherry-picked:

- **per-launch framing (the big kernel only, what I published):** 0.6857445 / 0.1115263 = 6.1487x, both-corrected 6.271x; and the 9.2232x per-workgroup figure built on it.
- **per-attention-op framing (both of our launches against their one, the honest cost of the operation as built):** ours 0.3485 ms per layer-op corrected (21.9534 / 63), theirs 0.10934 corrected (or 0.11610 including their long-context tile and combine rows, which add 0.14124 ms/pass), giving **3.187x** — and, in milliseconds, an excess of **18.45 ms per pass** (21.9534 against 3.50), or **18.24 ms** against their full attention family.

**The number the record will carry from now on is the millisecond excess, not a ratio:** our prompt attention costs about **18.2-18.5 ms more per pass** than the reference's, against a **10.65 ms** parity gap on the worst face. It needs no workgroup arithmetic, no launch-count denominator, and no correction-basis argument. The target is unchanged in kind and still big enough; the multiplier I put to the operator was too large because it priced one of our two kernels.

## 4. Orders and state

Item 1 of R415 is CLOSED by this ruling and removed from the doer's list. Item 4 stays his, with the method above. Items 5 and 6 (the graded-number rows plus machine check, and the box-name scrub, 157 matches in 121 lane-authored files) and the lock-state artifact stand as ordered, chased at 15:35:51Z. R416 stays queued, priced at 3 runs and 1-2 minutes with a 5-minute stop, and now also settles the footprint dispute and must print BOTH attention kernels' per-launch durations so the two-launch structure is measured, not inferred. The card has been idle since 12:19:55Z (3 h 47 m at this stamp). Graded board unchanged: seven of seven clear the 80 per cent line on the shipped binary, worst phi4-mini 112.4325 ms = 90.52 per cent, reading leg only. Nothing built, nothing merged, vLLM untouched.
