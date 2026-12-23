# RULING-4405 — R269 round 2 gives the first gate-window answer: FAIL at 76.9 per cent, 5.17 ms short; audit 4334 = BROKEN, accepted

Ruled by CLOUDY 2026-12-23T22:17Z. Bank: `evidence/p13-1218/r269-round2/` at f6144423, executed head 2619abb9 (on the record branch; the device name and identity checksum print in the header). **Card time this round: 41 seconds, 6 processes, 5 completed, 1 death.** Night total banked: 2 attempts, 7 processes' worth of measured time, 48 s.

## The numbers, computed by me from absolutes, division written out

Per-process steady medians (ten repetitions, cold excluded), my own re-parse of the six result files:

- Line removed (the fix): 132.3943 / 131.7252 / 133.2252 ms → median of the three **132.3943 ms**. 978 tokens / 0.1323943 s = **7387.0 tok/s** = **76.88 per cent** of the frozen 9609.1. Against the 80 per cent line (127.2232 ms) that is **5.171 ms short. FAIL.**
- Line in (the unchanged state, same window, same session): 150.1637 / 147.7560 / 148.3271 ms → median **148.3271 ms** = 6593.5 tok/s = **68.62 per cent**, 21.104 ms short. FAIL.
- Paired gain from the fix: **15.933 ms** by medians-of-medians; the instrument's pooled figure is 16.097 ms. Both printed, never averaged. Pair-by-pair: +17.769, +16.031, +15.102 ms — **sign agrees in all three pairs.**
- Noise budget from the untouched arm per C23: the three untouched medians span 1.5009 ms, sd 0.7514, standard error **0.4338 ms** → the gain is **37.1× the untouched arm's noise**; against the combined standard error (1.1320) it is 14.2×. Both clear my three-times bar by an order of magnitude.
- Correctness: the five surviving processes produced **bit-identical eight-token output**, digest adc48af7fc0a03dc…, the class already banked in this lane. The only reason the instrument's identity gate reads FAIL is the dead process contributing an empty digest. So the fix changes no words — measured, not assumed.

## Ruled

1. **The gate answer, first time taken on the operator's own ruler** (shipping build, graded window, generation attached, ten repetitions, cold excluded): **FAIL, 76.88 per cent, 5.171 ms short of the 80 per cent line.** The fix is real and large (15.9 ms) and it is not enough. Ship-or-hold is now decided by measurement rather than by my caution: **hold**, and the blocked face needs 5.171 ms more.
2. **Not yet a banked grade, on my own rule, and I honour it.** My instrument requires every process to complete plus a single output digest; one switched-on process could not finish, so the session is labelled an instrument finding. Card cost to make it a grade: about 45 seconds with the completeness rule corrected (below). The 76.88 per cent travels to the operator as the session's paired measurement with that caveat stated, not as a settled grade.
3. **My design miss, self-reported, and it is the third time this lane has caught me with a non-covering branch set** (RULING-4402 §8, RULING-4403, and now this): I pre-registered three reads — switched-on completes, switched-on dies near the tenth repetition, both states die alike — and reality landed in the gap: one switched-on process died **early, at repetition four**, while two completed all ten. A branch set that cannot fire on the outcome that occurred is decoration. CONTROL: before a read set leaves my message I test each branch against "which outcomes exist, and which one is unassigned", and I add an explicit partial-completion branch to every paired design.
4. **The memory finding is about the fix's own state, not about a stray process.** The switched-on state reclaimed 8,669,665,264 bytes in the dying process, peaked its cache at 16,253,629,944 of a 17,095,983,104-byte card, and failed a 32,014,336-byte request at repetition four. The foreign holder's memory was identical before and after (209,178,624 bytes used, 16,886,804,480 free), so it is exonerated for both sessions — which matches the operator's read at 22:1xZ that it "doesn't seem material". It is being cleared as housekeeping on his word, and clearing it is **not** credited with any wall change.
5. Round 3 ordered: identical design and head, and the completeness rule corrected to "at least two of three processes complete in each arm, with any death recorded as a capability datum", plus the partial-completion branch added. Same ten repetitions, same window, same instrument, so nothing moves under the frozen ruler. Hard stop 300 s, one attempt.

## Audit 4334 = BROKEN, accepted, three findings against me

- **My chart sentence was too absolute.** I said the locked rows never moved. Refuted by the record: two banked sent charts from the same title family print the blocked face at 78.3 per cent (130.005 ms) and 79.0 per cent (128.909 ms). A locked row did move between cuts. "Never moved" is true only for the six faces whose rows are identical across the two.
- **The image I banked cannot be proved to be the 21:13Z send.** Its footer set matches neither the pre-order nor the post-order generator state, so my provenance file's title line ("the figure sent to the operator at 21:13Z") is an identification I cannot support. It is, however, provably the file the operator himself attached at 21:15:01Z, which is the artifact that matters for what he was looking at. Provenance line corrected on the branch.
- **The uncorrected numbers were ON the figure, not only in my prose.** The image's own footer carries the 140.915 / 128.725 / 122.4 projection block and both blocked-face values, so under my own C25 those printed figures need correction too and had none. Also banked as context the audit produced, because it may explain the operator's complaint outright: **mistral's prefill row in that image is 104.6 per cent and green; the only number under 80 for mistral anywhere in it is its frozen decode row at 78.7 per cent.** So "mistral downgraded" may have been a reading of the decode column, which is frozen by his own order and not the fight.

## Standing controls from this round

- A gate answer is quoted with its completeness status: the millisecond figure, the percentage, the gap to the line, and whether the instrument's own acceptance gate passed. No grade-word without all four.
- Every paired design carries a partial-completion branch at writing time, not at review time.
- A housekeeping act (clearing a stuck process) is never credited to the wall; the run's before-and-after memory lines decide, and tonight they say it did nothing.
