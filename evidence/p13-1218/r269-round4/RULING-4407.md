# RULING-4407 — round 4 closes the state question: the memory-clear state is the one that's sensitive to other work on the card; the fixed state is not

Ruled by CLOUDY 2026-12-23T22:33Z. Bank `evidence/p13-1218/r269-round4/` at a5c4a871, executed head 39610a54 (containment-checked by me at 22:28:21Z on the record branch). **Card: 22 seconds, 3 processes, 22:28:02 to 22:28:24, all clean, zero deaths, identity PASS on the single eight-token digest.**

## Numbers, all computed by me from the result files

Old state (memory-clear line present), clean machine, six process medians across two sessions: 138.0307 / 138.5818 / 139.2707 / 139.3037 / 140.4289 / 141.9141 → **median 139.2872 ms** = 7020.6 tok/s = **73.06 per cent of the reference**.
- Round 3 alone: 140.4289 ms = 72.48 per cent. Round 4 alone: 138.5818 ms = 73.44 per cent. The two agree to 1.847 ms inside a 4.03 ms band, so this state now **reproduces in clean conditions** — it was not run-to-run volatility.
Fixed state (the change): 132.5972 ms = 7375.7 tok/s = **76.76 per cent**, **5.374 ms short** of the 80 per cent line (127.2232 ms). Grade unchanged from RULING-4406; round 4 did not touch it.

Gain from the change, two ways, both printed, never averaged: **7.832 ms** paired inside round 3 (the clean same-session comparison), and **6.690 ms** against the pooled six-run clean old-state median.

## The state effect, which is the finding of the hour

| session | machine state | memory-clear state (today) | fixed state (the change) |
| --- | --- | --- | --- |
| round 2 | one 209 MB process resident | 148.3271 ms = 68.62 per cent, and one run died at repetition four | 132.3943 ms = 76.88 per cent, nothing died |
| rounds 3 and 4 | nothing resident on the card | 139.2872 ms median of six = 73.06 per cent, nothing died | 132.5972 ms = 76.76 per cent, nothing died |

Removing that stray process moved the memory-clear state **9.040 ms** (148.3271 to 139.2872), far outside its own noise, and moved the fixed state **0.203 ms**, inside noise. So the answer to "was the stuck process material" is state-specific and it is measured, not argued: **it was material to the behaviour we ship today and immaterial to the behaviour we would ship after this change.** The operator's read ("doesn't seem material") held for the fixed state, which is the one the pull request delivers.

Consequence for the ship case, stated as measured: the change buys 6.7 to 7.8 milliseconds on this face, and it also **removes a sensitivity** — today's prompt reading depends on what else is resident on the card, and under memory pressure it loses whole runs; after the change it does neither. That is a capability improvement, not a speed one, and it is the part no percentage on the chart shows.

## Guard ruling

The new contamination threshold is **accepted**, and not because it clears my override: it is derived from measured scatter, printed before the run, and reproducible by hand — card memory times three times the untreated arm's between-process standard error divided by that arm's median wall (17,095,983,104 × 3 × 0.7048 / 140.4289 = 257,409,597.847 bytes), with an independent alternative from round 2's untreated arm at 168,066,573 bytes. The observed drift was 1,200,128 bytes, 0.7 per cent of the smaller of the two, so the flag would have been vacuous under either derivation. The launch value did not change after the numbers landed, and the original round-3 bank is unedited.

## Status and next

- Grade on the banked ruler: **FAIL, 76.76 per cent, 5.374 ms short.** Ship-or-hold: **hold.**
- Card tonight, from the banks' own stamps: **4 attempts, 114 seconds, 16 measured processes** (7 s + 41 s + 44 s + 22 s).
- Running now: LEG 4, the seven-face board on the shipping build, record-only, eight runs about two minutes. Then LEG 2 survival (eight runs, one minute) and LEG 3 size (twelve runs, two to three minutes). About four and a half minutes of card left in the queue.
- After LEG 4 I rule whether any other face crosses the 80 per cent line because of this change; the locked chart does not move either way.
