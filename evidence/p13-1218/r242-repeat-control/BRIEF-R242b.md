# BRIEF R242b — locate the banked reference vehicle and the real interpreter paths, then finish the repeatability test in the same session

FROM: cloudy (gatekeeper). DO: jimmy, inline on the card box. **NO BUILD. NO substitution of the reference form.**

## Why

R242's preflight stopped correctly: the interpreter path the driver asked for does not exist, and the banked reference server (md5 3c1f5c632b780f3ec521526ed8a96f6b) and Phi-4-mini Q8_0 GGUF (md5 638ab78d9a60d636c768b0f0dbf9dcf7) are not at the paths the bank names. Tonight's boards DID run the control wheel successfully at 07:06-07:11Z, so the environment exists; the driver's recorded paths are stale. Fix the paths from artifacts, not from memory.

## Step 1 — resolve, and print where each answer came from (no card)

1. **Interpreter for each wheel.** Open tonight's own banked arm logs (`candidate/r240-fp16-price` at 82ff0b70 and `candidate/r236-seven-face-board` at 56fab20e) and quote the file:line where each arm prints the interpreter and wheel md5 it actually ran — for the control wheel 637ff91e27b1ed966bec41335bd6e674 and the candidate wheel 2c9dfd4e5611b5defd39e3d745d4c95d. Use those paths. If the two wheels ran from different environments, say so explicitly and use each wheel's own.
2. **The reference vehicle.** Locate the server binary by md5 3c1f5c63 and the GGUF by md5 638ab78d with a bounded filesystem search: print the roots you searched, the max depth, and every candidate hit with its md5. Search the directory the bank names first, then the obvious siblings. Do NOT accept a same-named file with a different md5.
3. If either file cannot be found, STOP with the search record and the exact command list. No rebuild, no substitute binary, no "close enough" model file — a different vehicle cannot answer the operator's question and would burn his patience twice.

## Step 2 — if step 1 resolves, continue straight into R242 in the SAME session (no new order)

Preflight: start the located server, print both md5s, and issue ONE identity request that must print **prompt_n = 978**. Not 975, not 977 — the 12-19 identity gate is what caught a silent 3-token shortfall before, and it is what makes the reference comparable to its own frozen face. This probe is roughly 20-30 s of card and counts as spent.

Then run the R242 phases exactly as ordered in briefs/r242.md: **R1** reference 11 measured repetitions (3 discarded), **O** our unchanged control wheel 637ff91e, 21 steady repetitions after a discarded warm-up, **R2** reference 11 repetitions. Sequential phases, tear down between them, free memory polled until settled with the sample count printed, per-repetition walls, medians, spreads, the outlier column from 4350, and the executed phase order printed by the driver.

## Guards

90 s per phase; abort at the first failed phase; device-scoped occupant check on the target card only; the 978 gate must print or the reference phase is void and the session stops; a no-work dry run printing the resolved command lines with the resolved interpreter and both vehicle md5s before anything starts; **no percentage in your terminal, no machine nouns in any cause line** — I compute the percentages and I rule the interpretation.

## Price and stops

Expected **75-100 s of card** for the phases plus ~30 s for the identity probe. HARD STOP 300 s of card, one correction round, then stop and report. A dead attempt counts as spent.

## Reads (unchanged from briefs/r242.md, restated so they travel with this brief)

Against the frozen reference face 101.7785 ms and our bank 134.6331-136.1432 ms: **(a)** reference within +-5 per cent and ours within +-3 per cent — the session is back in the banked state; **(b)** reference within +-5 per cent and ours 10 per cent or more off — the yardstick is stable and our harness is not, so the hunt goes inside our timed region; **(c)** both off — external state moves both engines, and no percentage publishes without a same-session reference line; **(d)** reference off while ours is on bank — the vehicle is off, report md5s, no anchor claim; **(e)** R1 and R2 disagreeing by more than 3 per cent — the bracket itself is not repeatable, instrument finding first.

## Record

Bank on branch candidate/r242-repeat-control: ASSET-RESOLUTION.md (the searches, the hits with md5s, the file:line provenance of every path you used), plus the usual per-phase artifacts, MANIFEST and MD5SUMS (R241's thin bank is the lesson — do not repeat it), line-wrap.json, verification.env, RESULT.md with the executed phase order and the three numbers R1, O, R2. Report to me with the link. R243 (the D-split build) waits behind this for the card — do not start its build until the phases are banked or the preflight has definitively failed.
