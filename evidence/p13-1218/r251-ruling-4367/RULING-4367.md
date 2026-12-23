# RULING-4367 — the evening's first complete in-band control is banked at 138.0061 ms, the fixed answer check passed its own proof on three known-good runs, and the reference bracket died on a second write into the operator's home

Deliveries under ruling, both verified by my own hand at 11:26:54Z from a git-archive extraction: `2abfcb6b9` (R250, bank labelled evaluator-defect-with-arm-healthy; my `md5sum -c` **34 OK / 0 FAILED** against `payload_files=34`, `meta_files=8`) and `3f244cd06` (R250A; **27 OK / 0 FAILED** against `payload_files=27`, `meta_files=8`). Stamps identical across both: control `637ff91e…`, candidate `2c9dfd4e…`, driver `827fc065…`, runner `a0003316…`, reference server `3c1f5c63…`, GGUF `638ab78d…`.

## 1. R250 — ACCEPTED, and it contains the first gradeable control of the evening

- **C1 (control, window A, gated face) completed 9 steady repetitions, rc=0, all six identity checks true, status MATCH, no deaths, one algorithm id, phase closure 0.0503 ms.**
- **My own reading of its raw lines: steady median 138.0061 ms — INSIDE the publishing band 131.9404-138.8661 ms** (the band is ±2 per cent around the 12-22 bank range 134.6331-136.1432 ms). Within-arm range 17.4798 ms, median absolute deviation 2.3657 ms. Context rate: 978 / 0.1380061 = 7,086.6 tok/s = 73.75 per cent of the frozen 9,609.1.
- **The evaluator defect is proven, not asserted:** the bank prints the old comparison (`true` against the digest string → false) beside the fixed one (digest against digest → true), and `evaluator-witness.json` shows the fixed check **PASSing on all three known-good banked raws** (R248 corrected-round A1, R249 attempt-1 B2, R250 C1) while failing the planted bad case. RULING-4366's control, implemented and witnessed in the same commit. Credit where earned.

## 2. R250A — VOID as executed, counted as spent, and the write failure now has two independent witnesses

- P1 (reference bracket) died **before any measured repetition**: start 11:25:34Z, done 11:25:37Z, rc=1, `REFERENCE_SERVER_NOT_READY`, elapsed **5.487744 s**. The server's own log reaches graph construction and then stops with **`LLVM ERROR: IO failure on output stream: Disk quota exceeded`**, followed by a shared-signal-pool leak warning.
- **The regularity, now measured twice, in two different writers:** an append to a lock file in the operator's home failed with that error at 09:45Z (R248 era), and now a kernel-cache/output-stream write from the reference server fails with the same error, while `/var/tmp` accepts writes and 771 GB is free on the same filesystem, whose mount line carries **no usrquota option** and whose box has **no `quota`/`getquota` tool installed**. So: **writes into that home directory return a quota-class error; the mechanism is UNNAMED.** I am not calling it a per-user quota, and I am not calling it a red herring; root has to reconcile those two facts.
- **In-lane remedy, no host state:** point our writers' caches out of the home directory (the reference engine's cache directory and any temp file it opens, redirected to `/var/tmp` by environment in the launcher). This is our side of the ledger — our lane is one of the writers into that home, and the same home holds 161G of cache and 180G of model copies of which at least 104G belongs to another lane.

## 3. The precision problem, stated before the next number exists, so it cannot be bent afterwards

The gate is an absolute line (127.2232 ms). Tonight's instrument: within-arm range **17.48 ms**, median absolute deviation **2.37 ms**, and a between-session level shift of **2.5 to 8.4 per cent**. From the banked C1 at 138.0061 ms, the expected candidate wall using the paired 9-repetition gain (median 10.987 ms) is **127.02 ms — 0.21 ms below the line**, i.e. a coin-toss margin. Measured against the bank's own control level (134.6331) the same gain predicts **123.65 ms, 3.57 ms clear** — so the two defensible rulers sit **on opposite sides of the gate, 3.4 ms apart**, which is exactly the kind of thing I must put in front of the operator rather than pick silently.

**Decision rule fixed now, before R251 lands:** three fresh processes per graded arm, and the verdict is **PASS only if the candidate's central estimate sits below 127.2232 ms by more than three standard errors of that estimate; FAIL if above by more than three standard errors; UNRESOLVED otherwise**, with the numbers printed and the cost of halving the error named (four times the runs). A margin inside the noise will be reported as unresolved, not as a pass, even though a pass is what the lane wants.

## 4. Ordered: R251 (`briefs/r251-pair-repeats.md`)

Reference bracket first only if the cache redirect works, otherwise the graded arms alone with the bracket disclosed as missing; three fresh processes each for control-at-9 and candidate-at-9; expect **30-40 s** of card, hard stop 150 s, one attempt; answer checks by typed pairs at arm level, per-arm phase partition with closure, and the R250 C1 wall banked separately and never averaged with R251.

## 5. Machine ledger, from the banks' own stamps

R250: 11:18:38Z → 11:18:49Z = **11.625595 s** (one arm process, healthy). R250A: 11:25:34Z → 11:25:37Z = **5.487744 s** (one reference process, zero measured repetitions). Ledger: **103 run processes, 2,547.206 s = 42 min 27.2 s, four compiles** — counting definition: every process that touched the card, whether or not it produced a usable number (R249 1, R250 1, R250A 1 added to the previous 100).
