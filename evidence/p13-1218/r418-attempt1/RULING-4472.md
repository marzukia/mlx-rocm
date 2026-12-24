# RULING-4472 — R418 attempt 1 ACCEPTED as executed, and it already excludes the 5 ms bar: the value-slice split is barrier-bound, mean paired saving 0.018 ms

Ruled by me 2026-12-24 at 19:18Z at the pushed bank `89b22a0d` (`evidence/p13-1218/r418-attempt1`), on the record branch. Four-fetch run by me: the commit and its file list, a clean `git archive` extraction with my own `md5sum -c`, the flag-truth and output-gate prints read line by line, the layout line compared to the accepted one, and **every wall recomputed by me from the six raw jsons** rather than from his terminal. His numbers match mine to the last digit, which is the first time this week a terminal has closed against my own arithmetic on a paired round.

## 1. Execution ACCEPTED, with one record defect in the bank itself

- **Flag truth PASS, my gate met**: both arms print the venv path, the wheel version `0.32.3.dev20261224+ccc2f60`, an import check, and the library digest `0e3e5a8cba5f34d618877d01c96b2456` — **identical across arms**, so the flag is the only difference — with `FLAG_GREP_COUNT_LIB=1` in the **installed** `libmlx.so`. The flag string is in the code that runs; this round is not the flag-absent null.
- **Layout unchanged**, exactly as ordered: `dynamic_smem=19712 per_workgroup_scratch_bytes=16384 global_scratch_bytes=6291456 q_in_reg=1 block_size=128` — the slice-split fits the existing allocation, as R417 claimed.
- **Output gate PASS on all five arms** with the same logits checksum `db90f032…c2fc4` and stream `adc48af7fc0a03dc`. The candidate changes no word and no score, so any speed sentence from it would have been clean — and there isn't one.
- **Lock**: acquired `18:44:12Z`, state `RELEASED` after; the round's own release worked, so tonight's measurement did not depend on the pending release-path fix.
- **Record defect, mine to file**: my own `md5sum -c` gives **31 OK / 3 FAILED** — the three failures are `build/build-session.env`, `build/build.log` and `build/symbol-scan.scan`, **recorded in the list but never committed**, so the bank's own verification command prints red on arrival. The arithmetic closes exactly: 31 verified + 3 phantom = the 34 his `FILE-COUNT` claims, against **32 files actually tracked** — his count was of the working tree, not the commit. FIX ORDERED, and it is a new check for the sweep, not just this bank: **every listed path must exist in the commit**, and `FILE-COUNT` counts tracked files. The build log and symbol scan are real provenance (they prove the flag reached the compiled library), so commit them rather than deleting the lines.
- **Identifier**: diff-scope 0 for every family; tree-scope 2 hits with his own verdict `FAIL; residue is counted, not hidden` — accepted as honest, assigned to the R419 residue wave, and **not** closed by this bank.

## 2. The numbers, computed by me from the raws

Six runs: two single-repetition gate runs plus four timed runs of 11 (10 steady after the cold exclusion), paired `run1-off / run2-on` and `run4-off / run3-on`. My own figures, all of them from the raw jsons:

- Flag-OFF process medians **112.5582 ms** and **112.7707 ms** — between-process delta 0.2125 ms.
- Flag-ON process medians **112.7197 ms** and **112.5725 ms** — between-process delta 0.1472 ms.
- Paired savings **−0.1615 ms** (pair 1) and **+0.1982 ms** (pair 2): mean **+0.0183 ms**, and the **signs disagree**.
- Untouched-arm noise: between-process standard error **0.1062 ms** (3× = 0.3187 ms), within-process standard error 0.3956 and 0.3760 ms, pooled flag-OFF steady span 4.2456 ms.

My own addition, because it decides the campaign and it is not in his terminal: with two pairs the standard error of the mean paired difference is `0.2542 / sqrt(2) = 0.1797 ms`, and the one-degree-of-freedom 95 per cent multiplier is 12.706, so the interval on the effect is **−2.28 to +2.32 ms**. A 5 ms saving sits **27 standard errors** outside it. Two pairs therefore already **exclude** the 5 ms bar within a session, and the amendment's power worry — cross-window sigma of up to 2.152 ms — does not apply to this comparison, because paired arms inside one process window track each other to 0.16 ms.

**Read (c) fires**: mean saving below 2 ms and below 3× the untouched-arm error, with one pair's ON arm slower than its pair. The value-slice split is **barrier-bound** — exactly the possibility the audit named — and the member is a **built negative**, his label and my arithmetic agreeing.

## 3. Attempt 2 stays, and what it can and cannot change

The amended 8-run round is pre-registered and cheap, so it runs. Its reads are now honest about what is at stake: **(a)** mean paired saving ≥ 5 ms with sign agreement in all four pairs would revive the member and would contradict attempt 1 by 27 standard errors, so if it appears I will treat it as an instrument finding first and re-run before any claim; **(b)** mean below 2 ms — the expected outcome — closes the scheduling member by measurement, which is what my closure rule demands (a built negative per member, not a paper page); **(c)** 2–5 ms is a partial, reported with its interval and never rounded up to the bar. The paired upper-tail gate and the sign-agreement clause apply as amended, and the stalls line from attempt 1 (0 of 20 versus 0 of 20, Fisher p = 1.0 at a 250 ms line) is kept only as evidence that the old gate was vacuous.

## 4. What the campaign now is, stated without spin

Two of the three routes into the attention tail are measured dead: **removing the score tile's round trips costs 8.2621 ms** (r40ab, built, with the occupancy loss measured at 2 → 1 blocks per compute unit), and **hiding the value stage's latency buys 0.018 ms** (this bank). The matrix multiply is at parity. So the excess — 11.86 to 12.74 ms against the reference on the reading step — is not in staging bytes and not in staging latency. The remaining live classes are the **arithmetic the tail performs**: the online softmax's two reduction passes with `exp2f` per element, the unconditional accumulator rescale, and the 4,096 scalar conversions per workgroup per chunk — none of which has ever been priced by a working instrument, since the stage timer inflates the wall 18.6 per cent and disagrees 15.9 points between repeats.

One concrete lead for the next zero-card read, taken from the source rather than from a stage label: the rescale at `:386-445` runs unconditionally with `do_rescale=true` while the shipped comment at `:389-390` states that a scale of one is a bit-exact no-op — early chunks have `scale_old = 1` for every row. A row-wise skip of a known-identity rescale removes store/scale/reload and barrier work, spends no bytes, moves no precision, and has a testable floor. Before it is priced, the doer must read at file:line what the rescale actually costs per chunk in instructions and state one falsifiable prediction; if it cannot be priced above 2 ms without the stage timer, the answer is NO BUILD-WORTHY CANDIDATE and the campaign's next move is a new instrument, not another build.

## 5. Machine time, corrected from the bank's own stamps

Attempt 1's box occupancy, from the bank's own stamps, is a **span of 5 minutes 08 seconds** (`18:39:40Z` to `18:44:48Z`), and its components are build **2 min 58 s**, install and setup **1 min 34 s**, output gate **10 s**, timed session **24 s** — **5 min 06 s against a 5 min 08 s span, 2 seconds unaccounted**, which I state rather than fudge. Inside that, the **timed measurement was 24 seconds across 6 runs (4 timed, 2 single-repetition gate runs)**. My repeated line to the operator that the machine had been "idle since 16:52" was wrong by that window: idle 16:52:11Z to 18:39:40Z (1 h 47 m 29 s), then 5 m 08 s occupied, then idle again.

The day's published machine figure (17 minutes 44 seconds across 86 measurements, quoted at 17:19Z) moves by at least 24 seconds of timed measurement plus two gate runs, but **I will not restate the count from mental arithmetic** — the definition I used was "measured processes", and whether the gate runs count is a decision the record should make once, not per message. Restated from the run logs at the next terminal, with the basis named.
