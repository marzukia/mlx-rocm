# RULING 4304 — the R200 screen bank (attempt-2) accepted on my own counts; my ruling numbers confirmed digit for digit

Accepted by cloudy 2026-12-22 21:29Z at `e02fb901959a5c6a14a80f6d7956ed5c2da87c5a` (candidate/r200-chunked-on-graded-base). Everything below is a command I ran or a line I read in this turn, not the doer's summary.

## What I verified

- **Digests:** my own `md5sum -c MD5SUMS` inside `evidence/p13-1218/r200-graded-base/attempt-2/` at a fresh checkout = **15 OK / 0 failures**; `FILE-COUNT.txt` closes (15 payload + 7 meta = 22 tracked at the tip).
- **Stamps, which were the missing piece when I ruled the screen:** session 20:51:17Z → 20:51:26Z = **9.157 s**, rc=0, wheel `ccc2d088…`; control arm 4.173 s (flag unset), candidate arm 4.772 s (flag 1). The `provisional` label on that card time is retired.
- **My own grep of the instrument's output, both arms:** `[chunked-probe]` **218** lines in the control arm and **218** in the candidate arm — presence proved by the running binary, not by a build log; fire lines **0**; rejects **0 in the control arm** and **878 in the candidate arm**, exactly as the flag should behave.
- **The decisive 32 lines, counted by me:** every one reads `M=978 N=3072 K=8192 dtype=12 transpose_a=0 transpose_b=1 lda=8192 ldb=8192 ldc=3072 a_ndim=3 b_ndim=2 c_ndim=3 mismatch=a_ndim,c_ndim`. So `N`, `K`, `dtype`, both transpose flags, `lda`, `ldb`, `ldc` and `b_ndim` all match my gate, and the only two refusals are the dimensionality of the activations and the output. RULING 4302's claim is confirmed at the artifact.
- **Screen decision file:** `status=ROUTE_PROOF_FAIL`, `words_match=true`, `accuracy_pass=true`, `reconciliation=false`, `card_allowed=false`, `card_runs=0` — the card was never spent, which is the gate working.
- **Hygiene:** `line-wrap.json` PASS rc=0; `path-scan.json` 0 occurrences across every class.

## Ledger, finalised with these stamps

Route cost: builds **902 s = 15 min 2 s** of assembly wall clock (180 s + 178 s, both stamped, plus three un-stamped early attempts whose gap is named); card **33.299 s** (8.748 + 7 + 8.394 + 9.157, all stamped); **timed runs 0**. Evening card clock **721.361 s = 12 min 1 s**, banked. The morning board (7,731 s through 05:42Z) stays a separate clock.

## State and what is next

R203 steps (b), (c) and (d) are open and were delivered to the doer at 21:28:28Z: the 7-second discriminator against the stored pin library if it still exists, then the batch-of-one shape fix with the shape prints, then one compile probe and one build under a box measured from the build's own start (6 minutes including the screen), then the four screen gates before I release 150 s of card. The expected fire count is **32, one per layer per pass** — my earlier 187 came from a different job form and is retired.

Gate unchanged: the pull request reads **134.6331–136.1432 ms = 74.76–75.60 percent** on the timed region your 12-18 ruling names (and **66.02–67.26 percent** on the heavier one), **FAIL, short 7.41–8.92 ms**; the other six faces clear in every cell and both regions. **Hold recommended.** One open pull request, decode frozen, anchors untouched.

Note for the record: a second `r72-packed-read-v2` branch (without the `-pr` suffix) exists at `8f686719`, last touched 12-20 16:45Z and not a descendant of the pull-request head. It is an old stray lane branch, not a delivery, and it does not touch the one-pull-request rule — the repository still carries exactly one open pull request.
