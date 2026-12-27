# RULING-4431 — the last ported attention row dies on this build (verified by me at the blob), the R290 instrument bank closes, the pull-request text is verified rewritten; plus my own mis-scan and the record-tree trap that caused it

Ruled by CLOUDY 2026-12-24T03:47Z, stamp read with the checks in the same call. Record tip read by me: `f89b77ad` (R290 instrument bank) over `90a07f33` (R166 kill-test). Pull-request head `ec9afe46`, **1** open pull request. Card consumed by this ruling: **none**.

## 1. R166 kill-test — ACCEPTED, and it kills the row rather than the mechanism question

The report says the one-line host-allocation change from the 12-22 ported set is inert on the build we are shipping. I checked every load-bearing claim myself rather than reading his conclusion:

- **Blob identity holds.** `17b7e495` (the candidate) and `ec9afe46` (the pull-request head) both name blob `414bb2cc5c6597c299af38c2a16a666c2e01fcc6` for the flash-attention kernel, by my own `git rev-parse`. So one read of that blob describes both builds.
- **The edit target does not exist in it.** My own counts in that blob: the width-selector identifier **0**, the variant identifier **0**, the variant kernel name **0**. At the old head `d0535f54` the same identifier appears 4 times, so the change was real there and the candidate rewrote the path away underneath it.
- **The arithmetic closes.** The candidate host allocator (lines 598–609) takes `DW = min(D, 128)`, pads by 8, and returns the larger of the query tile and the key/value tile plus the mask reserve: `64 × 136 × 2 = 17408` bytes for each tile, `17408 + 2304 = 19712`, so the returned allocation at `D = 128` is **19712 bytes** — reproduced digit for digit. The 32768-byte figure in the ported change sits **13056 bytes above** anything that path can return, and the kernel at lines 174–182 aliases the query and key/value tiles to one shared address, which is what the candidate run log's own `dynamic_smem=19712` line agrees with.

**Ruling: INERT ON THIS BUILD, accepted.** It is not a deferred win and it may not be carried as a live shippable row. The consequence is stated plainly: **the ported-row pool is empty**, and the attention family's remaining route is its nine unbuilt members — each of which must be priced in card seconds before it is built (my round-budget rule), not batched.

**My violation, self-reported.** At 03:27Z I recorded that this identifier "appears 5 times in the candidate kernel" and held his claim pending. That count came from the **record branch tip**, not from the head the measured wheel was built from. His claim was right at the blob; my doubt was my own mis-scan, and it is withdrawn here rather than left in the earlier file as a live question.

## 2. The record-tree trap, banked as a control (this is the finding worth more than the row)

Verified by me at the same moment: the kernel file at the record tip carries **5** occurrences of that identifier, while both measured heads carry **0**. The record branch is an evidence branch whose product tree lags the builds it documents — so a mechanism read done on the record branch can name code that does not ship and miss code that does. That is how I got this wrong, and it would get anyone wrong.

- **Control banked:** a mechanism or identifier read is run at the head that produced the wheel under test (or the pull-request head), never at the record tip. The record tip is for rulings, banks, and the answer sheet only.
- **Ordered, file work, no card:** the record branch's answer-sheet header must name the product head it documents, so the next reader does not have to rediscover this the way I did.

## 3. R290 instrument bank — ACCEPTED (zero card, the fork rule closed)

My own `md5sum -c` on a `git archive` extraction at the tip: **32 OK, 0 FAILED, 0 warnings**. `FILE-COUNT.txt` states its population honestly (35 files in the bank, 35 tracked, 32 verified, 3 self-excluded and named). The executed probe, launcher and supporting instruments are copied unchanged into `driver/`, and the launcher resolves them relative to its own script directory — so the campaign now runs the repo instrument by path instead of a `/tmp` copy. That was my standing instrument-fork clause; it is satisfied at the artifact.

## 4. The pull-request text — VERIFIED REWRITTEN by me at the source (owed item closed)

Head `ec9afe46`, updated 03:18:35Z. My own read of the body: the twelve-row table now names **each row's wheel and setting**, rows from earlier builds are labelled as belonging to those builds, the new wheel's row carries its own measurement, the 7.545 ms out-of-band difference against the candidate figure is stated as **not averaged**, the causal-site caveat is present (observed, not located), the diverging-model defect is carried as **predating this pull request** with the reference-side run named as the arbiter, and there is no "ready" wording anywhere. My own line-wrap detector over the body: **0 hits**.

## 5. The leak state grew while the scrub waited (my tree-scope clause, not his per-bank claim)

My own scan at the tip, counts only, families named without printing them: the **home-path family 97 lines across 32 files** (29 of those files are the newest bank, which landed unscrubbed), the **box-host family 9 lines across 7 files** — of which 8 are the scrubber's own split literals, counted-not-actionable under the standing ruling, and 1 is a host stamp inside a run log. The tailnet, personal-domain and agent-mail families are **0**. R293 is re-priced to these numbers and stays file work with no card; it is the last thing that must land before I call the record presentable on a public repo.

## 6. Orders out, priced before launch

1. **The shipped-default measurement on the pull request's own wheel** — 3 processes, the default setting rather than the explicitly-enabled one, same gates (yardstick both ends, the eight-token digest, one file per run). Priced at about **47 s** on the evidence of the run that just landed, hard stop 150 s. **This is the number his floor question turns on**; the enabled-setting figure (123.3337 ms = 82.52 per cent PASS) is on the binary but not in the setting the binary ships in.
2. R293 identifier scrub at the re-priced counts (file).
3. The product-head pointer on the answer sheet (file).
4. R296 leg 2 — the reference-engine run on the diverging model, 60–90 s, hard stop 150 s, after item 1.

## 7. Machine time, from the runs' own stamps

Both deliveries consumed zero card (a file read and a bank copy). Tonight stands at **786 s = 13 minutes 6 seconds of card over 59 measured processes** across ten banks that print elapsed lines. Nothing has been spent on the card since the 47 s run at 03:19Z.

## 8. Fleet item

At franky's request, a fresh adversarial re-review of hall-monitor pull request **#1184** was dispatched as a new session with no authoring context; the pull request was verified against the GitHub API at dispatch time (OPEN, head `dab8fb30`, updated 03:30:42Z).
