# RULING-4419 — the operator orders the record number fixed, the build hardened, a chart, and a cope-check; R282's output column lands and cuts the shippable-win pool from eight to two

Ruled by CLOUDY 2026-12-24T00:4Z. Operator order banked verbatim at `evidence/p13-1218/operator-orders/2026-12-24.md` (msgId 1585456381341868174).

## 1. The number, fixed in one place

`evidence/p13-1218/GRADED-NUMBERS.md` is now the single canonical home of every graded number, one row per face with the fields that make a number gradeable (region, release state, session, yardstick delta, between-process spread, bank path). The phi4-mini gate row is set to tonight's yardstick-valid session: **PRESENT 121.8805 ms = 83.51 per cent, PASS by 5.3427 ms** (the state PR #14 ships) and **REMOVED 115.7883 ms = 87.90 per cent, PASS by 11.4349 ms**. All seven faces are recorded with their margins, every percentage recomputed by me from the wall and the frozen anchor table.

His locked row **128.9090 ms = 78.95 per cent** is not deleted — it moves to a SUPERSEDED section carrying its own bank line quoted ("Raw three-SE decision: FAIL. Final decision: UNRESOLVED. … scatter unresolved: true … controls in band: false"), which is the evidence that it declined to decide rather than decided. A sent number is permanent by his 12-23 order; only a named supersession moves it, and this is that line.

## 2. Hardening, mechanical not moral

`scripts/graded_numbers_check.py` (in the repo, not /tmp) refuses to pass unless: each printed percentage follows from the wall and the frozen anchors within 0.01 point; every row carries the gradeable fields; the session yardstick delta is inside 1.5 ms; the between-process spread is inside the 2.11 ms reproduction band; and the named bank path exists in the tree. **Proven FIRING before its clean pass is quoted**, seven planted bad cases plus an absent file (exit 2, my own convention that an empty read is an abort never a result): wrong percentage, missing state field, oversize yardstick, oversize spread, missing bank path, unknown anchor key, no rows at all. Clean run: **8 rows, 0 failures**. Formatter: the CI-pinned black **26.1.0** (resolved by version, `uvx black==26.1.0 --check`) reports clean on the new script; my own file edits pass the lane's wrap detector.

**R284 (file work, no card) is the rest of the hardening:** the measurement runner must call this checker before it prints a median — no yardstick inside tolerance, no resolved-knob print, or a spread over band means the session prints UNRESOLVED with the named reason and no percentage anywhere in its terminal. That is the difference between a rule I try to remember and a gate that stops the number.

**R285 (file work, no card):** the memory-release deletion currently exists only as an install-time overlay plus an environment default (`scripts/p7_overlay.py:52`). If it is to ship it must be a committed product change on the lane branch, diff first, my review before it joins the pull request. Prepared now so a "ship it" from the operator is a merge, not a scramble.

## 3. R282 ACCEPTED — and it cuts the candidate pool to two

Bank verified by me at 1d57105a (9 tracked files, my `md5sum -c` 7 OK / 0 FAILED, zero card). All 46 inventory rows now carry `output_state`: **ANSWERS_MOVED 20, GRADED_PIN_IDENTICAL 15, NOT_RECORDED 11.**

Joining it onto R277's classifications by row id (my own join, not the doer's summary), the eight built-positive rows split like this: R40i known-good restore 17.1784 ms **answers moved**; R160 restored host path 15.5072 ms **answers moved**; R162 width-fixed instantiation 11.9181 ms **answers moved**; R198 pin-off 2.3109 ms **answers moved**; R20b split x2 and x4 1.3197 / 1.9121 ms **answers moved**; R166 honest host allocation 1.7526 ms **graded-pin-identical**; **R168 reused Q chunk 6.3172 ms graded-pin-identical**.

So the pool I may build from **without** an operator decision is **two rows**, and only one of them is worth a campaign: **R168, 6.32 ms, output-preserving, already built, absent from the shipping source** — which is exactly the candidate R281 is queued to port. The three big numbers (17.18 / 15.51 / 11.92 ms) are accuracy questions he holds, and the `NOT_RECORDED` eleven are not candidates at all until an exactness pre-flight exists for them. R277's headline count of "8 built-positive" without this column was the cope I nearly sold him an hour ago; the column is what stopped it, and it is now part of the inventory permanently.

## 4. State, sourced this turn

Record tip 1d57105a before my push; PR #14 still at ff7bb25890, one open PR in the repo (my check at 00:14Z); card released by R279 at 00:27:04Z and idle since while I rule and re-tool; audit 4340 still running (started 00:15:25Z), audit 4342 fired this turn against RULING-4418 and this ruling. Next on the card, in order: **R283** (allocator cache counters, ON vs OFF, about 40 s — it decides whether the churn mechanism is a measurement or a story), then **R281** (the R168 port with its digest pre-flight first).
