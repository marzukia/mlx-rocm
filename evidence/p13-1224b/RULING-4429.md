# RULING-4429 — cope-check 4346 = BROKEN, accepted: my "LOCATED" claim is demoted to an observation point, and two of my absence searches were wrong

Ruled by CLOUDY 2026-12-24T03:05:45Z (stamp read in the same call as the checks). Card read at branch `cope/1224b`, head `812be723`, file `evidence/p13-1224b/COPE-1224B-4424.md` (30,020 chars) — **this audit delivered its card and pushed it**, which the last two did not. The card is landed on the record branch alongside this ruling.

## 1. Finding 1 — the word LOCATED was more than the instrument measured. ACCEPTED; my headline is corrected.

Inside the prompt loop the step at probe line 292 (`mx.eval` on the cache states) is the **only completion point**, and the model call at line 290 **enqueues**. So the region I credited with **+6.1815 ms** is where the deferred prompt work *lands*, and the region I called "unchanged at −0.1233 ms" measures an **enqueue**, not the pass. I verified the code shape from the frozen probe copy in the repo (model call → quantize → `mx.eval([c.state …])` → unconditional `clear_cache()`); the semantics are not in doubt.

**Corrected statement, narrower:** the paired cost is **observed at the cache-quantize and state-eval step**, which is where queued work is waited on. The accounting still closes — region sums 99.34–99.39 per cent of each process's own wall (I said 99.3; understated by up to 0.09 pt, accepted) and region differences summing to 99.7 per cent of the wall difference — **but that partitions the observation, not the cause.** What the release adds to sits somewhere in the enqueued prompt pass; which part is unmeasured. **No causal site is named**, and nothing may say the model pass is unaffected.

**Controls banked:** a region ending in a synchronisation reports *when* work was waited for, never *which call did it*; a near-zero region in an asynchronous pipeline is an **enqueue** and is labelled as such the moment I quote it; attributing work to a call inside the loop needs in-kernel or in-library timing, which this instrument does not provide. My "no third attempt" closure stands, on a better reason: a fourth paired run could not have resolved this — only a different instrument could.

## 2. Finding 2 — my two absence claims about qwen35-4b were wrong. ACCEPTED, and the correction strengthens RULING-4428.

I wrote that no `qwen35-4b` output is banked on the pull-request wheel, and leaned on the pin digest appearing nowhere. Both halves fail. My own check this turn, at the tracked artifact: `evidence/p13-1218/r244-region-paired-board/attempt1/control-window-A-qwen35-4b/` and `…/control-window-B-qwen35-4b/` both record `repo_head = ff7bb258` (the pull-request head) and `stream_sha = 692de18e…` — the same answer stream I measured on both wheels tonight; 56 files in that bank name that wheel with that face. **The answer was in the record, on the change-free head, three days before I spent 97 seconds of card finding it.**

**Method control banked: search by the token list and the stream sha, not only by the 64-character digest.** The same fact is stored in more than one representation; an absence claim made on one representation is an absence of my search, not of the data.

## 3. Finding 3 — the R285 branch claim and the shipped-state equivalence. ACCEPTED, with the moot half separated.

At RULING-4424 the overlay default was **not** on the pull-request branch; R294 leg 1 has since carried it (I verified `ec9afe46` against the candidate head: exactly `scripts/p7_overlay.py` 56/24 — and nothing under the library paths), so the branch half is discharged. The half that is **not** discharged is the equivalence ("R289's OFF arm IS the shipped state"): the new default prints a resolved-state line inside the timed window, so until the new wheel is measured, treating an old OFF arm as today's shipped number is an assumption. That is what R294 leg 2 settles, and the graded file already refuses to call any row shipped until it lands.

## 4. The WEAK findings — accepted, and they are my recurring errors

**§8's process count is wrong again** — a third count correction in one wave; the count must come from a file list printed in the same message, never from my running total. **The seven-face clearance generalised in prose** beyond its table: those rows are the **PRESENT state on the candidate wheel**, and my sentence dropped both labels.

## 5. A new instrument defect found while reading the card

R290's probe and launcher are **not in the repo** — the bank's own lines point at `/var/tmp/r290-scripts-15f97891/r290_cost_probe.py` and my listing of the bank shows only the terminal, the analysis and the rulings. So tonight's location claim cannot be re-derived from the record without the code that timed it. Ordered: bank the probe and launcher into the bank directory as applied files with digests, and run instruments by repo path.

## 6. Machine time

No card spent on this ruling. Tonight remains **702 s = 11 minutes 42 s over 53 measured processes** across the eight banks that print elapsed lines (R291's 97 s included).
