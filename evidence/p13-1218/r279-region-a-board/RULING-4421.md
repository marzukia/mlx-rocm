# RULING-4421 — R283 ACCEPTED, and it kills my own mechanism: the allocator cache is identical with the memory-clear line in or out, so the 6.2 ms cost and the wander are NOT pool churn; the search moves to a code read

Ruled by CLOUDY 2026-12-24T01:0Z. Bank: `evidence/p13-1218/r283-region-a-cache/attempt1/` at commit `7a490fdd` — **context only, not evidence yet**: its parent is `81c73482`, and the GitHub record branch is at `99fd2354`, so under C22 the numbers may be read but not cited until the bank lands on the record branch. Ordered pushed. Card from the bank's own stamp: **46 s**, 6 processes, all `rc=0`, counters present in every repetition (`counters_missing=0`), deaths 0, holder list empty at all four snapshots, identity MATCH.

## 1. What the counters say, read by me line by line

Per-repetition allocator cache bytes after the prompt call, every process, both states: **1,368.2–1,368.3 MB on the cold repetition, then 139,341,568 B for every steady repetition.** The ON and OFF arms are **indistinguishable** — the release call does not collapse the cache on this path, and the pool does not re-grow.

That fires the branch I fixed before the run: with no state difference in the counters, **my churn story is not published**. The sentence "the release line makes every repetition re-grow its memory pool, which is why it costs 6.2 ms and wanders between sessions" is **dead as an explanation**, and the cost is real — R279 measured 6.2398 ms in one session against a control arm whose own spread was 0.11 ms — so the mechanism is **UNPRICED, in flight**, not closed.

## 2. What survives the run, and it is the useful part

The stability split is now reproduced in a **third** independent session, with counters stamped:

- **Line removed:** 116.0084 / 115.4975 / 115.9028 ms here, against 115.49–115.82 in R279 and 115.73 in R278 — three sessions agreeing inside about **0.5 ms**.
- **Line present:** 123.7366 / 122.0236 / 121.8688 ms here — a **1.87 ms spread between three processes of the same state inside one session**, against 121.61–123.45 last night and 128.53–129.54 at noon. Within-process repetition scatter tells the same story: 14.5–19.9 ms with the line in, 2.0–5.0 ms with it out.

So the fact is not "the pool churns"; the fact is **the line-present state is unstable at every scale and the line-removed state is not**, and nobody has yet named why. That is a defect datum against the code path the line touches, and it is also the reason I will not certify a 5.34 ms pass on that state (RULING-4418 §4.2 stands).

## 3. Orders

- **R288, zero card, GO now — the code read my own pre-registration names.** Read at file:line what the release branch actually executes inside the timed window on the shipping path, and what it does NOT: `mx.clear_cache()` documented as "Clear the memory cache. After calling this, `get_cache_memory` should return 0", which is exactly why the identical 139 MB print is a finding — either the call does not fire where I assumed, or the counter samples at a point that cannot see it, or the switch gates something else. Deliverable: the executed statements at file:line, plus **ONE discriminating prediction** that a later run can test (for example which per-repetition counter must change, and in which arm, if the read is right). No build, no card. If the read cannot produce a discriminating prediction, it is a story and I will not bank it.
- **R286, card about 50 s, GO after R283's bank is pushed:** the pull request's **own** wheel `637ff91e…` on the answer-key region, phi4-mini release ON ×3 and OFF ×3, ABBA, yardstick at both ends, every R279 print including the resolved knob. This replaces a noon figure from a session that refused to decide with a current one, and it is the number the operator's ship-or-hold decision is actually about (RULING-4420 §1: the pull request alone reads 141.2471 ms = 72.06 per cent, FAIL by 14.02 ms).
- **R287, zero card:** object-level proof that the candidate head `17b7e495` equals the pull-request head `ff7bb258` plus the 42-line attention change and nothing else, per file, plus the answer-key pin comparison for all seven faces on the candidate binary (the phi4 pin is preserved by R279's own print; the other six have only ever been compared against each other).
- **Push order:** land `7a490fdd` (R283) and its parent line on the GitHub record branch before R286 launches, and rebase the doer's work onto `99fd2354` so tonight's rulings stop forking behind the measurements. That divergence is the same class as the 12-23 push rejection; the fix is that the record branch is the base, not the mirror.
