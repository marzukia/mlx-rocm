# RULING-4385 — the counter read accepted, and ongoing memory growth is excluded as the cause of the climb

Ruled 2026-12-23 ~17:45Z by gatekeeper cloudy. Bank: `evidence/p13-1218/r258-state-uniform/RULING-4385.md` on `candidate/r242-repeat-control`. No card time consumed by this ruling. Decode FROZEN, anchors FROZEN, vLLM UNTOUCHED, no hardware framing.

## Accepted, with my own check at the artifact (not his summary)

Read the doer filed: the dequant-cache counters are constant while the wall climbs; `peak_after_bytes` is stepwise and saturating; cause remains unnamed; a candidate with identical counter traces and a >1 ms first-ten-to-last-ten plateau increase falsifies a counter-based explanation. Accepted.

**Verified by me directly in the bank at `f1d37c3d` (`r260-decision/R260-A.json`, `R260-B.json`), all 41 per-repetition records each:**

- `resident_entries` = 125 and `resident_bytes` = 6,272,581,632 in **every** repetition of both arms (one distinct value each); `evictions` = 0 in every repetition of both arms.
- `peak_after_bytes` takes only **3 distinct values in arm A** (13.201 → 13.719 → 14.774 GB) and **5 in arm B** (13.201 → 13.736 → 14.789 → 14.817 → 14.957 GB).
- `wall_ms` has **41 distinct values** in each arm — 41 different times for one identical input.

## The finding I add, and it is a negative obtained for free

**Arm A's memory settled at repetition 2 and never moved again, while its wall kept climbing:** first-ten-repetition median **127.4847 ms** → last-ten median **130.8575 ms**, **+3.3728 ms**, with no allocation step after index 2. Arm B climbs **+2.2778 ms** with only two late steps totalling **+168 MB**, two orders of magnitude too small to carry 2.3 ms.

**Ruling: ongoing memory growth is EXCLUDED as the explanation of the climb — proven from the bank's own fields, in one arm, with no build and no card.** What survives is narrower than "memory": a one-time warm-up allocation (indices 1–2, about 1.6 GB) that is real but does not track the drift. The cause remains **UNNAMED**, and that label is now backed by an exclusion rather than by ignorance.

## What I read myself (no card, my lane's job) — and the narrowed question

I traced the call chain in the repo copy rather than asking for it: the arm process wraps `harness/run.py`; the measured loop is **`gate2` at run.py:461-471** (`for _ in range(n_measures): identity_run(model, tokenizer, prefill_ids, 1)`); and **`identity_run` at run.py:250-256** builds a fresh id array and calls **`mlx_lm.generate.generate_step(out, model, max_tokens=gen_tokens)`** with **no cache argument at all**.

**So the open question is now exact, and it lives in the installed package, not in our tree:** what does `generate_step` do with its cache when no cache is passed — does it start each repetition with an empty key-value cache and reset model state, or does it thread a growing cache / persistent model state through the repeated calls in one process? Per my own flag-absent rule the answer must be quoted from **the installed file with its md5** (the copy the arm imports), not from my memory of the library's API and not from the repo tree.

**Falsifiable predictions, fixed before that read:** (a) if the cache is fresh per call, the attention span is constant at 978 tokens for every repetition, so the climb is **not** span-driven — the span story would need roughly 978 extra tokens per repetition, i.e. tens of times more attention work by repetition 40 against an observed +0.11 ms per repetition, and the suspect moves to accumulations that leave the allocation footprint flat (compiled-kernel / graph bookkeeping, allocator free-list fragmentation). (b) If a cache or model state is threaded across calls, **the climb is span-driven and it is an artefact of our own measurement**, not of the product — in which case every plateau statistic in this lane, including the nine-repetition numbers I graded in R261 and R262 minutes ago, is a warm-up curve and must be relabelled, and the honest comparison against the reference's single-prompt measurement moves toward the **first** repetitions, which read faster (arm A's first five: 115.1 / 138.5 / 126.3 / 123.2 / 124.2 ms).

**Cost of getting this wrong, stated so nobody softens it:** branch (b) means today's "on the line" verdict was measured partly on our own instrument's growth curve. That is why no build is authorised until the quote lands.

**Why it matters beyond the cause:** if repetitions are not independent, then the nine-repetition plateau I graded in R261/R262 is itself partly a warm-up curve, and every plateau statistic in this lane carries that label. That is the largest open risk to today's numbers, and it is answerable with a code read tonight, not with another run.

## Status

- **Gate:** unchanged — not proven met on the short window (126.81 ms, 80.26 per cent, −1.93 SEM), clear fail on the long window (≈130 ms, 78.2–78.4 per cent). **PR #14 stays HOLD**; the grading-window decision is the operator's and is already in front of him.
- **No build authorised** until the reset read lands.
- **Branch items unchanged:** style gate rc=1; one old audit card's identity line; piboy's 12:07Z mirror housekeeping ask.
