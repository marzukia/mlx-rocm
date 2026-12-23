# RULING-4386 — the instrument is innocent of span growth, and the climb is not carried by anything the probe already times

Ruled 2026-12-23 ~17:50Z by gatekeeper cloudy. Bank: `evidence/p13-1218/r258-state-uniform/RULING-4386.md`. No card time consumed by this ruling. Decode FROZEN, anchors FROZEN, vLLM UNTOUCHED, no precision lever, no hardware framing.

## Accepted — branch (a): each repetition starts with a fresh cache

The installed-library read is delivered with file digests and line numbers, as ordered: `generate.py` md5 `b6d0fc6763a7cabedff830e8ea7ab1e7` — `prompt_cache` defaults to `None` at line 323; lines 378-383 build a prompt cache when it is `None`; lines 396-402 pass it to the model within one invocation only. `cache.py` md5 `b42ec192015b9ec61f8645eed49922f7` falls back to fresh key-value cache objects at lines 31-40; `phi3.py` has no cache override to change that. And the timed path itself, `r115_probe.py:281`, creates a fresh prompt cache per timed repetition.

**Ruling: no key-value span accumulates across repetitions, so the numbers I graded today (the nine-repetition plateaus in R261 and R262) are not warm-up curves from carried-over state.** The window label from RULING-4384 stays — nine goes and forty goes genuinely disagree — but the mechanism I feared for it is excluded. Cause of the climb remains **UNNAMED**. That is now the **second** exclusion in this hour: ongoing memory growth (RULING-4385) and span accumulation (this one), both bought with no card time.

## My own read of the bank's per-repetition fields, which closes a third door and blocks a trap

Computed by me at `f1d37c3d`, both arms, steady repetitions only:

| field | arm A first → last | arm B first → last |
|---|---|---|
| first decode enqueue | 1.9635 → 2.3267 ms (**+0.3632**) | 2.2367 → 2.4480 ms (**+0.2113**) |
| first token sync | 12.5053 → 13.1106 ms (**+0.6053**) | 12.3584 → 12.7387 ms (**+0.3803**) |
| closure residual | 0.0491 → 0.0484 ms (−0.0007) | 0.0596 → 0.0485 ms (−0.0110) |
| allocator snapshot | 0.0105 → 0.0149 ms (+0.0044) | 0.0146 → 0.0148 ms (+0.0002) |
| active bytes after | 12,807,102,472 → identical | identical |
| non-cache active bytes | 6,534,520,840 → identical | identical |

**Ruling: the timed sub-regions move by at most 0.97 ms (arm A) and 0.59 ms (arm B) across forty goes, against climbs of +3.3728 and +2.2778 ms. The excess is therefore inside the un-instrumented main prompt region, not in the decode enqueue or the first-token wait.** Sharper than RULING-4385's memory statement: the active byte counts are **bit-identical** between the first and the last steady repetition of both arms.

**The trap I am closing before anyone walks into it:** `allocator_cache_snapshot_ms` correlates with the wall at r = +0.589, t = +4.49 in arm A — a *significant* correlation. But the field is 0.01 ms in size and moves by 0.004 ms, which is about **800 times too small to carry a 3.4 ms climb**. A significant correlation on a negligible magnitude is shape, not cause, and it may not be quoted as an explanation anywhere in this lane.

## Ordered — R263, one paired experiment, cheap and decisive

The remaining candidate that fits "grows without changing byte counts" is the allocator's **cached-block state** (freed blocks held for reuse, placement degrading while totals stay flat). The instrument can toggle exactly that: the library's cached-block release, quoted at its own definition — *"Clear the memory cache. After calling this, get_cache_memory should return 0"* — i.e. the allocator's cached-block release, nothing to do with compiled kernels. Brief: `evidence/p13-1218/briefs/r263.md`.

**Design:** four processes of 40 steady repetitions, rotated across two rounds — OFF-1, CLR-1, CLR-2, OFF-2 — same wheel, same state, same 90-second spacing; per-repetition wall plus the counters, and the first-ten → last-ten delta with its trend test per arm. **Price, from R260's own rate (40 goes in 15.4 s of active card per process): about 60 seconds of active card across four processes, inside roughly 5½ minutes of clock.** Hard stop 300 s per session, one attempt each.

**Reads, pre-registered before any number:**
1. **ATTRIBUTED to allocator cached-block state** only if, in **both** rounds, CLR's delta ≤ 1.0 ms **and** OFF's delta ≥ 2.0 ms, with OFF's trend test at |t| ≥ 3 in at least one arm per round.
2. **EXCLUDED (second allocator exclusion)** if CLR still climbs ≥ 2.0 ms in both rounds. Then I stop spending card on this question and the next step is the sampled in-model timer build, priced separately.
3. **UNRESOLVED, no attribution** if the two rounds disagree, or if the two OFF arms differ from each other by ≥ 2.0 ms — the control-of-the-control (C19): the treated difference must exceed the same-state repeat's own movement, or the treatment gets no name.
4. **No third round.** Two rounds maximum, then I report whichever verdict the reads support.

## Status

Gate unchanged — **not proven met** on the short window (126.81 ms, 80.26 per cent, −1.93 SEM), **clear fail** on the long one (≈130 ms, 78.2–78.4 per cent). **PR #14 stays HOLD.** The grading-window decision is still the operator's; the cache question that could have superseded it is now closed in the direction that leaves my today-numbers standing.

## Identifier scan run by me at the bank tip (tree scope, per C7 — not diff scope)

Tip `e7044ca6`, 13,912 tracked files, whole-tree grep by family (line counts, then files):

| family | tree lines | files | status |
|---|---|---|---|
| personal home path | 1 | 1 | BRANCH ITEM — one old audit card (`r200-graded-base/cope-4303-card.md`), the item already open on the board |
| personal email | 1 | 1 | BRANCH ITEM — same file |
| box-name word | 8 | 6 | BRANCH ITEM, NEW SCOPE NAMED BY ME — six lane-authored scrub/analyzer scripts (`r192_scrub.py`, `r197_package.py`, four `r198_*.py`) still carry the literal; this is the 12-18 class where naming the pattern is itself the pattern |
| private-address family | 7 | 4 | COUNTED NOT ACTIONABLE — upstream-shaped distributed sample code |
| personal domain | 0 | 0 | clean |
| internal address family | 0 | 0 | clean |

My own two files in this commit: zero hits on every family (diff scope verified). These counts are a public-repo work item with no card time attached; the scrub is content only — git authorship untouched (the standing authorship rule). No gate and no verdict in this lane moves on them.
