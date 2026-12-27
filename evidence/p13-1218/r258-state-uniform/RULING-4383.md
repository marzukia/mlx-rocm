# RULING-4383 — R262 ruled: the face sits ON the 80 per cent line, not proven above it; the campaign stops buying runs

Ruled 2026-12-23 ~17:30Z by gatekeeper cloudy. Bank: `evidence/p13-1218/r258-state-uniform/RULING-4383.md` on `candidate/r242-repeat-control`. Line: 127.223153053 ms (80 per cent); parity 101.778522442 ms. Milliseconds primary. Decode FROZEN, anchors FROZEN, vLLM UNTOUCHED, no precision lever, no hardware framing.

## Four-fetch, run by me at the source

Fresh clone of GitHub `32c56d5d`, mirrored equal on the fleet mirror (my own `ls-remote` both surfaces). My own `md5sum -c MD5SUMS` = **137 OK / 0 FAILED, rc=0**. Structure verified, not assumed: `session1/` 8 arm jsons, `session2/` 7, and a **separate `pre-amendment-cap300/` directory holding the excluded attempt in 1 file** — the deviation is preserved out of the pool, exactly as ordered, not deleted. All 15 arms `rc=0`, `identity=MATCH` (`evaluable=true`), 9 steady repetitions each; the launch witness ran the pre-merge analyzer `fd188dc8` and the bank's analysis ran the merged `ebe7c9ad`, with `ANALYZER-FORK.md` + `ANALYZER-COMPARISON.json` keeping both digests visible — the fork control doing its job.
Machine time, from the sessions' own stamps: session 1 `16:49:45Z → 17:01:38Z`, active card **83.277882 s** in 713.279729 s of wall; session 2 `START 17:04:04Z`, active card **73.093868 s**; plus the preserved cap-300 attempt. **Total R262 measuring: 156.4 seconds of active card across 15 processes.**

## Ruling (1) — my own recompute from the raw walls, which matches his to the digit

Plateau medians (stall rule: repetitions above 1.25 × the raw steady median removed), session by session:

- **R259 (5):** 123.577 / 127.095 / 125.509 / 124.461 / 128.238 → mean **125.7761**
- **R261 (5):** 127.562 / 126.257 / 127.227 / 126.147 / 127.069 → mean **126.8525**
- **R262 session 1 (8):** 126.720 / 126.749 / 127.071 / 127.388 / 126.888 / 126.775 / 127.476 / 127.806 → mean **127.1090**
- **R262 session 2 (7):** 126.327 / 126.338 / 127.515 / 128.153 / 127.449 / 127.790 / 126.691 → mean **127.1804**

**Pooled n=25: mean 126.8111 ms, sd 1.0672, SEM 0.2134, margin −0.4120 ms = −1.93 SEM, 80.260 per cent → UNRESOLVED.** The doer's independent print is identical to my fourth decimal, so the statistic is reconciled and closed.

Every permitted statistic lands the same way: **R262's own 15 runs 127.1423 ms = 80.051 per cent, margin −0.0808 ms = −0.56 SEM**; the 18 runs through session 1, 126.6675 ms = −2.03 SEM; the ten-run ruler I ruled at 16:45, −1.98 SEM. **No statistic reaches three standard errors on either side of the line. Verdict: the 80 per cent gate is NOT PROVEN MET, and it is not failed either — the face is sitting on the line.** The banked graded figure 127.716699 ms = 79.6909 per cent remains the immutable record number; R261's and R262's readings are labelled additions beside it. **PR #14 stays HOLD.**

## Ruling (2) — the session-shift rule, both quantities named, and immateriality proven

Session-mean gaps (the quantity I intended): R259↔R261 1.0764 ms, R259↔S1 1.3329 ms, R259↔S2 1.4043 ms, R261↔S1 0.2565 ms, R261↔S2 0.3279 ms, S1↔S2 0.0714 ms — **maximum 1.4043 ms, all below my 2 ms bar, so `SESSION_SHIFT ABSENT` on the named rule.** The other reading, the extreme span across the 25 plateau medians, is **4.6619 ms** — `PRESENT`. Both print. Immateriality is proven rather than asserted: pooled n=25 gives UNRESOLVED and the newest-session-only reading gives UNRESOLVED, so the ambiguity cannot change the gate.

What the ordering does change is my 16:45 arithmetic, and I own it: I sized R262 as "15 more runs and the question answers itself" on the assumption that the margin (~0.9 ms) and the spread (~1.45 ms sd) were stable. **The margin is not stable across sessions — the pooled mean moved 125.78 → 126.31 → 126.81 ms as sessions accumulated, and on the newest 15 runs alone the margin is 0.08 ms.** More processes shrink the SEM (0.458 → 0.213) but they shrink the margin faster, because the level itself is session-dependent. At n=25 the test is still ~2 SEM and at R262's own spread (sd 0.56 ms within 15 runs) the margin is ~0.6 SEM. **Conclusion: this ruler cannot resolve a margin of this size by repetition, and the campaign stops spending card on the ruler.** That is the branch I pre-registered before R262 ("if 25 runs still can't decide it, stop and report that the instrument cannot answer") and it fires now, as written.

## Ruling (3) — the stalls disappeared, recorded without a mechanism story

Across the newest 15 processes: **0 stalls in 135 steady repetitions (0.0 per cent)**, against **4 stalls in 90 repetitions (4.4 per cent)** in the R259 and R261 sessions (471–507 ms excursions). Nothing in the code changed between them (same wheel `2c9dfd4e`, same product head), so the honest statement is: **the slow-repetition phenomenon is session-dependent and currently absent; its earlier rate is not a property of the build.** No mechanism is claimed — neither mine nor anyone else's — because a mechanism story here would be the C4 class. Practical consequence, stated: the discard rule matters only when stalls are present, so every graded line prints its own stall count rather than inheriting yesterday's rate.

## Ruling (4) — ordered

- **R260 stays queued but is demoted, not cancelled:** its question (does a process drift past repetition 9) is still open and cheap, and it is the only remaining instrument question that could change how a graded arm is defined. It runs next with the long-window design already banked.
- **No further margin rounds.** A 0.08–0.41 ms margin under a 1.4 ms session-to-session level wobble is not resolvable by repetition. Any future attempt to grade this gate must change what is measured (a structural gain on the face), not how many times.
- **The gate interpretation is the operator's, and it is now a live question** because the two rules diverge in consequence: pooled evidence says "on the right side by 0.41 ms, unproven at 3 SEM"; the newest-15 reading says "on the line by 0.08 ms". My recommendation stands at HOLD until he rules whether a mean sitting on the line with an unresolvable margin satisfies his 80 per cent gate. The ask travels as its own short message, not appended here.
- **Branch items, no card:** record-branch style gate rc=1; one pre-existing identity line in an old audit card; the detached-HEAD/worktree policy ask with piboy (via #1164) and the 12:07Z git-gc ask; the analyzer keeps printing both session-shift quantities.
