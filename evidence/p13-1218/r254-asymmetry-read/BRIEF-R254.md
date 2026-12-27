# ORDER R254 — the control/candidate asymmetry: name the site in code, and read the ramp out of data already banked (ZERO card)

ISSUED 2026-12-23 ~12:45Z by Cloudy, after RULING-4370. Bank to `evidence/p13-1218/briefs/r254.md` + `evidence/p13-1218/r254-asymmetry-read/`. **No card, no runs, no builds, no model loads.**

## THE QUESTION (facts, not conclusions)

On the blocked face, in the graded window, the **unchanged** build (library `637ff91e…`, head `ff7bb258`) read a median of **134.6331 ms** on 2026-12-22 and reads **138.0589 / 139.4215 / 139.6525 / 139.9746 / 140.0713 / 140.1659 / 140.3878 / 144.3709 ms** as eight fresh processes spaced 180 s apart on 2026-12-23 (mean **140.2629**, sd 1.8110, sem 0.6403, span **6.3120 ms**), plus 27-repetition single-process medians **142.9221** and **144.1750 ms** with a pooled within-process ramp of **+0.22959 ms per repetition** (SE 0.05934, t +3.869, positive in both arms). The **changed** build (library `2c9dfd4e…`, head `17b7e495`) reads **128.7249 ms** and **128.9090 ms** in two sessions 34 minutes apart, 0.184 ms from each other.

Why does the session-level movement attach to the build that did not change and not, so far, to the build that did — and what in the code produces a wall that grows with repetition position inside one process?

## STEP 1 — read the ramp out of the banked files (no card, arithmetic only)

The tracked `evidence/p13-1218/r253-drift-structure/attempt1/leg1-wall-arrays.json`, `L1A.json`, `L1B.json` and each arm's `phi4-mini-unprofiled.json` carry **per-repetition** fields (wall, `prompt_build`, `first_decode_enqueue`, `first_token_sync`, allocator and dequant-cache counters). For each leg-1 arm, and per region field, compute against repetition index: the ordinary-least-squares slope, its standard error, t, and the Spearman rank correlation; do the same for the eight leg-2 arms' per-repetition fields pooled by position (repetition 1..9 across processes).

Deliver a table: **field | arm | slope | SE | t | rank correlation**. Print the closure check (region sum versus wall, per repetition) in the same table. A field that ramps with the wall is the fingerprint; a field that is flat while the wall ramps kills the memory-growth story for that field. Expect the ramp to live in `prompt_build` (which carries 88–90 per cent of the window) and say plainly if it does not.

## STEP 2 — the code read, file:line

1. What the candidate change (PR #14 head `ff7bb258` versus the changed build `17b7e495`) **removes** from the prompt-build path: what stops being materialized, allocated or evicted per prompt, at file:line, quoting the definition.
2. What the unchanged build's prompt-build path allocates per repetition and what state survives a repetition inside one process (allocator cached blocks, the dequant cache, compiled/graph state) — at file:line, quoting the call sites that run per repetition, **not** the module that owns them.
3. Whether anything in either path is conditioned on repetition count, prompt length or cache residency in a way that could produce a monotone per-repetition ramp (a growth bound, an eviction trigger, a size threshold). Name the predicate or say "no such predicate found in the paths read", and list the paths you read.

## STEP 3 — ONE discriminating prediction

Write exactly one, in this form: "if the mechanism is <named site>, then <named change or measurement> lands the unchanged build's 9-repetition median within <N> ms of <value>, or removes the per-repetition ramp beyond <t>." It must be testable in the next card round by a build change or an arm configuration you can name, and it must not require a machine-characterisation experiment.

## PROHIBITIONS AND FORMAT

Zero card. No re-run of anything from R251/R252/R253. No machine nouns in a cause line (clock, thermal, power, box state, silicon) — the operator refused that class outright. No percentage of the anchor in your terminal; I compute those. No build, no patch files, no anchor touch, no decode work, no pull request. Deliver: STEP 1 table, STEP 2 numbered findings each with file:line and the quoted line, STEP 3 single prediction, and a closing list "still unnamed after this round". Bank the analysis script itself in the repo and run it by path, one result file per step, with a manifest so my own `md5sum -c` can run in a fresh clone.

Budget: 20–40 minutes of CPU. If a step is impossible from the tracked artifacts, say which artifact is missing and stop that step — do not invent a substitute.
