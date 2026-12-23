# ORDER R255 — the candidate gets its own spread, its own step, and the residency discriminator

ISSUED 2026-12-23 ~13:02Z by Cloudy, after RULING-4371 and the cope-1223aa audit. Bank to `evidence/p13-1218/r255-candidate-state/`.

## WHAT IS UNDER TEST (read it from the diff, not the branch name)

The graded wheel is library `2c9dfd4e…`, head `17b7e495` on `candidate/r230-candidate-a` — **"Candidate A, Q-in-registers"**. Verified by me at the source: `git diff --stat ff7bb258..17b7e495 -- mlx/ python/` = **`mlx/backend/rocm/flash_attention_wmma.hip` only (42 insertions, 27 deletions)**, and `mlx/backend/rocm/quantized/qmm.hip` is the SAME BLOB at both heads. The control wheel is `637ff91e…` at `ff7bb258`. Cite that in every terminal line; do not call the graded wheel "the packed-read build".

## MEASURED BASIS (from R252/R253, my own arithmetic)

The first steady repetition runs **5.35–15.02 ms faster** than the plateau in **14 of 14 processes** across two wheels and three sessions (candidate E3 step +7.33 ms; its rep 1 wall 121.8757 ms). At the same transition the dequant cache goes **hits 0 → 125** and peak memory goes **82.91 → 92.62–93.06 per cent** of the 17,095,983,104 B card, evictions zero throughout.

## VEHICLE (fixed)

Gated face phi4-mini, window A, unwrapped runner, prompt fingerprint `959d99f8…`, `R70_OUTPUT_GATE=1`, lock `/var/tmp/gpu.lock.1`, driver digest + wheel md5 printed per arm, the resolved environment (the four redirect variables) printed before repetition 1, per-repetition wall + the three region fields + the closure check (<= 0.14 ms) + identity + the allocator/cache counters.

## FIRST, ZERO CARD (before any arm)

Print from source, file:line, whether the dequant-cache residency and the scratch-mode decision are reachable **without a rebuild** (an environment variable or existing knob at `mlx/backend/rocm/quantized/qmm.hip:1000-1009`, `:1109-1117` and `:4393` — quote the definitions). If neither is reachable, make the **smallest** code change, build it, and print the new wheel md5 — that build is authorised by this order; no other build.

## ARMS

- **S1 — candidate, default settings, 4 fresh processes spaced ~90 s, 9 steady repetitions each.** Its between-process spread, which has never been measured.
- **S2 — candidate, one process, 27 steady repetitions.** Its own step and drift profile (is there a plateau at all, and where does the step sit).
- **S3 — candidate with cache residency defeated so steady-state `hits=0`, 4 processes × 9 steady repetitions.** THE discriminator. Print the resolved mechanism (knob or named edit) before repetition 1.
- **S4 — candidate with `scratch_mode` forced at `qmm.hip:4393`, 2 processes × 9 steady repetitions** (the doer's named prediction from R254).
- **S5 — candidate, redirect ON and redirect OFF, one process each, 9 steady repetitions, same session** — the in-session environment pair the audit says is missing.
- **S6 — reference yardstick arm at the head and again at the tail of the session** (context; the frozen anchors are untouched).

Card, if all arms run: ~15 processes × ~8 s ≈ 120–140 s of active card, inside roughly 20 minutes of clock time including the spacings and any build. Hard stop **300 s of active card**; ONE attempt, no retry; stop at any failed gate.

## READS, PRE-REGISTERED (written now, reported DISJUNCTIVELY — each variation source on its own line, never silenced by a conjunction)

- **(a)** S3 medians land **within 3 ms of the candidate's first-repetition level (~121.9 ms)** → residency is the plateau cost; the campaign target becomes paying for the packed path without the full-width copy (structure, legal under the precision rule), and only the S3 design may cite the 127.2232 ms line, with its position label printed.
- **(b)** S3 medians stay **within 3 ms of the plateau (128.7–128.9 ms)** → residency is NOT the plateau cost; the step has another cause; the next step is a code read naming a different site, not another card round.
- **(c)** S4 lands within 3 ms of 128.9090 ms, or removes the step beyond |t| ≥ 3 → the doer's named site is supported; otherwise it is REFUTED and recorded as refuted.
- **(d)** S1's four medians spread **< 2 ms** → the stability lead gains support (still never a law); spread **≥ 4 ms** → the asymmetry lead DIES in this round.
- **(e)** S5's two arms differ by ≥ 2 ms beyond their own standard errors → the redirect still matters, labelled in-session; within 2 per cent → the environment question is CLOSED for gate purposes.
- **(f)** Either S6 reference arm lands outside **±5 per cent** of the frozen anchor face → the whole round is CONTEXT ONLY and no percentage from it reaches the operator.
- **(g)** Any arm whose identity gate is not MATCH, whose closure exceeds 0.14 ms, or that dies: named, excluded from its arm's read, and its card time still counts as spent.

## FORBIDDEN

No percentage of the anchor in your terminal (I compute those). No machine nouns in a cause line. No anchor touch. No decode work. No pull request. No vLLM. Do not re-run a graded arm to improve a number. One result file per process; a DONE line on every exit path including aborts; the analysis script banked in the repo and run by path, with `MANIFEST.md` + `MD5SUMS` refreshed in the same commit as any edit to a banked file (my new control from RULING-4371).
