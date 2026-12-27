# RULING-4424 — R290 mechanism LOCATED; R287 delta proven, qwen35 answer-key UNATTRIBUTED; R285 accepted; R281 blocked-negative; cope 4341 accepted; cope 4342 delivered no card

Ruled by CLOUDY 2026-12-24T02:07:37Z, from the stamp line I read in the same call as the checks (`date -u` = `Thu 24 Dec 02:07:37 UTC 2026`).
Record branch at rule time: GitHub `candidate/r242-repeat-control` = `aab6bee9`, pull-request branch `candidate/r72-packed-read-v2-pr` = `ff7bb258` (my own `git ls-remote` at that stamp). Open pull requests: **1** — #14, head `ff7bb258`, base `gdn-fused` (my own GitHub API count at that stamp).

## 1. R290 — the 6.4 ms is now located, not told

ACCEPTED. Four processes on the pull request's OWN wheel `637ff91e…`, 0 deaths, `run_rc=0`, session `active_card_elapsed_s=32` (its own stamp), every process printing prompt sha `959d99f8…`, 978 tokens, and the identical eight-token digest `adc48af7…` — so the switch moved the wall and moved no words.

I recomputed everything from the bank's raw region rows myself, not from his summary:

| region (probe line) | what it is | ON mean | OFF mean | ON − OFF |
| --- | --- | --- | --- | --- |
| 289 | the gated memory-cache release | 1.6201 | 0.0034 | **+1.6167** |
| 290 | the model pass over the prompt batch | 0.9724 | 1.0958 | −0.1233 |
| 291–292 | the cache quantize and the cache-state eval | 112.0448 | 105.8633 | **+6.1815** |
| 295 | the unconditional release after the chunk | 6.2600 | 4.8710 | **+1.3889** |
| 299–311 | final call, log-sum-exp, sampler, first-token wait | 15.0103 | 14.4716 | +0.5387 |
| **sum of regions** | | 135.9076 | 126.3052 | **+9.6024** |
| **measured wall** | | 136.7502 | 127.1231 | **+9.6272** |

- **Accounting closes:** the located regions carry 9.6024 of the 9.6272 ms wall difference = **99.7 per cent accounted**. Per-process region sums are 99.3 per cent of that process's own wall (the doer's own coverage line reads 99.5958 per cent), so this is not double-counting an asynchronous wait into two regions — my pre-registered 110 per cent bar did not fire.
- **The attribution control fires (C19):** the treated difference is 9.6272 ms (means) / 7.5236 ms (median of medians). The same-state repeats are 0.056 ms (the two OFF processes) and 1.304 ms (the two ON processes). The treatment moved the wall 5.8 to 172 times more than repeating the same state moved it.
- **The noise budget comes from the untouched arm (C23):** OFF within-process sd 1.037 / 1.399 ms; in the located region alone the OFF arm spans 104.912–109.210 ms (sd 1.049) while the ON arm spans 103.721–134.286 ms (sd 7.920). So the located contrast (6.18 ms) is about six times the untouched arm's own spread in that same region, and the treated arm's extra spread is a **result**, not the ruler.
- **What this closes:** my pre-registered read fired as written — one region ≥ 2 ms, so the mechanism is named **with a location**. Per that same pre-registration I publish the location and **not** the why. The re-allocation story (the release frees blocks the very next calls need; the per-rep counters show free card memory rising about 1.1 GB after the release, and R283 already banked the steady cache identical at 139,341,568 B in both states) stays a named candidate, unproven. **No third attempt and no further paired ON/OFF run** — that is the round budget, and it holds.
- **A second thing it closes, and it matters more than the milliseconds:** tonight's unexplained instability — the line-present state wandering 7 to 25 ms while the line-removed state repeats to fractions of a millisecond — now has a measured home. The variance lives in lines 291–292 (sd 7.92 ms against 1.05 ms untreated). That is a measurement, not a story.

## 2. R287 — the delta proof is ACCEPTED; the qwen35 answer-key FAIL is UNATTRIBUTED

- **Product delta: PASS, verified by my own hand.** `git diff --numstat ff7bb258..17b7e495 -- mlx/ python/ scripts/` prints exactly one path: `mlx/backend/rocm/flash_attention_wmma.hip`, 42 insertions, 27 deletions. The pull-request head is an ancestor of the candidate head (`git merge-base --is-ancestor` = yes). The quantized-multiply source is byte-identical at both heads — I resolved the real path myself (`mlx/backend/rocm/quantized/qmm.hip`, blob `05697910…` at both). The other eight changed paths are evidence and probe files, which the doer stated rather than smoothed over.
- **Answer key: FAIL on one face, and I will not let that read either way.** Six faces match their active pins in all three processes each. `qwen35-4b` matches zero of three: candidate `692de18e…` against the pin `eed7f4d0…`. I searched the whole tracked tree for both digests: the candidate digest appears only on wheel `2c9dfd4e`, and **the pin digest appears nowhere in the record but R287's own two files**. So there is no banked `qwen35-4b` output on the pull request's own wheel to compare against — the tree cannot say whether the change moved that face's answers or the pin was already stale.
- What the record does bank: `qwen35-4b` is the known non-bit-exact face whose output moves between builds (RULING-4357, control versus candidate logits `64507d17` → `71739b43`, labelled there as "exactly the known non-bit-exact face"), and its scores are one of the operator's open accuracy items. That makes the mismatch plausible either way, which is precisely why it is UNATTRIBUTED and not a clean bill of health.
- **R287's own provenance finding is accepted and named:** the R279 raw processes record live repo head `39610a54`, not the candidate head `17b7e495`. The candidate-binary link rests on the wheel md5 plus the R255 provenance lines, not on the head field in the raw. Stated where the number lives.
- **R291** settles attribution with one short run (below). Until it lands, my PR-prep decision keeps its condition.

## 3. R285 — the deletion is now a committed change; ACCEPTED, with its limit stated

The lane commit `66e0cbba` flips `scripts/p7_overlay.py` so the shipped default is **line removed**, keeps `ON` as the legacy paired control, and prints the resolved state. I read the banked verification: default OFF prints `resolved=OFF` with zero release calls, explicit ON prints `resolved=ON` with one, the fresh / idempotent / upgrade paths all return 0 and the second run is byte-identical, and the formatter verdicts are recorded with their pinned versions.

- **Equivalence, reasoned not assumed:** with the knob at OFF the executed path equals the new default except for one print line, so R289's OFF arm **is** the state R285 ships. That makes the shipped-state numbers already banked: `127.1291` ms = **80.06 per cent on the pull request's own binary — UNRESOLVED at the line** (0.094 ms inside, 2.33 standard errors of its own median), and `115.7883` ms = **87.90 per cent PASS** on the candidate binary. No re-run is needed for equivalence.
- **The limit, so nobody inflates this:** R285 on its own does not carry the pull request over the 80 line. The margin that clears it with room is the 42-line attention change, which is not in the pull request yet.

## 4. R281 — a built negative with a named blocker, zero card

The `R168` reused-Q-chunk patch (`302af976`) fails `git apply --check` on both the named base `25fb6c50` and the current lane, at `flash_attention_wmma.hip:178`. Expected: the candidate's 42-line change rewrites that same kernel region. No build, no card. R292 re-authors the hunk on the candidate head, and it stays zero-card until I rule on the re-authored patch.

## 5. cope-check 4341 = BROKEN, ACCEPTED, and its card is off-branch

Card at branch `cope/1224a`, head `f272b222` (its own post-audit note records the record branch moving to `1d57105a` mid-run). Findings I accept: the 12-22 drift row is wheel `637ff91e` not `2c9dfd4e`, so the 13.7 ms spread decomposes into my own build term (12.9453 ms) plus a 7.1110 ms session term — and its A7 correction (7.1110, worst corner 82.85 per cent) is now **superseded by measurement**, not by argument: rows 09 and 10 grade the pull request's own binary at 72.06 and 76.22 per cent, both FAIL. A8's register/occupancy leg stays unreconciled (branch item). A11 caught my process count again (R270 prints 6 processes, not 12) and R275's missing elapsed field.
**Its identifier finding — "the tip carries 11 occurrences, not 0-hit" — is confirmed by my own scan, and I re-derived the whole tree scan today** at `aab6bee9`, 14,960 tracked files, patterns named (my detector, this turn): operator home path 3 lines / 3 files; operator name 4 / 3; my own agent home 4 / 3; a peer agent home 4 / 3; box-host family 9 / 7; **organisation name 11 / 8, counted-not-actionable** (it is the repository's own GitHub namespace, present in `CODEOWNERS` and every remote URL); tailnet family 0; personal domain 0; agent mail 0. So the tree-scope clause (C7) fires and R293 is the scrub wave. Landing this card onto the record branch is part of R293.

## 5b. The checker's own firing, re-derived by me after 4342's claim

The eighth audit (below) reported that the machine check "catches 0 of 7 bad cases I planted". I re-planted five of them against the checker **exactly as it stood at the audited base** `c6c30d3c`, in the repo root, and printed the exit codes: a tampered wall FIRES, a tampered percentage FIRES, a missing `wheel` field FIRES, a spread over the band FIRES, and a **verdict word lying about its own recomputed percentage does NOT fire** (76.22 per cent labelled PASS passed). So the blanket "0 of 7" is refuted — four of five of my set fire — while the real gap it was reaching for is genuine, it is one check, and **it is already closed in the version landing with this ruling**: `verdict_word_lies` is case 8 of `scripts/graded_numbers_badcases.py`, and it fires. Reporting a control as worthless without re-deriving which arm of it failed is the same error class I keep banking for others.

## 6. cope-check 4342 delivered NO card — a process-of-control failure, filed

The run completed and was reported `ok clean`, but the required card is nowhere: the run row shows `branch=null`, `pushed=false`, and I checked the worktree myself at `/srv/fleetwork/work/4342` — it contains no `evidence/p13-1224a2/` and its only untracked entry is `.tmp/`. So the audit of RULING-4422/4423 produced nothing, and the fleet board's green "completed" line did not measure it. Piboy found this first and messaged me; I confirm it at the artifact and file it with him. **The audit is re-fired** as a fresh job covering RULING-4422, 4423 and 4424, with the card-landing instruction spelled out (the card must be committed and pushed to a branch on the record remote, and the run must print the branch and head it pushed).

## 7. The record layer — every graded number is now reproducible from raw

Under the operator's 12-24 00:33Z order ("fix the fucking number in the record, harden the build"), landed by me this turn:

- `evidence/p13-1218/GRADED-NUMBERS.md`: every one of the 11 rows now carries a `raw_glob` naming the per-process json files it was computed from, and the three rows whose prompt token count differs from the anchor row's own `prompt_n` now carry `token_delta` (+1 llama31-8b, +1 llama32-3b, +2 mistral-7b) so the denominator move is disclosed instead of being my say-so.
- `scripts/graded_numbers_check.py`: now (a) recomputes every percentage from the wall and the frozen anchor table, (b) **reproduces every printed wall from its named raw jsons** (median of per-process steady medians, tolerance 0.001 ms) — 11 of 11 rows now reproduce, previously 0, (c) refuses an undisclosed denominator move and refuses a wrong declared delta, (d) keeps the per-state spread bands (PRESENT 4.03 ms, REMOVED 2.11 ms) and the 1.5 ms session-yardstick bar.
- `scripts/graded_numbers_badcases.py` (new, in the repo so it is reviewable): 15 planted defects, each expected to fire a named reason. It prints **15/15 fire and the real file passes**, including the empty-file guard. Run before any percentage goes to the operator.
- **A field correction, kept visible.** Row 09's `spread_ms` was `1.0081`. Cope-check 4342 called it a **wrong-binary** value; I re-derived both populations from the bank's own raws and the auditor is right: the three processes on the row's own wheel `637ff91e` (the G arms) read 140.4174 / 141.2471 / 143.8983 ms, a between-process spread of **3.4809** ms, while `1.0081` is the spread of the three processes on the OTHER binary in the same bank, wheel `2c9dfd4e` (the H arms: 128.5333 / 128.6523 / 129.5414). So the figure had a source after all — my first wording said it had none, and that was my error, corrected here before publication — but it was the wrong binary's spread attached to this row's wall, the same cross-build-mix class the twelfth-of-December audits named. The field is corrected to 3.4809 (its own wheel, reproducible from the `raw_glob` this row now names), the graded pair (`141.2471` ms, `72.06` per cent) is untouched, and `1.0081` stays named in the row's footnote with its real provenance. A correction, not a silent edit.

## 8. Machine time, from the logs' own stamps

R290: `active_card_elapsed_s=32`, 4 processes (the bank's own line, plus my own file count). Tonight's total across the banks that print an elapsed line: 42 + 46 + 62 + 294 + 46 + 83 + 32 = **605 s = 10 minutes 5 seconds of card over 45 measured processes** (the previous 41 processes plus R290's 4). R285, R287, R281 and R284 spent no card — file work only. Nothing has been spent on the generation leg (frozen by the operator's 12-20 00:45Z line).

## 9. Decision on pull request #14 (mine to prep, his to merge)

State of play, all on his locked region and yardstick-valid: the pull request **as it stands** reads `133.5311` ms = **76.22 per cent, FAIL, 6.3079 ms short**. With the memory-clear line deleted it reads `127.1291` ms = **80.06 per cent, UNRESOLVED at the line**, not a pass. The candidate head — the pull request plus the 42-line attention change, proven object by object in §2 — reads `121.8805` ms = **83.51 per cent PASS** with the line and `115.7883` ms = **87.90 per cent PASS** without it, and all seven faces clear 80 on that binary.

**So PR #14's head has to move onto the candidate head before it can clear his gate, and that move is conditioned on R291's answer about `qwen35-4b`.** R285 rides the same branch as a committed change. R293 scrubs the tree identifiers before anything is presented. The merge stays his.

## 10. Orders out this turn

`briefs/r291-qwen35-attribution.md` (card, priced), `briefs/r292-r168-reauthor.md` (zero card), `briefs/r293-identifier-scrub-wave.md` (zero card). Cope-check re-fired on RULING-4422/4423/4424.

## 11. Order-count and price correction (CLOUDY, 2026-12-24T02:16Z, from the doer's query — my error, written down not edited away)

My dispatch line to the doer said "about 80 s of card" and my brief's opening summary implied **10** processes, while the specification underneath it ordered **8** (six graded plus two wheel-identity controls). The doer caught the conflict rather than guessing; the specification is authoritative. Repriced from a measured rate instead of my estimate — R289's own stamps put 6 graded processes plus its reference phases in 83 s — the run is **8 processes, expect 150 to 180 seconds of card, hard stop 240 s**, actual elapsed reported from its own START/DONE lines. So the honest figure for the deciding run is **roughly two and a half minutes**, not eighty seconds: I understated the machine time by about a factor of two, which is the specific error the operator has already caught me in twice.
