VERDICT: WEAK

COPE-4650 judgement audit. The direction of RULING-4650 is supported at the dispatch snapshot, but the exact-current-terminal claim and matched-basis performance reading are not fully supported.
Audit target: record head `0519780c3dead460f3ee6e43b2a2fa4ec643dd0b`; brief PR head `0243e670aa3e499b01c87d3a5e7f264b461f6587`; run 4697 dispatch `2026-12-28T01:46:17.937Z` (fleet run record).
Last observed terminal movement: hosted and `/srv/fleetwork/mlx-rocm.git` `git ls-remote` at `2026-12-28T01:49:57Z` resolved PR #23 to `b245e8b7e11a3c34c0824eebca99c62e87fc9975`; this is later than dispatch and is reported, not silently substituted for the brief head.
Read-only judgement audit: no compile, build, benchmark run, model load, or source edit; the only repository write is this card. Scratch archives and gate copies are under the auditor home.

## PER ASSERTION

A1 — YES for the stated ruling and checksum claim; exact-commit provenance is qualified below.
Source read this run: `0519780c:evidence/p13-1218/decode-floor/RULING-4650-exact-pair-void.md:1-22`; `0243e670:evidence/p13-1218/jimmy-correctness-20261226/full-output-base-head-20261228/MD5SUMS:1-14`, `RAW-FILE-LIST.json:31-34`, and `session.log:1-12`; a fresh `git archive` extraction under `$HOME`.
What it says: RULING-4650 line 3 rules VOID WITH RERUN as a gate result; line 8 records 13/14 and the probe mismatch. Fresh extraction gave 13 OK and one FAILED entry for `r452_whole_output_probe.py`; actual MD5 `bafa622360de813900451109586f7143` differs from recorded `26fe8070b3f5ad030e93fbc538e230be`, while the session names executed original `6b076599824208d24712b9a169a28b5e`.
Follow: YES. The checksum defect and the ruling are directly reproduced; this is not a claim that the later rerun bank is identical.

A2 — YES for a whole-output diagnostic, not gate clearance.
Source read this run: both `base/phi4-mini-unprofiled.json` and `head/phi4-mini-unprofiled.json` at `0243e670`, plus `whole-output-key.json:3-17`, both `probe-tail.log:3`, and `REPORT.md:4,20-21`.
What it says: both arms report `valid=true`, `whole_output_bank_match=true`, `tail_oracle_match=true`, and `tail_end_garbage=false`; independent parsing found six `generated_token_ids` arrays per arm, each length 512, all equal within each arm and across arms. The key names full-stream, tail-stream, tail-text, and tail-quality rules; the report says diagnostic only and `output_gate.status` is `DISABLED`.
Follow: YES. The earlier first-token-only evidence gap is narrowed by a banked whole-output key and tail oracle, but no gate or merge clearance follows.

A3 — YES for the quoted arithmetic; NO for a matched-basis performance or gate interpretation.
Source read this run: the same raw JSONs' `steady.decode_walls_ms`; `0519780c:harness/pins/llama-anchors-9070xt-1209.json:23-35`; `0519780c:evidence/p13-1218/BOARD-MANIFEST.json:113-127`.
Recomputed from absolutes: base median decode wall `5583.50167889148 ms`, so `511*1000/5583.50167889148 = 91.519628610813 tok/s`; percentage denominator is the frozen printed `111.7 tok/s`, giving `81.9334186310%`. Head median `10307.611350901425 ms`, so `511*1000/10307.611350901425 = 49.575016228693 tok/s`; `44.3822884769%` of that same anchor. Five paired head-minus-base walls give median `4724.852786865085 ms`, sample SD `197.378500354098 ms` (n−1 denominator), and `3*SD/sqrt(5) = 264.811046453238 ms`. The record board row gives `100*72.5113/111.7 = 64.9161145927%`; its blob is identical at `0519780c`, its parent, and prior record `76bf7ed8`, and is absent from the PR branch.
Basis finding: the pin has `gen_n=512` and `eval_ms=4584.753`, so `512/(4584.753/1000) = 111.674500240253 tok/s`, printed as `111.7`; the lane numerator is `511` over median decode wall. Thus the percentages are diagnostic consistency checks, not a matched ruler or board update.
Follow: YES for every quoted number and for the assertion's different-basis label; NO if those percentages are used as a matched performance gate.

A4 — YES at the dispatch timestamp; CANNOT TELL for the final/current terminal.
Source read this run: fleet run 4697 record (`dispatched_at=2026-12-28T01:46:17.937Z`); GitHub API check-runs/status for `0243e670`; PR #23 comments/timeline; a targeted later API read; fleet ledger entries `2570-2572`.
What it says: at dispatch the brief head had five `success` and four `skipped` check-runs and commit status `pending`; the head commit time was `01:33:55Z`, and no review comment after that update existed before dispatch. Review 4693 appears at `01:48:39Z`, after dispatch; commit `b245e8b7` appears at `01:49:35Z`. The later check-run read at `01:50:20Z` shows one `success`, four `skipped`, and four `queued`, with status `pending`; ledger `2572` reports review 4698 running.
Follow: YES for the explicitly dispatch-scoped assertion. CANNOT TELL for a final terminal because the terminal moved and no CI wait or worker poll is permitted in this run; the open PR, pending status, and absent completed fresh review still do not support merge readiness.

## COPES FOUND

- Stale number / unsourced status — RULING-4650 lines 9 and 20 and A4 are dispatch-time facts, not current-terminal facts: the API and ledger show review 4693, head `b245e8b7`, and later queued checks after the brief snapshot.
- Wrong denominator / unmatched basis — RULING-4650 line 14 pairs a `gen_n−1` lane rate with a `gen_n` frozen anchor; `cope-1225c-CARD.md:3,15` already identifies this basis defect, and `RULING-4531.md:20,24` retains the comparability finding and requires pre-registration.
- Mechanism story told as measurement / provenance — RULING-4650 lines 7-10 call the bank an exact PR pair, but `PROVENANCE.json:5-6` and both raw arms name measured head `39a50e7d70a6e6586a6f3645ed914e8bd9369250`, not `0243e670` or `b245e8b7`; `git diff 39a50e7..0243e670 -- mlx` and `git diff 39a50e7..b245e8b7 -- mlx` are empty, so code equivalence supports a code diagnostic but not exact-commit provenance.
- Footnote doing the void's job — RULING-4650 lines 20-22 leaves the checksum/terminal blockers as the visible reason while prior findings at `COPE-FLOOR-20261227-CARD.md:47-65` and `RULING-4645-gate0b-rerun.md:14-17` remain open; no gate closure is claimed, but those findings are not closed by this card.
- No new hardware-excuse, regression-named-as-follow-up, self-graded-pass, or skipped-rollback hit was found in the scoped sources; the head arm is valid, so the rollback condition in RULING-4649 line 19 is not triggered (`pair-analysis.json:22,30`).

## REFUTED BY EXAMPLE

- Basis counterexample: `evidence/p13-1218/r452-board-protocol/cope-1225c-CARD.md:3,15` recomputes the same `gen_n` versus `gen_n−1` mismatch and says the verdict can stand while the percentages are broken on basis; this refutes treating the quoted percentages as convention-invariant measurements.
- Known-good/rollback exemplar: RULING-4649 line 19 requires a rollback arm only if the PR-head arm fails; the old bank's `pair-analysis.json:22,30` says `known_good_rollback_required=false` and `REPORT.md:18` says the head passed, refuting a skipped-rollback finding for this pair.
- Explicit no-exemplar-found search: a `git grep -n -m` over record `evidence/` and `harness/`, plus the complete returned project ledger, found no new operator ruling resolving the pin `gen_n=512` versus lane `gen_n−1=511` numerator basis; `COPE-FLOOR-20261227-CARD.md:57,65` records the same absent complete reference/ruling artifact.

## THE GAP

- Current terminal: the last direct API read is not a completed terminal; review 4698 is only a ledger-reported running status, and no CI wait or worker poll was performed.
- Exact provenance: the raw pair measures `39a50e7d`, while the PR terminal advanced through `0243e670` to `b245e8b7`; empty `mlx` diffs establish code equivalence, not identical commit identity.
- Prior audit findings still open: C17 scope and C25/config remain carried by `RULING-4647-gate0b-contain.md:15-16`; battery score flags, missing probe logs, missing current MTP measurements, and the incomplete raw seven-face reference set remain listed at `COPE-FLOOR-20261227-CARD.md:47-65`; frozen logits exactness and the incomplete gauntlet remain blocked by RULING-4650 line 20 and the rerun `REPORT.md:26-27`.
- Process findings still open: hall-monitor #1285 (push verification) and #1286 (post-terminal neutral commit) were read through the GitHub API and are open; ledger `2555` and `2559` are status reports, not independent proof of closure.
- Named exclusions asserted by Cloudy alone and not independently adjudicated here: frozen anchor values are operator-owned; vLLM state is untouched; the correctness-fix choice and merge decision remain the operator's.

## CHEAPEST NEXT TEST

On the next terminal, do one read-only four-fetch of the current commit's check-runs, commit status, PR comments, and a fresh archive `md5sum -c MD5SUMS`; do not start another benchmark unless the code head changes.
Expected outcomes: 14/14 checksums plus valid arms, full-output matches, tail-oracle matches, and 512-token equal arrays correct only the checksum defect and remain diagnostic; any failed checksum or flag keeps VOID WITH RERUN. Completed checks with no failed/pending entries plus a fresh review make the terminal eligible for the operator's merge decision; queued, failed, skipped, or absent review keeps it not merge-ready. A changed raw `repo_head` or nonempty `mlx` diff requires a new exact pair; an empty diff permits only an explicitly labelled code-equivalence diagnostic.
