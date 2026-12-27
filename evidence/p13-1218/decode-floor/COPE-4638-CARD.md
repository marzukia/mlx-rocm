VERDICT: HELD

COPE-4638: adversarial audit of RULING-4638 (the floor wheel round-2 re-measure, the FAIL/regression verdict).

Scope: every assertion re-derived from the banked files read this run (the 45 round-2 per-run result files, round-2-analysis.json, the round-1 bank, the 12-26 inline-rerun bank, the wheel source diff, the 14 score-gate raw files plus comparison.txt). All figures recomputed from absolutes with the denominator named. Read-only run; no card time.

## PER ASSERTION

1. Candidate arm (258678ea) consistent with the round-1/R453c banked values - YES. Sources: round2-analysis.json plus the 15 candidate raw files (per-run wheel_so_md5 258678ea, repo_head c1a55be9); round1/raw/round1-analysis.json plus the 15 round-1 candidate raw files (same wheel 258678ea); round-1 REPORT.md (phi4 89.33 from R453c gate 2, same wheel). Recomputed: candidate lane 60.421/60.434/94.534/148.955/89.350 vs banked 60.389/60.297/94.718/148.574/89.33; deltas +0.03/+0.13/-0.19/+0.39/+0.02 tok/s (at most 0.4 percent). Raw steady medians match the analysis JSON to two decimals.

2. Floor arm per-face tok/s and paired (floor_on minus candidate) ms/rep vs its own 3-SE - YES. Sources: the 30 floor raw files (wheel_so_md5 f199ddcf, repo_head 86ce8545) plus round2-analysis.json. Recomputed: floor_on lane 14.854/15.413/22.070/27.145/14.748, floor_off 15.425/15.428/22.814/27.098/14.832 (gemma/nemotron/qwen35/llama32/phi4). Paired on minus candidate: +26040.93/+24699.09/+17769.43/+14331.74/+28929.95 ms vs 3-SE 3924.20/129.91/1522.60/1990.14/261.73 (denominator: 3 times the SE of the paired difference, n=3 pairs, recomputed from the raw per-run medians) = 6.6x/190.2x/11.7x/7.2x/110.5x, all significant. Slowdown ratio (denominator: candidate tok/s): 4.07x/3.92x/4.28x/5.49x/6.06x, the ruling's 3.9x to 6.1x. 80 percent line = 0.8 times the printed anchor (86.24/76.40/106.56/152.40/89.36, verified in the analysis); margin_to_80_line negative on all five.

3. Wide attribution (floor_off minus floor_on) within noise on all five faces - YES. Recomputed from the raw per-run medians: -1370.04/-33.51/-775.76/+26.73/-195.40 ms vs 3-SE 3991.61/265.38/1594.72/77.51/436.96 = 0.34x/0.13x/0.49x/0.34x/0.45x, all inside 3-SE. The lever is timing-neutral.

4. Memory proof - YES. Sources: the 45 raw files (packed_model_file_bytes, per-rep cache_peak steady max). Recomputed: model file bytes identical across all three arms on every face (5146448340/1807423488/4198750292/4075960320/3034147328); cache peak candidate 0/5.45/0/6.27/0 GB, floor 8.79/8.79/10.71/8.79/8.90 GB, matching the ruling's 0 to 6.27 vs 8.79 to 10.71.

5. Regression attribution to the PR#23-side changes via the paired protocol - YES, with refinement F3. Sources: per-run repo_head (candidate c1a55be9, floor 86ce8545); git diff c1a55be9..86ce8545 excluding evidence; git show a6840962 and 9b04fa19. Recomputed: the net source diff is exactly a6840962 plus 9b04fa19 plus docs plus the board gate script; a6840962's engine hunks are comments only (the identifier scrub); the only functional engine change is 9b04fa19 (qmm_canonical loses the !wide_qmv_eligible gate, wide_ok gains !qmm_canonical). The paired protocol isolates it: same machine, prompt sha and token count identical across all three arms on every face, 3 rotated pairs x 5 steady reps, per-run wheel stamps and repo heads banked. The attribution is supported; the functional cause is 9b04fa19 alone.

6. Score-gate artifacts - YES, with scope finding F2. Sources: the 14 score raw files plus comparison.txt; the 12-26 inline-rerun raw (wheel c9d6ea24); DATE-PIN-FIX.md for llama32. Recomputed: the control (the 12-26 inline rerun of the original inline wheel) reproduces the banked keys (gemma stream 927a1216 plus logits 202202b0; qwen35 stream 7066bfef). Floor wheel (f199ddcf, all 14 files status COMPLETE, bit-identical repeats, all paths match): generated tokens bit-exact vs the 12-26 banked raws (stream sha and full token list) for 6 of 7 faces in both wide configs (gemma, llama31, nemotron, llama32, mistral, phi4); qwen35 diverges in both configs (05add9c3 vs 7066bfef, first 12 tokens identical, first difference at index 20); logits digests differ for all 7 in both configs (gemma 202202b0 to aa77e0c5 on and 81a17f82 off); prompt identity Y for all 7 (sha and token count vs the 12-26 raws). Wide on vs off: streams identical for all 7 (verified per face); logits digests differ between on and off on every face.

## COPES FOUND

- F1 (class 10, unsourced status; class 2, stale artifact): the ruling's four-fetch says round2/ carries "45 per-run files, session.log" and that all files are "present and read", but at the banked tip f43a4386 the round2/raw directory holds only the 45 -unprofiled.json result files; session.log and the 45 probe logs are not banked in the repo (retained on the card box under /var/tmp/r453c-floor/). LOG-MANIFEST.json names all 46 with md5 and size, but its paths point at the card-box layout (round2/<face>/) and none of the 46 resolve against the banked layout (round2/raw/<face>/). The verdict does not rest on the session log: all 45 banked result files are self-contained (valid/complete/stream_stable true on all 45; per-run wheel stamps and repo heads; output_gate with full token lists).
- F2 (class 5, the label that clears a failure): "wide on/off outputs identical for every face ... the wide route is numerically neutral" is token-scoped: the streams are identical for all 7 (verified) but the logits digests differ between on and off on every face, so "the logits move comes from the small-M fix, not the lever" is not fully supported (the lever also moves the logits, with the argmax preserved). The FAIL verdict is timing-based and does not rest on this.
- F3 (class 8, the regression named as a follow-up): the C9 plan "bisect a6840962 versus 9b04fa19" is already resolved by the diff: a6840962's engine hunks are comments only and the functional engine change is 9b04fa19 alone. No bisect is needed; the fix targets the 9b04fa19 qmm_canonical/wide_ok hunks directly.

## REFUTED BY EXAMPLE

None. The ruling is a FAIL verdict with no ceiling or necessity claim for an exemplar to refute.

## THE GAP

- The llama32-3b 12-26 inline rerun failed prompt identity (the chat-template date deviation); the llama32 control chain runs through the date-pin run, byte-identical to the banked 12-26 key e8982977 per DATE-PIN-FIX.md. Noted, no verdict impact.
- The round-2 and score-gate probe scripts are not banked; only the raw results are banked.
- The wheel build logs (which source tree produced each wheel) are on the card box, not banked; the per-run repo_head plus wheel stamps are the banked provenance.

## CHEAPEST NEXT TEST

Revert the 9b04fa19 hunk on the floor branch (re-add !wide_qmv_eligible to qmm_canonical, drop !qmm_canonical from wide_ok), rebuild the wheel, re-run one face (gemma) at the paired protocol. Expected: gemma floor near 60 tok/s (the regression resolved, matching the candidate 60.42) against the current 14.85; a result still near 15 refutes the 9b04fa19 attribution and re-opens the diff.
