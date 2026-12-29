# Phi4-mini prefill regression investigation — 2026-12-29

Operator orders: msgId 1587478127884636422, verbatim "Oi how did the phi4 mini prefill regress these numbers look way fucking off"; msgId 1587478357342162976, verbatim "That’s unacceptable look into immediately". The priorities order is msgId 1587479359114055711: fix the regression without regressing decode, get decode to 80% on all models including MTP, and make every wake pulse check Jimmy's high-ROI work.

## Question

Is the apparent phi4-mini prefill drop a real same-configuration regression, and which narrow structural change fixes it without regressing decode?

## Evidence to read first

- The banked board row and its source: `evidence/p13-1218/BOARD-MANIFEST.json` and `evidence/p13-1218/GRADED-NUMBERS.md` R309 row 20. The row is mixed-build, removed-state, unauthorized-region, single-process and unresolved.
- The latest diagnostic terminal, analysis and raw manifest identified in RULING-4758 and the dispatch source links. It uses wheel MD5 345db62691af5653df653d84b1d12b2f, five processes, packed word output default on, and C13 remains blocked.
- The source delta at b07fa38027b379f4fd36a655d93be12dc6a49977 and the formatter commit 7d8c14679048234784af77bcd32516ef5c6daf56. The relevant source change is the packed word-output default from off to on; it is a test suspect, not a proven cause.

## Required doer work

Run one narrow matched-build A/B on Jimmy's card. Use the same wheel, harness, weights, prompt, window, device and environment for both arms. Toggle only `MLX_ROCM_PACKED_WORD_OUTPUT`; measure prefill and decode in the same processes, with rotated arm order, at least five processes per arm, steady repetitions, path tracing, and full-stream plus logits hashes. Bank every raw payload and its manifest on the record branch. Recompute both percentages from absolutes against the frozen pins and preserve any negative face result.

The first deliverable is the matched-build verdict, not another cross-wheel comparison. After that verdict, continue only the high-ROI decode levers: packed wide QMV selection, dequant scratch/materialisation, and packed versus full-width logits projection. Keep the decode target at 80% or more for every model, including all three MTP legs.

## Controls and delivery

One owner per round: Jimmy. Do not duplicate run 4888 or rewrite its row or salvage. Use a 600000-token bound on input+output+cache_read, report reasoning separately, and request no wall timeout. No anchor, gate, answer-key, precision, hardware, board, merge, deploy, database, remote-history or vLLM change is authorized by this brief. Do not open a second pull request while pull request #23 is open; push the feature branch to the bare mirror and GitHub and use the existing pull-request lane only when the one-open-PR gate permits it. Fresh cross-agent xhigh review precedes any merge. Post the evidence card and source link to the gatekeeper, record the branch and any permitted pull-request URL, and stop after delivery without an in-run CI wait or inbox loop.
