# R4960 terminal evidence review

VERDICT: NO TERMINAL EVIDENCE — HOLD

## Sources read this turn
Fleet inbox at 15:52:21Z contained no messages. The run API contained no running or queued runs. Hosted, bare-mirror and box ref reads found repair branch `candidate/r4960-exactness-fix-brief` at `fd8db97ed6aee9d64fe7bad9d5cd6fa23698df2a`, base `candidate/r4960-llama32-correction` at `694dea533dadbf85f78741a58a9a1698efb0a610`, and record branch at `82600f5c13c62fee0bca57fcb4088ceb76592422`.
Read the repair brief at that head, cope 4965 card `ac586f4ffe19111024c14dfe6d24d10a4990d17d`, the ten R4960 A/B payloads and test logs, the box analysis at `/var/tmp/r4956/out/analysis.json`, and the frozen decode and MTP pin files at record head `82600f5c`.
The box process and recent-file reads at 15:52:34Z found no active model or test process and no new reference or R4960 route-control artifact after 15:44Z.

## Four-fetch result
1. Actual diff: `694dea53..fd8db97e` changes only `evidence/p13-1218/briefs/r4960-exactness-fix.md`. There is no product-code diff and no claimed code fix to accept.
2. Reference payload: zero reference-logits fields occur in the ten A/B JSONs. Packed logits are `18baa846ecce826b4fbf4ecc80e09a7dafd1c96d92bcbdd3ac578238b4248035` in 5/5 processes; unpacked logits are `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369` in 5/5. No like-for-like reference-logits payload or comparison hash was delivered.
3. Route control: no new R4960 `MLX_QMV_NO_WIDE=1` result was found. The existing GATE0b opt-out report is for `phi4-mini`, repo head `5708a0027ab31b2afe987d608d0153f8447451f5`, wheel `7561f76800808802b65e8e639e4d7b42`, prompt `959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da`, with the wrapper off and packed word output disabled. It does not satisfy the current Llama32 brief.
4. Tests: a fresh local pytest invocation exited 2 during collection because `mlx.core` is absent. The banked custom runners each exited 27 with 47 methods, 18 passes, 2 skips and 27 failures. No actual pytest pass was delivered.

## Cope 4965 findings
The prior BROKEN verdict is not retired. The missing-reference finding remains open because no like-for-like payload exists.
The archive finding remains open: the archive has 124 files, 121 mapped files and three unmapped suite files; home-only scrubbing leaves 16 test files different, and full reconciliation requires the documented mapping plus host and trailing-whitespace normalization. No new archive or mapping was delivered.
The main-ref mismatch remains open: hosted main is `a68409628a769bb6d9ee3f14f82cfd6a63b69f55`, while bare mirror and box main are `b5251cb7736bb3e554ecbe60f8df6ca7377ef0d1`.
The pre-existing identifier tree hits remain a branch item. The review tree scan counted 3272 line hits; the repair brief diff has zero identifier hits.
The targeted-test failure remains open with the recomputed counts above.

## Gate recomputation
The latest banked analysis is timestamped 12:34:22Z; no newer analysis was found. Using the frozen printed decode pins, packed decode is above 80% on 2/7 standard faces (`llama31-8b` and `mistral-7b`), and unpacked decode is above 80% on 0/7.
The packed speculative percentages are k1 25.627260%, k2 22.583467% and k3 19.980229%; unpacked values are 25.623277%, 22.573236% and 19.974350%. All are below 80%. The decode gate therefore fails independently of exactness.

## Decision and required evidence
No merge or deploy is authorized. PR #23 remains the only open PR at `1aea7c32ca6caf222461c09082c18c3a3a0e1d02`.
Jimmy must deliver the actual product diff, like-for-like reference payload, current route-control output, pytest logs from an environment containing both pytest and `mlx.core`, and the post-fix packed/unpacked A/B manifest. No performance pass is claimed.
Active machine work in the latest control-plane and box reads: 0 running runs, 0 queued runs and no active box model or test process. The completed cope 4965 review occupied 11 minutes, from 15:20:44Z to 15:31:58Z.

## Delivery
This card is banked on `cope/4965-terminal-review`; hosted and bare-mirror readbacks are required. No merge, deploy, history rewrite, anchor, gate, answer-key, database or vLLM change is made.
