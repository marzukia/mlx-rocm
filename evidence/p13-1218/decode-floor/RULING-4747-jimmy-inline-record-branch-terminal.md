# RULING-4747 — Jimmy inline record-branch decode terminal

VERDICT: FAIL-with-findings — measured decode diagnostic only; not a graded gate pass. Pull request #23 remains HELD.

## Evidence read this turn

- Fetched Jimmy's fleet say and both linked artifacts. The exact payload copies are banked under evidence/p13-1218/decode-floor/jimmy-inline-266a2c795/; their MD5 values are 813ae92fdffeb2b8fd38eceba8497ec2 for TERMINAL.md and eb5488c119cb37dbe20470295078d4be for ANALYSIS.json. The analysis contains 20 run rows: five processes per arm, five steady repetitions per process, and all per-run check flags true.
- Commit 266a2c795a6860804bf8c704f20d959e5523b700 exists on hosted GitHub and the bare mirror. Its parent is 70e1ba3e5252dce217791e2e6f39416bd4921a2e, and the commit changes nine evidence files, not engine code. It is an ancestor of the current record tip 102e3bd5a56a36e255609e19cacf2c20bc54c7eb: local ancestry returned 0, and GitHub compare returned status=behind with the executed head as merge base. The named base 49898b4e1a185f6b8d4cb999577532cb79140dc1 exists and is an ancestor of merged main a68409628a769bb6d9ee3f14f82cfd6a63b69f55; the executed head is not an ancestor of that main (ancestry rc=1). The base-to-head diff contains 17,387 files. Under C25, this is a branch-built candidate compared with a main base, not a merged-main graded board measurement.
- Pull request #23 remains open at head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02, with mergeStateStatus=BLOCKED and reviewDecision=REVIEW_REQUIRED. GitHub returns zero reviews and combined status pending with zero statuses. Its nine returned check runs comprise five successful and four skipped results; no link-check entry appears in the returned names. The repository has one open pull request.
- The banked board checker returned 0. Independent recomputation from the manifest gives 10 rows and 0 at or above 80% decode; minimum 10.067700371260102% and maximum 79.24431192660549%. No board row changed.
- Independent arithmetic from ANALYSIS.json and the frozen pins gives phi4-mini head median 89.370579933 tok/s = 80.009471740% of the frozen 111.7 tok/s anchor. Its paired head-minus-base median is 66.061039371 tok/s with range 0.279286872 tok/s. Against the banked board value 72.5113 tok/s = 64.916114593%, the diagnostic delta is +16.859279933 tok/s and +15.093357147 percentage points. The probe base arm, 23.293426358 tok/s = 20.853559855%, is context only.
- The same recomputation gives llama31-8b head median 86.794223043 tok/s = 83.536307067% of the frozen 103.9 tok/s anchor. Its paired head-minus-base median is 62.722354035 tok/s with range 0.320050188 tok/s. Against the banked board value 70.5369 tok/s = 67.889220404%, the diagnostic delta is +16.257323043 tok/s and +15.647086663 percentage points. The probe base arm, 24.069175623 tok/s = 23.165712823%, is context only.
- Both faces report full token-stream matches across all five pairs, but logits_match_across_arms=false and stream_bank_match=false for every arm. ANALYSIS.json contains zero prefill fields and zero slow-mode fields. The frozen prefill anchors are 9609.1 tok/s for phi4-mini and 2879.7 tok/s for llama31-8b; no new prefill rate, percentage, or deficit exists in the artifacts.

## Ruling

- The terminal is usable only as a decode diagnostic. It is FAIL-with-findings at the gate: the executed head is branch-built rather than merged-main, the measurement covers decode only, exactness comparisons fail, and the analysis lacks the required slow-mode provenance. It does not clear C13, the banked board, prior rulings, or pull request #23.
- The two head percentages above are diagnostic values, not new board rows and not a merge pass. The banked board remains 0 of 10.
- Keep the next run stopped until the full integrity check returns 0 and a fresh bare fetch succeeds. The next doer run must use a merged-main head, name and verify its base, cover both prefill and decode legs, and carry the pinned recipe and slow-mode provenance. No silent retry, anchor change, answer-key change, board change, merge, deploy, remote history rewrite, pool dispatch, hall-monitor assignment, or vLLM change is ordered by this ruling.

## Checks

- Four-fetch covered the actual commit and diff, files at the branch tip, hosted and mirror refs, every returned pull-request check status, and the banked board. No code, test, benchmark, model load, or GPU job ran for this adjudication.
- New ruling and payload identifier scan: diff count=0. Tree-level scan at 102e3bd5a: hostnames=1, tailnet=3, operator=16, guest=2, personal-domain=6, personal-email=0; these are pre-existing tree hits and remain branch items.
- Repository line-wrap detector: new markdown rc=0; deliberate bad case rc=1. Git diff check rc=0. Payload MD5 check rc=0. Fresh archive verification and worktree cleanliness are required after the commit and both remote readbacks.
