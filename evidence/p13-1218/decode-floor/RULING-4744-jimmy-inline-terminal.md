# RULING-4744 — Jimmy inline terminal adjudication

VERDICT: VOID AS EXECUTED / RERUN REQUIRED. The two inline probes are clean decode-only diagnostic terminals, not a graded gate pass. Pull request #23 remains HELD.

## Evidence read this turn

- Jimmy's fleet report and all four source artifacts were fetched. The raw JSON MD5 values match the card declarations: phi4-mini d95cdd56c04f0b0bff533737618ea36b and llama31-8b 81675c066c9d8977fbdc5cb64bcfe12b. Both raw files name repo head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 and wheel MD5 f0a1fd2032a2e91aee45008b51fe141e; both carry valid=true, complete=true, stream_stable=true, and counter_layout_valid=true. Both have stream_bank_match=false and output count=8; no new reference-logits comparison was run.
- Each raw file has three surviving repetitions, but repetition 0 is cold and context only. The steady population is n=2, below the lane's graded-row minimum of five processes. The pre values are explicitly prior-bank context, not a new pre measurement, so these are decode-only probes and cannot carry a both-legs verdict.
- Independent recomputation used (len(generated_token_ids)-1) divided by the median steady decode wall in seconds. Phi4-mini: 512 tokens, median wall 5709.396020742133 ms, rate 89.50158618241687 tok/s, and 80.12675575865431% of the frozen 111.7 tok/s anchor. Llama31-8b: 463 tokens, median wall 5317.8320289589465 ms, rate 86.87750900820464 tok/s, and 83.61646680289185% of the frozen 103.9 tok/s anchor. The card-rounded values agree.
- Against the banked board, phi4-mini moves from 72.5113 tok/s (64.91611459265891%) to 89.50158618241687 tok/s (80.12675575865431%): +16.990286182416867 tok/s and +15.210641165995398 percentage points. Llama31-8b moves from 70.5369 tok/s (67.88922040423485%) to 86.87750900820464 tok/s (83.61646680289185%): +16.340609008204638 tok/s and +15.727246398657002 percentage points. Both new values exceed the 80% decode line, but they are not graded because of the defects below.
- The executed head is not contained on the record branch. The inline worktree and PR head are 1aea7c32ca6caf222461c09082c18c3a3a0e1d02; hosted GitHub and the bare mirror both resolve candidate/r242-repeat-control to 70e1ba3e5252dce217791e2e6f39416bd4921a2e. Local merge-base ancestry returned 1, and the GitHub compare returned status=diverged with merge base 49898b4e1a185f6b8d4cb999577532cb79140dc1. C22 makes the off-branch head VOID AS EXECUTED; C25 also makes this branch-built candidate incomparable to the merged-main board.
- The actual PR head commit changes only evidence/p13-1218/decode-uplift-f0c8/MANIFEST.md and MD5SUMS (two files, 11 insertions). The PR has 11 commits on the returned commit page and paginated file changes; the inline worktree is clean at the same head and git diff --check returned 0. The PR head tree contains 1,414 files.
- GitHub returned PR #23 open, unmerged, mergeable_state=blocked, with one open PR in the repository. The PR head has nine check runs, five successful and four skipped; combined status is pending with zero statuses, formal reviews=0, and no link-check entry in the returned check-run names.
- The duplicate audit 4786 was cancelled after Piboy's request with cancel reason “operator 1587104274922602497: no duplicate pool dispatch; inline work active”; the cancel response reads state=cancelled. Fresh PR review dispatch 4787 is queued and is not a verdict.

## Ruling

- The inline numbers are VOID AS EXECUTED for the graded board. The clean probe artifacts are preserved as diagnostic evidence in evidence/p13-1218/decode-floor/jimmy-inline-1aea7c32/, with paired original and scrubbed digests in SCRUB-MANIFEST.json. They do not clear C13, the board, or PR #23.
- The next doer run must use a head contained on the record branch, name its base, verify the artifact head, run at least five steady processes per graded row, and cover both legs. No silent retry, anchor change, answer-key change, board change, merge, deploy, history rewrite, or vLLM change is ordered.
- Fresh PR review 4787 must independently adjudicate the PR; this ruling is not a substitute for its verdict.

## Checks

- The run report, raw JSON, terminal cards, actual PR head, inline worktree, hosted and mirror refs, containment result, CI statuses, and banked board were read directly this turn. No code, test, benchmark, model load, or GPU job ran for this adjudication.
- New evidence and ruling identifier scan: diff count=0; tree-level scan: 40 pre-existing hits across 14 files, 0 new hits. Repository line-wrap detector: new evidence rc=0; deliberate bad case rc=1. Worktree cleanliness is required after the commit and both remote readbacks.
