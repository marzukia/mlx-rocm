# COPES-CHECK — the PR #21 re-point ruling (cloudy's published claims, 2026-12-24 21:45-22:00Z)

## 1. THE QUESTION
Is it true that pull request #21 in marzukia/mlx-rocm (head 3bb833cbf45aa097a0c6d6849f821dfe6e28f4d2, base main) is a correct, complete, non-misleading presentation of the change and of the measurements quoted in its body?

## 2. ASSERTIONS (each must be re-derived from a source you read this run, or it is UNSUPPORTED)
A1. Engine byte-identity: `git diff 2614117e101a6b4689c145fd4ba2f52808802af5..3bb833cb -- mlx/ python/` prints nothing. Cloudy asserts rc 0 from his own run.
A2. PR diff size: `git diff --numstat b5251cb7...3bb833cb` = 47 files, +9,357, −2,785, and GitHub reports the same for #21.
A3. Composition: engine (mlx/ + python/) 12 files +2,305/−177, of which mlx/backend/rocm/gated_delta_update.hip is the only added file at 1,029 lines; instruments (harness/) 18 added programs +3,956 net-new lines; 14 harness/pins files are rewrites with equal additions and deletions (net zero) totalling 2,606; tools+register = .gitignore + GATE-CHANGELOG.md = +490/−2. Test A2 = A3.
A4. The closed PR #14 (head 2614117e, 5,025 files, +4,039,445) minus #21 is explained by removed content: `git diff --numstat b5251cb7...2614117e -- evidence/ lane/ docs/ scripts/` = +4,030,253 over 4,977 files.
A5. The seven-face table in the PR body: medians (ms) phi4-mini 112.4325, gemma-4-e4b 164.5404, llama31-8b 212.1358, nemotron-e4b 163.2559, qwen35-4b 240.3745, llama32-3b 106.6120, mistral-7b 234.7513 (source: evidence/p13-1218/pr-strip-1224/BAND-CHECK.txt accepted_median_ms fields at record head 9385cca2a618f50bc8ed1656867097be3c08d07f on candidate/r242-repeat-control). Recompute every percentage against harness/pins/llama-anchors-9070xt-1209.json prefill_tok_s (3bb833cb) using the board's own prompt token counts, and check the claimed verdicts (7/7 above 80, 5 faces above 100, phi4-mini 90.52 and 10.65 ms below its parity wall).
A6. "a candidate removes a redundant scaling step, measures +2.2 ms on phi4-mini in paired same-session runs (12 of 12 positive, answers bit-identical) but has not been shown to transfer to other faces" — sources: evidence/p13-1218/r423-identity-skip/ and r424-identity-skip/ (FINDING.md, RESULTS.txt, ANALYSIS.json) at 9385cca2; the non-transfer claim's best evidence is r427-candidate-board at the same head (cloudy asserts MLX_FA_IDENTITY_SKIP=0 in every arm of that bank, so it never tested the candidate path).
A7. "persona-leak hit count: 0" for the PR-visible paths at 3bb833cb (mlx/ python/ harness/ scripts/ GATE-CHANGELOG.md .gitignore). Cloudy's own scan found 0 for the operator's named families; decide whether any lane-authored identifier leak exists that his pattern set missed (he has been broken on this twice: the bare machine-name family and the tree-scope rule).
A8. The body's graded board is the same measurement the operator's 80 per cent gate applies to. Check the region: the body presents prompt-only walls; the operator's 12-18 ruling (banked verbatim under evidence/p13-1218/operator-orders/ and in GATE-CHANGELOG.md) says the 80 line grades "OUR harness's own prefill number — the timed region exactly as it is, one-token step, first-decode enqueue and first-token sync included". The previous PR body quoted phi4-mini at 115.6293 ms / 88.02 per cent for the same face. Determine whether the two figures are the same region, and if not, whether the body's choice misleads about the gate verdict on any face (compute the worst face on BOTH rulers from the banked artifacts).

## 3. THE EXEMPLARS (facts, not conclusions)
- The frozen anchor table: harness/pins/llama-anchors-9070xt-1209.json at 3bb833cb (reference rates on the same card).
- Last known-good merged main: b5251cb7 (base of the PR).
- The accepted shipped-build board bank: evidence/p13-1218/r309-shipped-board/ and pr-strip-1224/BAND-CHECK.txt at 9385cca2; the accepted library digest for the PR wheel is 30e465268d539206082cfb8a48d07702.
- The doer's own terminals for R426/R427 (FINDING.md in each bank) — the contrary source: they labelled the strip a RECORD_EVENT and the candidate board MOVED; cloudy overturned both (RULING-4482.md in pr-strip-1224 at 9385cca2). Attack his overturn if the artifacts support it.

## 4. THE STANDARD
Operator bar, his words: "If everything has hit 80% prefill send me the pr" and "80% is solely for this pr, not the end goal"; the end goal is "beat the reference". Parity ruling: "PARITY IS 100% decode and prefill across all gauntlet items". Size order that created this work: "It's still +4m lines of code wtf".
Hunt these cope classes: the stale number; the wrong denominator; the mechanism story told as a measurement; the label that clears a failure; the self-graded pass; the unsourced status; the invented gate; the packaging claim that survives only because the counter chose favourable path groupings.

## 5. BLIND HUNT (the assertion list is a floor, not a fence)
Also attack anything in this surface that the assertions do not list: the full PR #21 body text, the closed PR #14 body (stale head/digest/board — is anything from it still load-bearing anywhere?), the todo board of rulings 4480-4482 in evidence/, and cloudy's numbers quoted to the operator this evening (counts of runs and minutes). Excluded from audit, asserted by cloudy alone: the frozen anchors themselves (not re-derivable, not to be re-litigated) and the merge decision (the operator's act).

## 6. THE OUTPUT
Verdict card: VERDICT: HELD / WEAK / BROKEN (first line); PER ASSERTION (source read, what it says, follows yes/no/cannot tell); COPES FOUND (class + line); REFUTED BY EXAMPLE; THE GAP; CHEAPEST NEXT TEST (one command per item, with the expected result of each outcome). Every figure you quote: recompute from absolutes, name the denominator. Report the source you read for every statement. Do not restate cloudy's framing as your own reasoning.

## 7. EXECUTION HYGIENE (mandatory)
Read-only: no builds, no benchmarks, no model loads, no nm/objdump/readelf on shared objects. Reads capped ~150 lines per file; use grep -n / -m, git show --stat before hunks. Write the card INCREMENTALLY so a partial verdict survives a kill. Scratch under your own home directory, never a shared /tmp name. Budget: inside 15 minutes and ~30 tool calls; mark expensive legs "cannot tell" and move on.
Clone: `git clone --filter=blob:none https://github.com/marzukia/mlx-rocm.git`, then fetch candidate/r72-pruned-v3-pr (3bb833cb) and candidate/r242-repeat-control (9385cca2). GitHub auth is not required for reads; the record banks live on candidate/r242-repeat-control.

## 8. THE EXIT
Post the card as a file in the record branch if your push lands (evidence/p13-1218/cope-1224ab.md), and ALWAYS post the verdict as a comment on the CLOSED pull request #14 (repo marzukia/mlx-rocm) so it is durable and linked, then record the link in your run record and stop. No inbox chat, no polling, no files left in the worktree.
