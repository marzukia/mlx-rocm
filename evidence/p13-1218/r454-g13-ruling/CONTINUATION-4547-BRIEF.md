THE QUESTION: Is the GATE13 terminal at record head 8f6648f7adfa86f2451d6ca9048384bdee953eea admissible as executed performance evidence, and what does the current record prove?

ASSERTIONS (each is an unconfirmed data point; re-derive or refute it from a source read this run):
A1. The terminal run names source head 5708a0027ab31b2afe987d608d0153f8447451f5 while the record tip is 8f6648f7adfa86f2451d6ca9048384bdee953eea; the heads diverged. Sources: evidence/p13-1218/r454-g13/raw/session.log and PROVENANCE.json at f895b09d554a605f8bb681a9973f7ffc66231961; GitHub compare of those heads.
A2. The bank contains 35 per-process JSON results, 35 logs, 73 declared raw sources, and 90 MD5SUMS entries. Sources: a fresh archive of f895b09d554a605f8bb681a9973f7ffc66231961 and its MD5SUMS/RAW-SOURCES.json.
A3. The launched analyzer digest 21123a15d2a5dc4b0ef46ab6bcbbfbeb differs from the banked digest 22ac6cf3e93a95ac31b06eaee29ef8a2. Source: PROVENANCE.json and the two analyzer files; verify the digests rather than assuming the difference is only formatting.
A4. candidate-table.json has seven n=5 rows with stream_match=true, while BOARD-MANIFEST.json declares mixed_builds=true and separate wheels. Sources: both files at f895b09d554a605f8bb681a9973f7ffc66231961.
A5. GitHub reports zero check-runs and an empty pending status for the record head; format and lint checks are not green. Sources: the commit check APIs and VERIFICATION.json at 8f6648f7adfa86f2451d6ca9048384bdee953eea.
A6. Run 4547 ended unclean with mem-soft at a 16G cap, exit 143, no pushed card, no gate results, and one untracked scratch file. Sources: run record 4547, its output log, salvage manifest, and worktree status read this run.

THE EXEMPLARS: the frozen anchor table harness/pins/llama-anchors-9070xt-1209.json; merged main a68409628a769bb6d9ee3f14f82cfd6a63b69f55; the banked board manifest and raw rows; the reference result evidence/p13-1218/r173-reference-partition/results/anchor-form.json at f895b09d554a605f8bb681a9973f7ffc66231961. Use these working examples, not the gatekeeper’s narrative, as the standard.

THE STANDARD: direct operator message 1586381313068503157, banked verbatim in evidence/p13-1218/operator-orders/2026-12-26-continue.md, requires continuation and a cope check without another operator decision. Earlier operator message 1586374972040024136 remains the audit order. No gate change is ordered. Hunt the whole lane ledger and sent operator messages; the assertion list is the floor, not the fence. Hunt off-branch execution, instrument forks, moved denominators, negative faces, self-graded passes, unsourced status, identifier scope, missing CI evidence, and execution defects.

EXCLUDED FROM AUDIT, asserted by the gatekeeper alone: the frozen anchor values, the operator’s 80 per cent bar, and the merge decision.

THE OUTPUT: a verdict card with VERDICT: HELD / WEAK / BROKEN first; PER ASSERTION with the source read and yes/no/cannot tell; COPES FOUND; REFUTED BY EXAMPLE; THE GAP; CHEAPEST NEXT TEST with expected outcomes. Recompute every figure from absolutes and name its denominator and unit. Do not restate the gatekeeper’s framing as your own reasoning. Update evidence/p13-1218/r454-g13-ruling/COPE-4531-CARD.md with a dated re-review section; preserve earlier evidence in git history.

EXECUTION HYGIENE: read-only judgement audit; no compiles, builds, benchmarks, model loads, GPU jobs, nm, objdump, or readelf on whole shared objects. Use at most 30 tool calls and about 150 lines per file. Do not run full-tree scans, recursive greps, git log --all, or unbounded output commands; use git show --stat first and bounded grep or read calls. Write the card incrementally. Scratch files go in the agent’s own home directory. memory_max=24G because run 4547 peaked at 14.7G under a 16G cap; no wall timeout. If a leg is expensive, mark it cannot tell and move on.

THE EXIT: commit only the card on candidate/r242-repeat-control, push hosted first and then the mirror, re-read both refs, record the card URL in the run record, and stop. No polling loops, CI waits, inbox chat, merge, deploy, or vLLM change.

OPERATOR ORDER FOR THIS CONTINUATION: direct message 1586381313068503157 and earlier message 1586374972040024136; run 4547 is void with rerun under RULING-4532.

gates: ruff check · ruff format --check · targeted tests — run only the affected scripts and report each result in the final summary as one line “gates: <name> ✓|✗ ...”.
model_origin: toggle
