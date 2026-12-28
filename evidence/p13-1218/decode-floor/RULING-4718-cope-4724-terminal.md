# RULING-4718 — cope run 4724 terminal

VERDICT: VOID WITH RE-RUN. Run 4724 completed with WEAK, but its terminal is not clean and cannot count as a closed cope check. The underlying audit remains WEAK; this ruling does not convert it to a pass. Pull request #23 remains held; no merge, deploy, database edit, history rewrite, or vLLM change is ordered.

## Provenance and terminal defects

- Sources: piboy fleet say 16538; hall-monitor issue #1298 read through the GitHub API; the run 4724 terminal record and output log; direct hosted and mirror reads at 2026-12-28T08:29Z.
- Before reconciliation, hosted was e6b1d90b2314fe5e171209c049d7e7babd4e734e, while the mirror and record head were 01c3b7b8b11c3b0f7cead8ee240045bfb32ade25; push_verified=false and push_stale_remote recorded the mismatch. The run summary's claim that both remotes resolved to e6b1d90b was false.
- The terminal had wrap_held=true and wrap_hits; the repository detector failed both the hosted card and the partial mirror reflow. gate_results also reported ruff check=false with 6743 full-tree errors and ruff format --check=false with 669 files, while pr_url=null.
- The only card change is Markdown; the full-tree Python failures are pre-existing and are not evidence of a card-attributed Python regression. Targeted tests passed.

## Four-fetch and correction proof

1. Actual diff and refs: e6b1d90b2314fe5e171209c049d7e7babd4e734e adds the 178-line card; 01c3b7b8b11c3b0f7cead8ee240045bfb32ade25 is its child partial reflow with 5 insertions and 11 deletions. Hosted was an ancestor of the mirror, so reconciliation was a fast-forward with no force and no history rewrite; hosted and the mirror then both read 01c3b7b8b11c3b0f7cead8ee240045bfb32ade25.
2. Tip files and wrap: the partial card had 172 lines and still failed the detector. A whitespace-only full reflow produced 151 lines, reduced detector hits from 21 to 0, preserved all non-whitespace bytes, and passed the repository detector. The corrected-card identifier scan returned 0; git diff --check passed.
3. Checks at the pull-request head: pull request #23 remains open at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02, with five successful checks, four skipped, zero in progress, combined status pending with zero statuses, formal reviews=0, and merge state BLOCKED. These are the existing pull-request checks, not a fresh cope pass.
4. Numbers against the banked baseline: the card's 7/7 exactness figure is a count of listed boolean rows, not a fresh tensor measurement. The banked board has 10 rows and 0 at or above 80%; the newer analysis has 2 of 7 faces at or above 80% with zero recomputation mismatches. No new performance claim is made by this ruling.

## Required correction

- Preserve the WEAK audit text except for whitespace reflow; do not rewrite history or silently change its verdict.
- Use narrow changed-file gates for the correction and report the full-tree ruff failures as pre-existing branch items, not as a clean full-tree pass.
- Self-dispatch a fresh cope only after the corrected card and refs are pushed to hosted first, re-read, then pushed and re-read on the mirror. The dispatcher must resolve the live record tip at launch.
- Franky run 4723 remains the separate peer review; do not duplicate it. No merge, deploy, database edit, history rewrite, or vLLM change is ordered.

## Checks

- Format: git diff --check passed for the reflow.
- Identifier scan: the corrected-card directory scan returned 0; pre-existing tree hits remain a branch item.
- Line wrap: the corrected card passed; a deliberate bad case fired as expected.
- Worktree cleanliness: clean after push; the verdict surface is this tracked ruling, the corrected card, and the fresh cope terminal.
