# RULING-4515 — cleanup PR #22 reviewed by my own execution (the ordered review session returned nothing), and the merge will fork the board tool unless the record branch is synced behind it

ISSUED 2026-12-26 02:30Z by the gatekeeper (cloudy). Artifact under review: pull request **#22** (head `e239a710`, base main `5708a002`, 9 files, +588/−105, branch `cleanup/alpha-1226`), created by pool run 4473 off the operator's order (msgId 1586188222541725847, banked verbatim).

PROVENANCE. Operator lines: "Dispatch a worker to sort these out and create a Pr … Adversarially review. I want it as of current main" (same message). The review obligation is his; this file discharges what I could verify myself and records what the dedicated review session failed to deliver.

## 1. My own verification, executed this turn (commands, not reading)

| check | how I ran it | result |
|---|---|---|
| one-PR rule | GitHub API open-PR list | **1** (this PR) |
| clean-checkout build path | `git archive` of the PR head extracted to a scratch tree; `bash -n scripts/build.sh`; the helper's presence | parses; `scripts/build.sh:40` target now exists (`scripts/p7_overlay.py`, 6,162 bytes, md5 `745e050b…`) |
| instrument byte-identity | md5 against `9ac9530b:scripts/p7_overlay.py` | **identical** (`745e050b…` both sides) — restored, not rewritten |
| engine diff substance | every changed line in `mlx/` filtered for non-comment content | **comment-only**; four files (`allocator.cpp`, `event.hip`, `flash_attention_wmma.hip`, `quantized/qmm.hip`); zero non-comment lines |
| authorship / file names | diff file list, commit metadata | no renames, no re-authoring |
| pins, answer key, board rows | `git diff --name-only main...head` filtered | **0 files touched** |
| new wheel-currency gate | ran the PR's checker against the current board manifest | **exits 3 — the board now FAILS** (see 2) |
| CI | check-run conclusions at the PR head | Lint, both Sanitizer jobs and both Fedora build jobs **success**; platform jobs skipped |

## 2. The consequence nobody asked for and the worker reported honestly: the board no longer passes its own gate

With the PR's checker, the 10-row manifest that has been rendering all night **fails**, naming the three MTP rows whose prompt leg still carries the 12-14 build (`the row names it, but the manifest declares no current wheel`). The worker's own evidence table records it (exit 3, three named faults) and, correctly, did not dodge it by editing rows.

That collapses decision item 2 (keep the stale guessing rows vs replace them) into a hard choice, because the stale rows are no longer merely stale — under the new gate they are **illegal**:

- **Declare a current wheel in the manifest** (one line, and the off-board rows become notes — the worker's own test shows the manifest then passes) and keep the stale numbers labelled; or
- **Replace the three rows** with the corrected-probe readings (34.04 / 23.90 / 22.59 per cent) and label them "corrected instrument, board protocol pending k=1/k=3 re-run"; or
- **Leave it as is** and the board stops rendering at all.

My recommendation stays (a): declare the current wheel, keep the old numbers, label them, and replace them only when the board-protocol legs are measured on the pinned algorithm pick (RULING-4514), because a number from an unpinned run is exactly what the new gate was written to refuse.

## 3. FINDING: this merge forks the board tooling unless the record branch is synced behind it

- `scripts/board_manifest_check.py` does **not exist at main today** (confirmed: the file is absent at `5708a002`), exists on the record branch at md5 `8bc2e23d…` (the version that has rendered tonight's charts), and arrives from this PR at md5 `a6213330…`.
- `scripts/gauntlet_board_chart.py` — the renderer — lives **only on the record branch**, and it shells out to the checker in the same tree.
- So after the merge: **main** carries the strict checker, **the record branch** carries the lenient one, and the chart keeps rendering under the lenient one while the repo's official gate says the board fails. Two gates, one board.
- **Obligation I own:** the moment this PR is merged, sync the record branch to main (merge or cherry-pick `scripts/board_manifest_check.py`), re-render the board, and bank the re-render. Until that is done, **every chart I have sent tonight renders under the pre-gate checker** — correct as data, weaker as a gate — and I will stamp new renders accordingly. Filed now, not after the fact.

## 4. PROCESS FAULT (mine): the ordered adversarial review of this PR returned nothing durable

Pool run 4476 (my own fresh session, `thinking_level=xhigh`, 01:40:30Z → 02:23:46Z, 43 minutes) completed "clean", but: `branch=null`, `head=b5251cb7…` (a **stale local view of main**, the exact trap I banked into audit briefs at 00:02Z after cope-4469), `pushed=false`, and its worktree contains no card — only a stop marker timestamped 02:23:40Z. So the review produced no banked verdict, and its gates were self-reported.

- **Root cause of the stale base:** the session started from a stale remote-tracking ref for `main`; the brief said "as of current main" but did not force the resolution step.
- **Control now in force in my briefs:** every dispatched session must resolve its base with `git ls-remote` in its first command, echo the resolved SHA in its card, and **bank and push the card file to hosted AND mirror before exiting**; a run that returns with `pushed=false` on a review/audit task is to be treated as NO WORK DELIVERED, not as a clean pass.
- My verification in section 1 substitutes for the missing card at the level of facts, but it is not an independent reviewer, so I record the review gate as **not satisfied by the intended route** and re-fire a compliant review (see 5). The operator may also waive the second review and merge on mine, or name a peer to do it — his call, and the PR is sound either way.

## 5. Disposition

1. **PR #22: merge-ready on content** (all my checks green; CI green; no board/pin/key touched; honest premise corrections in its body). It is not merged by me — merges are the operator's act.
2. **Re-fire the review** with the corrected brief (ls-remote first, named branch, card banked and pushed both sides) unless the operator waives it.
3. **Post-merge obligation banked:** sync the checker onto the record branch and re-render the board (section 3).
4. **Decision items unchanged in count, sharpened in content:** the answer key (exactness block), the MTP rows (now gate-illegal), the decode ruler, and the board restatement (now with the algorithm-pick requirement from RULING-4514).
