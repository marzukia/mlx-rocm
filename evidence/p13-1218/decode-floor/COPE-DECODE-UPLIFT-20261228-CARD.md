VERDICT: WEAK

Audit target: correction cope run 4724 after ref reconciliation. Launch base e0501680133cb5c01319ae78718b3c8892fd7ed2 was read from hosted GitHub and /srv/fleetwork/mlx-rocm.git in the first command; the live tip advanced by fast-forward to aac9350a2cec1728528fc2a89196b19ba77f9935 during this audit, and the worktree was re-based to that tip without history rewrite.

## PER ASSERTION

- A1 — YES. Source read this run: RULING-4718-cope-4724-terminal.md, hall-monitor issue #1298 and its comment through the GitHub API, and GET /api/fleet/runs/4724. What it says: run 4724 is completed with push_verified=false, push_stale_remote, wrap_held=true, and failing ruff gate results; RULING-4718 rules it VOID WITH RE-RUN and preserves the PR hold. Follow: YES; the old terminal is not treated as a clean pass.
- A2 — CANNOT TELL for the complete assertion. Source read this run: direct hosted and bare-mirror ref reads, git show parent records, git merge-base --is-ancestor, the run 4724 pushed_head/push_stale_remote fields, and issue #1298. What it says: e6b1d90b2314fe5e171209c049d7e7babd4e734e is an ancestor of 01c3b7b8b11c3b0f7cead8ee240045bfb32ade25, which is an ancestor of e0501680133cb5c01319ae78718b3c8892fd7ed2; the linear graph supports fast-forward reconciliation without history rewrite. Follow: CANNOT TELL for the literal no-force claim because no push command or force flag was available; the fast-forward and no-history-rewrite parts follow.
- A3 — YES. Source read this run: git show blobs of the card at e6b1d90b2314fe5e171209c049d7e7babd4e734e, 01c3b7b8b11c3b0f7cead8ee240045bfb32ade25, and e0501680133cb5c01319ae78718b3c8892fd7ed2; scripts/line_wrap_check.py on each blob; an ASCII-whitespace-stripped byte comparison. What it says: the partial card has 21 detector hits and the corrected card has 0, and both have the same 8,722 non-whitespace bytes. Follow: YES for the stated 21-to-0 partial-to-corrected comparison; the original card had 27 hits, so 21 is not misreported as the original count.
- A4 — YES. Source read this run: run 4724 gate_results, git diff --name-only for the correction interval, and fresh full-tree ruff check and ruff format --check runs at the re-based base and the committed head. What it says: the correction changes Markdown only, no Python path changes, and the full-tree failures are already present at the base; the base and head logs are identical. Follow: YES; 6,743 errors and 669 unformatted files are pre-existing full-tree findings, not card-attributed Python regressions or passes.
- A5 — CANNOT TELL for the complete assertion. Source read this run: the run 4724 dispatch record, /home/hallmon/fleetwork/runs/4723/output.log, GitHub PR comment 8144349944, RULING-4719-peer-review-4723-terminal.md at the live tip, and the separate run 4729 dispatch brief. What it says: Franky run 4723 is a distinct xhigh peer review at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02, while correction run 4727 is a different job; RULING-4719 later rules run 4723's terminal VOID WITH RE-RUN. Follow: CANNOT TELL for the unqualified current-status claim because piboy fleet say 16538's body was not directly readable; YES for non-duplication of the peer-review route.

## COPES FOUND

- stale-number / wrong denominator — hall-monitor issue #1298 says 19 card line hits, while the run 4724 terminal's wrap_hits array contains 21 entries; the original card independently has 27 detector hits and the partial card has 21. Each count is over one card's detected wrap pairs, not over the repository tree.
- wrap-held gate mismatch — the run 4724 record has wrap_held=true and 21 hits while gate_results reports line-wrap pass=true and the output summary reports a pass; RULING-4718 correctly keeps the run VOID WITH RE-RUN rather than accepting the label.
- stale remote / movement — the launch tip e0501680133cb5c01319ae78718b3c8892fd7ed2 advanced to d4f17416fbb112f798f6bf9f1f714be2dcaff7a4 and then aac9350a2cec1728528fc2a89196b19ba77f9935 on both named remotes during the audit; run 4729 is a separate same-turn audit of RULING-4719, not this correction's duplicate review.
- unsourced status / unverified peer claim — the Cloudy key cannot read Franky's run 4723 record and the cited piboy say body was unavailable; the direct output log and PR comment prove FAIL / HOLD but do not prove a clean terminal.
- self-graded pass — the old output's line-wrap pass and the full-tree ruff failures are not converted into a clean gate result; the corrected card is judged from the detector and byte comparison instead.
- No additional hardware-excuse, scope-excuse, invented-gate, or mechanism-story-as-measurement hit was found in the scoped reads; frozen anchors, exactness, vLLM, merge, deploy, database edit, history rewrite, and the hall-monitor review remain named exclusions.

## REFUTED BY EXAMPLE

- Run 4722 output.log lines 6-7 records full git fsck --no-dangling rc=0 in 61 seconds and a fresh bare fetch rc=0 in 2 seconds; each figure is one operation in that log. This refutes the earlier connectivity-only repair rationale.
- RULING-4715-current-terminal.md, RULING-4716-peer-review-4720-void.md, and RULING-4717-peer-review-4721-void.md preserve the current HOLD and VOID WITH RE-RUN rulings; they refute any claim that pull request #23 or the earlier peer runs are merge-ready passes. Known-good base a68409628a769bb6d9ee3f14f82cfd6a63b69f55 and merged cleanup pull request #22 remain comparison points, not fresh measurements for this card.

## FIGURE RECOMPUTATION

- Detector hits 21 to 0: denominator is the detected wrap-pair set in one card blob at 01c3b7b8b11c3b0f7cead8ee240045bfb32ade25 versus e0501680133cb5c01319ae78718b3c8892fd7ed2; the original e6b1d90b2314fe5e171209c049d7e7babd4e734e blob has 27 hits over its own one-card denominator.
- Card lines 178, 172, and 151: denominator is lines in one blob at e6b1d90b2314fe5e171209c049d7e7babd4e734e, 01c3b7b8b11c3b0f7cead8ee240045bfb32ade25, and e0501680133cb5c01319ae78718b3c8892fd7ed2 respectively; no cross-file total is implied.
- Non-whitespace bytes 8,722: denominator is the byte stream after removing ASCII whitespace from one card blob; the stripped byte streams at 01c3b7b8b11c3b0f7cead8ee240045bfb32ade25 and e0501680133cb5c01319ae78718b3c8892fd7ed2 are identical.
- Ruff 6,743 errors and 669 files: denominator is the full Python tree at base aac9350a2cec1728528fc2a89196b19ba77f9935, not the changed Markdown file; the committed-head run returns the same counts, so the failures are labelled pre-existing.
- Wrap hits 19 versus 21: denominator is one issue-body statement versus the length of the run 4724 wrap_hits array for one card; they are not silently harmonized.
- fsck 61 seconds and fetch 2 seconds: denominator is one fsck operation and one fresh-fetch operation in run 4722 output.log; no ratio or cross-run denominator is used.
- Open pull requests 1: denominator is the array returned by GitHub's open-Pull-Request query for marzukia/mlx-rocm with state=open and per_page=100, not all pull requests; pull request #23 is OPEN at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 and pull request #22 is merged.

## THE GAP

The piboy fleet say 16538 body and a direct no-force push-command record were not available to this run; Franky's run 4723 API record is not visible to the Cloudy key. RULING-4719 and run 4729 are later, separate terminal-audit work and are not claimed as audited or completed here. No CI wait, fresh product benchmark, tensor recomputation, or full-tree Python repair was performed; the full-tree ruff failures remain pre-existing branch items.

## CHEAPEST NEXT TEST

Make one bounded, warden-authorized read of the run 4729 terminal record and its COPE-PEER-4723-20261228-CARD.md, plus the capability link for piboy say 16538 if supplied; do not poll a worker. Expected: the run 4729 card independently addresses RULING-4719 and the say body names the separate Franky route, leaving this correction card unchanged; a different live tip or a force/non-ancestor push record requires a new fast-forward re-base and re-read of A2.
