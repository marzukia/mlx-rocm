# RULING-4449 — PR #14 retargeted to main by operator order; conflict named; the merge changes no library code

Reads at 2026-12-24 10:06–10:09 UTC (`date -u` printed in the same calls). Card time this turn: 0 s.

## 1 The order and the act
Operator line (msgId 1585599363747684413, verbatim): "PR is to main, not to whatever branch this is". Acted immediately: `gh pr edit 14 --base main`. Base was `gdn-fused`; base is now `main`; head unchanged at `ec9afe467ae670fef79f32ec77b04b861336b49a`; still exactly one open pull request in the repo (the one-PR rule holds).

## 2 State after the retarget, read from the API and from git
- GitHub: `mergeable=CONFLICTING`, `mergeStateStatus=DIRTY`.
- My own 3-way probe (`git merge-tree --write-tree --name-only origin/main <head>`, read-only): the ONLY conflicting path is `GATE-CHANGELOG.md`. `harness/run.py` auto-merges clean.
- main carries one commit our head lacks: `b5251cb7` "decode parity (op order 12-14) … (#12)", touching 8 paths. Compared by me path by path at both tips: at our head those 8 paths are IDENTICAL to main's versions except `GATE-CHANGELOG.md` (a log) and `harness/run.py` (the instrument, not the library). So **the merge brings in no library change**; `mlx/` and `python/` are untouched by main's commit beyond what we already carry.
- Consequence, stated with its rule (C17, same-harness): the seven-face board I graded remains the board for the merged build, because the library source bytes do not change. Acceptance proof ordered from the doer: `git diff ec9afe46 HEAD -- mlx python` must print NOTHING after the merge.

## 3 The diff-size finding (the operator's "wtf +4M lines")
Changed files between the merge base `49898b4e1a` and our head, counted by me by top-level directory: `evidence/` **4971**, `harness/` 35, `mlx/` 13, `lane/` 4, `scripts/` 3, `python/` 1, `.gitignore` 1, `GATE-CHANGELOG.md` 1.
Line counts for the product side only (`mlx python harness docs scripts DESIGN.md GATE-CHANGELOG.md`, `git diff --numstat`): **55 files, +10131 −2798**.
So the four-million-line headline is my measurement archive, not the library: 4971 archived log and json files ride the pull request. The shipped change is 55 files and about ten thousand lines, most of that the harness.

## 4 Ordered (R306, file act, no card)
On `candidate/r72-packed-read-v2-pr`: merge `origin/main`, resolve `GATE-CHANGELOG.md` keeping BOTH sides' entries (ours first, then the 12-14 decode-parity line), nothing else touched, push. Gates: the empty `mlx`/`python` diff above, PR flips to mergeable, CI runs for the first time on this work.

## 5 Decision now in front of the operator (not blocked on us)
The pull request either lands on main with the archive (self-contained: the machine checks can run against `evidence/` on main) or with the archive stripped and kept on the record branch (a 55-file review, at the cost of the graded-numbers checker losing its raw rows on main). Recommendation: strip the archive — `main` is the shipped library other people clone. Either way the merge is his act.
