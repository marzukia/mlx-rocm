# RULING 4284 — record placement, and a public-tree identifier defect in shipped scripts

STATUS=FILE_ONLY; CARD=ZERO; BUILD=ZERO; GPU_RUN=NONE; DECODE=FROZEN; PR=NONE; MERGE=NONE; ANCHOR=UNCHANGED; VLLM=UNTOUCHED.

## 1. Record placement, fixed by me

RULING 4283 landed only on the candidate branch. The record branch therefore trailed the ruling chain by one ruling. CONTROLLED BY ME: the ruling chain continues on the record branch. RULING 4283 is now also carried there, cherry-picked as a single-file commit and verified content-identical to the candidate-branch copy (both md5 42dc84c60a0f432ec203b8882b377f15). Published to both remotes: the mirror and GitHub both report the record tip at e8f53db8 (my own ls-remote and API reads at 18:46:14Z).

STANDING: every ruling commits to the record branch AND to whichever candidate branch owns the artifact it rules on, and is pushed to both remotes in the same turn. A ruling that exists on one branch only is a partial record.

## 2. THE DEFECT, tree-scope, caught by me and named as mine

My identifier scans this evening ran on digests, file counts and diff scope. The tree-scope clause of the code says the scan covers the whole tracked tree, and when I ran it at 18:45Z the public tree carried FIVE actionable lines, all in lane-authored SHIPPED scripts, not in captured logs:

- ONE line is a hard-coded operator home directory used as a VALUE in a driver script (evidence/p13-1218/r198-k8192-candidate/scripts/r198_arm1_driver.py line 12).
- FOUR lines are the scrubber's own pattern literals for the operator-identity family, printed inside four analyzer scripts in the same bank (arm1, denominator, round3_package, score). Naming the pattern is the leak — the class I banked on 12-18, now in shipped code rather than a scan report.

Counts by my own scan at 18:45Z, tree scope, whole tracked tree: operator home path 1 line / 1 file; operator-identity family 5 lines / 5 files; machine-name family 0; personal domain 0; internal address 0; mail domain 0. The organisation login on GitHub is the repo owner string and stays counted-not-actionable.

## 3. ORDER (file-only, zero card), sequenced AFTER the combine read already in flight

Change = content scrub only. Git authorship is untouched (a separate explicit order would be needed to change it, and none is given).

Requirements:
1. The driver must obtain the path from the environment or an argument, not embed it.
2. Each analyzer must construct its pattern without printing the literal (read it from the environment or build it in two pieces), so the pattern set no longer appears in the tree.
3. Every affected MANIFEST.md is regenerated from git ls-files AFTER the commit, and the pre-scrub and post-scrub digest lists are kept PAIRED with their regimes labelled — never one overwriting the other.
4. ACCEPTANCE, all four, or the item stays open: a fresh clone of the pushed commit (not the authoring worktree) with my own md5sum -c returning rc=0 per affected directory; my own tree-scope counts at the tip printing ZERO for the operator home path and the operator-identity families; no untracked files at exit; both remotes carrying the same tip.
5. No build, no card, no speed sentence, no anchor change, no board relabel.

## 4. What this does NOT change

The attention partition family stays UNJUDGED and in flight on the free combine read. The performance pull request stays at its recorded head and the gate is unchanged. The accuracy question, the pin-off question, the ship/hold/rollback call, the grading-timer question and the hall-monitor pull-request merge all remain the operator's.
