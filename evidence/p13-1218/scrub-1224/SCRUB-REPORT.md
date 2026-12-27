# SCRUB-1224 identifier hygiene report (lane record; no pull request)

BASE=b384b0b2dc43090451b6d725de1e756677e66870 on candidate/r242-repeat-control is the base the brief names and the tree every before-side number was measured on. While this run was in progress GitHub advanced the record branch to 50aec558 (five lane commits: the R414 graded-row bank, three R416 records, RULING-4468, and the R417 candidate bank), 41 paths, none of them one of the 194 paths this commit changes, and no additional hit of the scrubbed token (the tip measures the same 121 files and 157 hits as BASE). The commit was therefore rebased onto 50aec558 so the push fast-forwards; one commit, zero path overlap, and both sides of every count below are unaffected. Zero GPU, zero build, zero measurement.

SCOPE. Content-only substitution of the measurement-box name token, whole word, any case, restricted to tracked files under evidence/ and scripts/; the neutral token 'thebox' replaces each hit in the same letter case, capitalised where the original was capitalised. No rename, no reformatting, no line re-wrapping, no author change, no history rewrite. The ARM instruction-set family in mlx/backend/cpu/simd/ is upstream code and was left alone (1 whole-word hit in one upstream header, plus one upstream header whose file name carries the token, which is a path-scope stop outside this brief). Words that merely contain the token are excluded by the whole-word rule (8 hits of one such word, all in the raw vocabulary records named below). Nothing outside evidence/ and scripts/ was touched.

COUNTS BY FAMILY AND PATH SCOPE. Measured with the whole-word case-insensitive pattern on a clean extraction of BASE and on the scrubbed tree. Before: 157 hits in 121 files (evidence 152 hits in 116 files, scripts 5 hits in 5 files). Replaced: 116 hits in 103 files, counting the capitalised form 55 times and the lower-case form 61 times. After: 41 hits in 18 files, all of them in the two stopped families below (evidence 41 hits in 18 files, scripts 0 hits in 0 files).

| occurrence family (named, never spelled) | disposition | hits | files | evidence/ | scripts/ |
|---|---|---|---|---|---|
| narration in bank prose, records, and logs | replaced | 56 | 51 | 55 | 1 |
| split pattern-table entry of the guest-user identifier family | replaced | 40 | 40 | 36 | 4 |
| PATH NAME: reference to the two search-record file names | stopped: path name | 18 | 8 | 18 | 0 |
| raw vocabulary entry in a banked full-vocab score record | stopped: raw record | 16 | 8 | 16 | 0 |
| host-name value in machine output or a dispatch/probe record | replaced | 11 | 9 | 11 | 0 |
| split pattern-table entry or host constant of the hostname family | replaced | 9 | 7 | 9 | 0 |
| PATH NAME: trace or rename-pair directory component | stopped: path name | 7 | 2 | 7 | 0 |
| TOTAL before | | 157 | 121 | 152 | 5 |
| TOTAL after (stopped families only) | | 41 | 18 | 41 | 0 |

FILES CHANGED.

| kind | count | note |
|---|---|---|
| content files scrubbed | 103 | token substitution only, one line per hit |
| bank MD5SUMS files appended | 36 | paired rows written as '#' comment lines, so md5sum -c stays format-clean |
| bank MANIFEST.md files appended | 2 | the 2 banks that have no MD5SUMS |
| new SCRUB-1224.md files | 49 | created in each changed file's own directory that has no manifest of its own |
| evidence/EVIDENCE-MANIFEST.md | 1 | top-level manifest, 12 paired rows appended (see stop condition 1 below) |
| this bank directory (SCRUB-REPORT.md, MANIFEST.md, MD5SUMS) | 3 | the deliverable record, new |
| TOTAL tracked paths in the commit | 194 | sum of the rows above |

DIGEST PROVENANCE. 87 directories under evidence/ and scripts/ where a file changed carry a new section titled 'SCRUB-1224 PAIRED LIST (12-24 17:00Z)': 38 appended to that directory's own digest manifest (36 MD5SUMS + 2 MANIFEST.md) and 49 created as SCRUB-1224.md because the changed file's directory has no manifest. Each section has one row per changed file in 'file pre_scrub_md5 post_scrub_md5' form (a markdown table row in .md targets, a '#'-prefixed row in MD5SUMS), so no row is prose-wrapped and the wrap gate stays clean. Pre and post digests are md5sum output taken in this session, never copied from an existing manifest line. No existing digest line was edited anywhere, so every pre-scrub digest still reads exactly as the bank recorded it.

Manifest self-reference follows the repo's own convention (the top-level manifest states that the manifest itself is excluded): a manifest never lists its own digest, so no paired section carries a row for itself. Where a bank's own MANIFEST.md was one of the scrubbed files (11 such files), the section was placed in that bank's MD5SUMS, so the scrubbed MANIFEST.md pair is recorded in the same file whose digest line for it goes stale; no section needed a self-excluded row.

STOP CONDITION 1 HIT (paired rows added to BOTH manifests). 12 changed files also appear in the top-level evidence/EVIDENCE-MANIFEST.md, so their paired rows were appended there too: 10 scrubbed content files (the 8 host-name-bearing R258 bank files plus the R258 r260-decision scrub manifest and the reading-board brief) and the 2 bank MD5SUMS files this scrub appended to that the top-level manifest lists (r258-state-uniform/MD5SUMS and r258-state-uniform/r260-decision/MD5SUMS). One of them, the reading-board brief, was already stale at BASE (its recorded top-level digest does not match the tree); that pre-existing mismatch is reported, not repaired. Top-level manifest digest pair: 56a3d0cba9ce8d4322badb20d276e768 -> 63e3322cae762f0f66cebfc7175c158c.

DIGEST CARRIER AUDIT. The 141 pre-scrub digests of the changed files were grepped against the BASE tree: 60 of them appear, in 197 lines. The carriers are the bank digest manifests (MD5SUMS and MANIFEST.md, including the bank-root manifest that records nested paths) plus 59 files that record a digest as a historical run observation rather than as a manifest line: box-side capture-digest lists, session, launch and driver logs, executed-md5 and RUNTIME-MD5 records, the tree-hygiene digest-pairs.json, and scrub-manifest.json scope blocks. Those last files are records of what ran, not the live digest chain, so they were left untouched; the paired sections are the correction chain for them.

STOPPED OCCURRENCES (reported, not renamed, not rewritten).

| stopped family | hits | files | why stopped |
|---|---|---|---|
| PATH NAME: reference to the two search-record file names in the R242 and R246 banks | 18 | 8 | the token sits inside two file names; a content-only substitution would point manifests, scrub manifests, and prose at a name that no longer exists, and renaming is forbidden by the brief |
| PATH NAME: trace or rename-pair directory component (R20b scrub manifest 'from' values, R173 rename-pair values) | 7 | 2 | same rule: the token is a directory component of recorded paths, so it is a path-name stop |
| raw full-vocabulary score records in the R196 and R197 score-array banks | 16 | 8 | each hit is a vocabulary entry (a token string next to its id and its byte array, which re-state the same letters) inside a 19.5 MB raw response whose md5 and byte count are recorded in that run's metadata.json and in the bank summary.json; substituting inside the raw file makes two recorded digests and a byte count provably false inside a graded bank and rewrites 149 MB for a word that is a dictionary entry, not a mention of the box. Stopped and reported for an operator decision. |

The two tracked files whose own names carry the token are the R242 asset-search records described above. Their contents contain no whole-word hit, so no substitution was due inside them and they were not renamed. evidence/p13-1218/GRADED-NUMBERS.md (the graded number register) carries no hit and was not edited; its checker was re-run anyway and is reported under GATES.

GATES. Four gates, run before and after. The BASE numbers come from a clean extraction of BASE: the first in-place before-pass was contaminated by this session's own bytecode caches (49 .pyc files under the touched directories, since deleted) and by black rewriting 12 worktree files during the pre-commit pass (reverted, never staged).

| gate | command | at BASE | at this commit | verdict |
|---|---|---|---|---|
| 1 token count by scope | git grep -c -I -w -i -e <token> -- evidence scripts, counted through wc -l, plus the total match count from git grep -o | files=121 matches=157 (evidence 116 files, scripts 5 files) | files=18 matches=41 (evidence 18 files, scripts 0 files) | RECORDED: 157 -> 41, the residue is exactly the two stopped families |
| 2 evidence_path_scan (the families it does cover) | python3 scripts/evidence_path_scan.py run per directory over the 87 touched directories plus this bank directory (88 roots) | 88 of 88 directories zero hits, no family populated, verdict PASS | 88 of 88 directories zero hits, no family populated, verdict PASS | PASS, unchanged at zero |
| 3 line_wrap_check | python3 scripts/line_wrap_check.py on every markdown or text file touched and on every MD5SUMS given paired rows | rc=0, 0 hits, 43 files | rc=0, 0 hits, 134 files (the 131 scrubbed or section-carrying docs, this report, this directory's MANIFEST.md, and its MD5SUMS) | PASS |
| 4 repo pre-commit gate on the changed files | pre-commit run --files <the changed paths>, hooks and versions as pinned in .pre-commit-config.yaml; run on the 191 scrub paths before the bank files existed and re-run on all 194 paths at the commit | black Failed: the same 12 files, measured on clean extractions of BASE and of the new parent | check yaml (no files to check) Skipped; clang-format (no files to check) Skipped; black Failed (files were modified by this hook, 12 files reformatted); isort Passed; cmake-format (no files to check) Skipped | FAIL - pre-existing, see GATE 4 DETAIL |

GATE 4 DETAIL (the one failure, reported verbatim above). black 26.1.0 --check over the 49 touched .py files reports 12 files would be reformatted and 37 left unchanged, identically at BASE and at this commit, and the two file sets diff clean; ruff format --check names the same 12 files in both. The record branch is broadly black-dirty already: 531 of the 937 tracked .py files under evidence/ and scripts/ fail black 26.1.0 at BASE, because the lint job runs only on pull requests and on pushes to main or test/*, never on candidate/* branches. Making the hook pass would mean committing black's rewrite of 12 banked scripts, which is exactly the reformatting this brief forbids, so the rewrite was captured and reverted instead. The substitution itself adds no formatting delta at all (black, ruff format, and ruff check findings are identical before and after). If the branch is ever to be lint-clean, that is a separate format wave, an operator call.

CONTROL-PLANE GATES.

| gate | command | verdict |
|---|---|---|
| ruff check | ruff check over the 49 touched .py files | rc=1, 107 findings (shebang-not-executable, regex-alias, and similar in archived bank scripts) - the finding list is identical at BASE, so no new delta. FAIL, pre-existing. |
| ruff format --check | ruff format --check over the 49 touched .py files | rc=1, 12 files would be reformatted - the same 12 at BASE. FAIL, pre-existing. |
| targeted tests | checks that fit a no-build, no-GPU hygiene change | structure of every changed file: python parse of each changed .py, json.load of each changed .json, bash -n on the changed .sh -> 191 files, 0 failures. Content-only proof, run in this session: for all 103 content files, the BASE bytes with the substitution applied are byte-identical to the committed bytes and the line count is unchanged, so no hunk carries a reflow; for all 38 appended manifests and the top-level manifest, the BASE bytes are a strict prefix of the committed bytes, so no existing line was edited. Digest chain: md5sum -c in each touched bank -> 0 format warnings; 36 banks report FAILED for exactly the scrubbed files whose pairs the new rows correct (all 36 were clean at BASE). python3 scripts/graded_numbers_check.py -> rc=0, 'RESULT 19 rows checked, 0 failures; percentages recomputed from the frozen anchor table, 19 rows reproduced from their raw jsons'. The mlx python suite needs a built ROCm wheel and a card, both forbidden here, so it was not run. |

NO PULL REQUEST. No pull request was opened for this change: it is a net-zero hygiene change on the record branch, and the lane's standing rule is no PR for no change; the repository carries at most one open pull request and that one belongs to another change (PR #14).

OBSERVATION, NOT ACTED ON. The lock-state record that sat unpushed on the local branch label (b6f84f27, evidence/p13-1218/r416-blocked-1224/lock-state.txt) is now on GitHub as an ancestor of the new parent; this change does not touch it. evidence/p13-1218/GRADED-NUMBERS.md was rewritten on the branch while this run worked (R414 banked graded rows); it carries no hit of the scrubbed token, so the register stayed out of scope, and its checker was re-run at this commit anyway (see the targeted-tests row).

## SCRUB-1224 PAIRED LIST (12-24 17:00Z) (this directory)

This bank directory carries MANIFEST.md (the name list, self-excluded per the convention above) and MD5SUMS (md5sum lines for SCRUB-REPORT.md and MANIFEST.md, taken after the committed bytes were final). The per-directory paired lists for the changed files are the SCRUB-1224.md files and the appended manifest sections elsewhere in this commit.
