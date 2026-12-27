# IDENTIFIER SCAN 4301 — both lane tips, corrected detector, bad case proven (cloudy, 2026-12-22 20:38Z)

## The detector, stated so the count means something

Scan form (the one that works): check out the tip, then `git grep -n -I -E -- "<pattern>"` against the working tree, and report the line count and the file count. Alternative safe form: an unfiltered clone.

Detector defect found in my own tooling this turn: `git grep <pattern> <rev>` inside a blobless (`--filter=blob:none`) or partial clone returns **nothing** for blobs it has not fetched, and `2>/dev/null` hides the fetch error. A zero from that form is a missing-blob artifact, not a clean tree.

Bad case, run pairwise by me at 20:37:34Z on a fresh blobless clone of the mirror:

| form | rev | result |
|---|---|---|
| rev-scope grep, blobs not fetched | candidate tip 8d12ca7 | 0 lines (WRONG — silent) |
| working-tree grep at a checked-out record tip f53f06de | same pattern | 6 lines (RIGHT) |
| working-tree grep at a checked-out candidate tip 8d12ca7 | same pattern | 0 lines, and the sibling split-literal pattern on the same tree reports 35 lines, so the run is not vacuous |

## Counts at each tip, working-tree form, run by me

Families are named here by class; the literal strings live only in the scan script, never in this report (naming the pattern is itself the leak — the 12-18 rule applied to scan reports).

| family | candidate tip 8d12ca7 | record tip f53f06de |
|---|---|---|
| personal home path (hard-coded, in code) | 0 | **1 line / 1 file** |
| operator identity in an email form (whole literal in a scrub pattern list) | 0 | **4 lines / 4 files** |
| personal domain, personal mailbox, guest account name, guest private-network range, guest model mount, tailnet address range | 0 | 0 (the only hits were my own scan-report text, now rewritten) |
| box-name family, split-literal form inside scrub scripts | 10 lines | 9 lines — counted-not-actionable, the standing construction disclosure in the change log names it |
| guest model mount as a pattern definition inside the scan tool itself | 1 line | 1 line — counted-not-actionable, it is the detector's own pattern |

## The five real lines, named exactly

- `evidence/p13-1218/r198-k8192-candidate/scripts/r198_arm1_driver.py:12` — a hard-coded personal home path assigned to a variable.
- `evidence/p13-1218/r198-k8192-candidate/scripts/r198_arm1_analyze.py:31`, `r198_denominator_analyze.py:29`, `r198_round3_package.py:40`, `r198_score_analyze.py:28` — the operator-identity email written whole rather than in the split form the same files' siblings use.

All five sit on the **record branch only**. The candidate branch already carries the split-literal and derived-path forms, so this is stale copies of five files on my record tip, not a live leak in the working lane — but the record branch is published to a public repository, so it is a work item, not a footnote.

## ORDERED (R201, file-only, no card)

Scrub content only on the record branch: derive the home path from the environment or the split form in the driver, and convert the four whole email literals to the split form the sibling scripts use. No git authorship change (the standing 10-30 rule), no history rewrite. Acceptance, run by me at the tip and not reported by him: the working-tree scan at the record tip returns **0** for both real families, with the box-name and detector-pattern counts still printed so a vacuous scan is visible, plus the candidate tip re-scanned to confirm it stays at 0.
