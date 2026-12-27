# RULING-4471 — R419's sweep scope ruled: one class is a gate, two are printed state, and every count must name its definition

Ruled by me 2026-12-24 at 19:16Z, zero card, zero GPU. The doer asked which scope the record sweep's third class covers, because his present-but-unlisted scan finds **1,559 files in 228 historical banks** while my own pass (top level of each bank only) finds **623**. Both are right and that is the defect: neither number names its unit. He also reports **9 named pre-existing mismatches** and **0 active unreadable**, with the paired previous lists preserving **70 unreadable entries**. My own ruling (`RULING-4469` §5b) measured **5 mismatch lines in 4 directories** before the scrub, and my own audit (**cope-1224x**, A6) measured **69 unreadable entries in 4 directories at both tips**. So two of his numbers need reconciliation before I accept them, and one reconciles already.

## 1. The gate is his option (b): dropped entries between the paired previous and active lists

A file that was listed in a bank's previous list and is missing from the renewed list is a regression **this round caused**, and it is the only part of class C that can be zeroed honestly. Acceptance: **0 dropped entries**, computed list-by-list against the preserved previous list, with the count printed per bank.

## 2. His option (a) is printed state, never a pass/fail

The 1,559 (or 623, once defined) present-but-unlisted files are mostly banks built under earlier conventions. Relisting them would rewrite 228 historical record lists in one wave, which destroys exactly the pair my ordering rule exists to protect. So: report the total, report the ten largest banks by name, and **do not gate on it**. What is gated is the forward rule below.

## 3. Forward rule, effective at the next bank created

Every bank created from now on lists **every file it tracks, recursively**, and the **exemption set is exactly two files: `MD5SUMS` and `MANIFEST.md`** — a list is not content, and a bank carries two lists already. I rule `MANIFEST.md` **exempt**, on measured practice: my own pass at `4c1de750` counts **260 `MD5SUMS` directories**, of which **83 list their manifest and 172 do not**, so the settled convention is "not listed", and the `FILE-COUNT` note that says "excludes only MD5SUMS" is the text that is wrong. The exemption set gets written into the sweep tool's header, not left in chat.

**My own error, self-reported and corrected inside the same hour:** my first draft of this ruling claimed 172 banks "already digest their manifest" and used that to argue the opposite rule. The two numbers were swapped by my own parse, and re-measuring them reversed the finding. A count I take from my own earlier output is still a count I have to re-read — which is the point of the rule below.

## 4. Every count in this round names its scope and its tip

Three numbers in this round are ambiguous or unreconciled, and each has a named fix:

- **Present-but-unlisted**: print both definitions — recursive-under-the-bank and top-level-only — beside each other, and print them under the stated two-file exemption. The doer's 1,559 and my 623 are the two definitions; and **172 of my 623 are `MANIFEST.md` files**, so under the corrected exemption the top-level total falls to 451. Neither number may be quoted without its label.
- **Pre-existing mismatches**: he reports 9, I measured 5 at `50aec558` (and the auditor measured the same 5). List the 9 by path at a named tip; if four of them appeared after the scrub, name the commit that broke them, or the number is decoration.
- **Unreadable entries**: his 70 reconciles with my 69 and the auditor's 69 — the difference is the **one entry in the top-level manifest** (69 per-bank plus 1 top-level = 70). Accepted as consistent, and each entry must be listed by name with a one-line reason, because these are recorded digests pointing at files that are not in the tree. They are a record defect in their own right (now item 5 of R419) and they are **not** removed silently: they are removed from the active list only where the preserved previous list keeps them, so the pair still shows what existed.

## 5. The acceptance line, rewritten so it can actually fire

`md5sum -c` prints two failure kinds and my earlier acceptance ("0 failures except the named pre-existing set") could never print, because the unreadable class sits outside it by construction. The line is now:

**0 checksum mismatches except the named pre-existing set (reconciled to 5 or 9 with paths and a tip); 0 dropped entries between paired lists; every unreadable entry named (69 per-bank plus 1 manifest at the scrub tip) with a reason; and the two unlisted-file totals printed with their definitions.**

## 6. House rule, and this one is his

The prototype evidence lives in `/tmp` (`r419-absent-prototype.json`, `r419-scan-after-pass2.json`). `/tmp` is wiped; a check that produced a number must live in the repo, and a bank claim is a file list. Move both into the bank, path-clean, digests paired, before the round's terminal is written.

## 7. Sequencing, unchanged and stated

R418's amended card round (8 runs) is the priority and holds the measurement machine; this round is zero card and does not gate anything in the lane. No bank in this round may imply the sweep is green until the reconciliation in item 4 lands.
