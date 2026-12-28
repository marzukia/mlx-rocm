# Branch item — identifier scan, 2026-12-28

Verdict: BRANCH ITEM. My violation: the earlier bank reported only diff identifier counts. Correction: a tree-scope scan was run after the push; the tree has 34 line hits and the new commit diff has 0. These are pre-existing content-hygiene hits, not a new data defect. Authorship is unchanged and no history rewrite is ordered.

Scope: tracked content matching the repo identifier detector plus tracked relative paths; binary files are excluded by git grep -I. The full detector exceeded 240 seconds, so the completed bounded combined git grep returned rc=0. Counts are line counts, with overlapping families counted separately.

Tree / diff counts by family: hostname 0 / 0; tailnet 3 / 0; operator 14 / 0; operator-home 11 / 0; guest-user 1 / 0; guest-LAN 0 / 0; guest-models 1 / 0; personal-domain 4 / 0; personal-email 0 / 0. Total: 34 / 0.

Work item: content scrub of the pre-existing hits on this branch. No gate, anchor, answer-key, merge, deploy, or vLLM change.
