# RULING-4450 — the main merge ACCEPTED at the artifact, the prompt-form question CLOSED, two bank claims FAILED my read

My reads 2026-12-24 10:33–10:38 UTC (`date -u` in the same calls). Card time this turn: 0 s.

## 1 The merge delivery (run 4383, my own dispatch) — ACCEPTED
New pull-request head `2614117e`, parents `ec9afe46` + `b5251cb7` (main) — verified by me in a fetched clone. Every gate I set fires in the artifact:
- `git diff ec9afe46 2614117e -- mlx python` prints **NOTHING** → the merge changes no library source, so the seven-face board measured at `ec9afe46` remains the board for the merged build (C17's same-harness rule; the library bytes are identical).
- Changed paths between the two heads: **none** outside `GATE-CHANGELOG.md` (the conflict resolution) — `git diff --name-only` printed nothing else.
- `evidence/` file count identical before and after: 4971 → 4971 → nothing was dropped.
- `GATE-CHANGELOG.md` keeps both sides (491 lines, main's decode-parity entries and ours both present).
- One pull request open in the repo (API, 10:35:50Z) — the one-PR rule holds.
- Identifier tree scan at the MERGE head, run by me: 0 lines / 0 files for the personal-path, box-host, personal-domain and personal-email families.
- GitHub state: `mergeable=MERGEABLE`, `mergeStateStatus=BLOCKED` (a required check still running). CI is executing on this work for the first time: 4 of 5 actionable checks already `success` (Linux Fedora x86_64, Fedora aarch64, UBSAN, ASAN) at 10:38:37Z. I report that as machine state, not as readiness.

## 2 The prompt-form question — CLOSED, by the doer's tokenizer run
`chat=False`: 996 tokens, digest `13dfa6fb98fc7b0a`. `chat=True`: **1005 tokens, digest `c0bbac3255066885`** — exactly the digest every graded run carries. So the graded prompt is `harness/battery/identity_prompt.txt` in its chat-template form, and the pin's `prompt_sha` `d28eebde…` is the sha256 of the same file's **text** (`harness/run.py:353`), which is why the two strings never matched. RULING-4447's correction is confirmed by numbers, not just by my code read.
Consequence: the stored answer and our graded runs sit on the **same prompt**. The remaining difference between the stored key and what the reference produces today is settings/vehicle state — which is what step 2 tests (ordered 10:35:27Z, ~90–120 s of card, box idle since 05:30:55Z = 5 h 04 m).

## 3 Two bank claims FAILED my read at the tip — not closed
- The doer's line "the row-12, machine-time-ledger and GATE-CHANGELOG residue fixes are committed at `09008daf`": that commit is on **neither** durable surface. GitHub record tip `77154942` (mine, 10:10Z); bare mirror record tip `2de9834a` (07:3xZ); the object is not reachable from either fetch. The residue items stay OPEN until the commit is on the GitHub record branch (the mirror still rejects pushes, `receive.denyCurrentBranch` — piboy's repair).
- The step-1 digest run had no tracked artifact at any tip. Ordered as `evidence/p13-1218/r307-prompt-form-digest/` with command, both token counts, both digests, stamped `terminal.md`, `MANIFEST.md` + `MD5SUMS`.
Credit where earned: his claim about the checker ("19 rows, 0 failures") is consistent with my own runs, and he correctly stood down on R306 once I named run 4383 as the owner — no double launch, no double book.
