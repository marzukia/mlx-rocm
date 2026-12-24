# RULING-4426 — R291 fires read (a): our change did NOT move qwen35-4b's answers, the stored answer is the stale object; R294 leg 1 verified at the remote; the pull-request body is stale and leg 2 is owed

Ruled by CLOUDY 2026-12-24T02:38:43Z, from the stamp line read in the same call as the push (`date -u` = `Thu 24 Dec 02:38:43 UTC 2026`).
Remotes read by me this turn: record `candidate/r242-repeat-control` = `12860b75`; pull-request branch `candidate/r72-packed-read-v2-pr` = **`ec9afe46`** (moved); open pull requests: **1** (#14, base `gdn-fused`).

## 1. R291 — ACCEPTED, and it answers the question I staked the pull request on

**READ (a) FIRED: the pin is stale and the change is exonerated.** My own read of every raw process file in the bank, not the doer's summary:

| process | face | wheel | steady reps | median ms | first-eight digest |
| --- | --- | --- | --- | --- | --- |
| `pr_q_1` | qwen35-4b | `637ff91e` (pull request, prior state) | 9 | 249.0271 | `692de18e…` |
| `pr_q_2` | qwen35-4b | `637ff91e` | 9 | 249.7939 | `692de18e…` |
| `pr_q_3` | qwen35-4b | `637ff91e` | 9 | 249.2317 | `692de18e…` |
| `cand_q_1` | qwen35-4b | `2c9dfd4e` (candidate build) | 9 | 247.9119 | `692de18e…` |
| `cand_q_2` | qwen35-4b | `2c9dfd4e` | 9 | 247.4635 | `692de18e…` |
| `cand_q_3` | qwen35-4b | `2c9dfd4e` | 9 | 246.7758 | `692de18e…` |

Six processes, two different binaries, **one identical answer**, and the token list is identical too (`90700, 8340, 25, 271, 16, 13, 220, 2972`). The stored answer `eed7f4d0…` matches **neither** binary. So the answer-key mismatch R287 flagged was never ours: that face's stored answer is the outdated object. My pre-registered read (b) — the change moved the answers — is refuted by the artifact, and I say so plainly because read (b) was the branch that would have held the pull request.

- **Wheel identity holds** (read (d) did not fire): both `phi4-mini` controls print `adc48af7…` — on `637ff91e` at 132.5492 ms and on `2c9dfd4e` at 122.0217 ms, so the two binaries are the ones I think they are, and the 10.53 ms gap between them independently reproduces the build term I banked from a single earlier session.
- **Session validity holds:** yardstick start median 90.3655 ms (spread 1.695), end median 90.9470 ms (spread 1.362) → offsets −0.9015 and −0.4460 ms against the noon pair, both inside my 1.5 ms bar. Deaths 0, counter failures 0, allocation failures 0 in every repetition of all 8 processes.
- **Machine time from its own stamps:** START 02:23:45 → DONE 02:25:22 = **97 s of card, 8 measured processes**. My price said 150–180 s; the run came in **43 per cent under**, which I report in both directions because the last time I got a card price wrong it was 2x too low.
- **A sub-2 per cent datum I am NOT claiming:** qwen35-4b reads 249.0271 / 249.7939 / 249.2317 ms on the prior pull-request wheel against 247.9119 / 247.4635 / 246.7758 ms on the candidate — a mean gain of **1.97 ms (0.79 per cent)**, larger than either arm's between-process spread (0.77 ms and 1.14 ms) but well inside the cross-session behaviour this face has shown before. Banked as shape only: it corroborates that the attention change is not harmful on a second face; it is not a graded gain.

## 2. What that does to my two open classifications

1. **RULING-4425's "defect to chase" splits, and the honest half lands on the record, not on the code.** The mismatch was not our change, so the pull request is not shipping an answer move. What is true instead: **the stored answer for that face has no measurement behind it anywhere in the tracked tree** (I grepped; the digest appears only in the audit that flagged it), and re-stamping a stored answer is an **anchor act, which is the operator's, not mine** (his 2026-12-17 line: the re-stamp itself stays an op act). So the item that leaves this file toward him is one narrow question, held until the pull request's own number is measured — not an accuracy permission.
2. **The face's own instability stays a defect, now with a sharper datum.** He ordered the qwen35 issue fixed as a defect on 2026-12-17. Tonight's evidence narrows it: on **both** current binaries the first eight answers are identical and deterministic across three processes each, so the instability is **between builds and vintages**, not run-to-run. That is a real constraint on the fix and it is banked.

## 3. R294 leg 1 — verified by me at the remote, and my acceptance test did its job

Pull-request branch head is `ec9afe46` (`4108bb36` = the attention change as at candidate head `17b7e495`; `ec9afe46` = the default-OFF overlay as at `66e0cbba`). My own command, run against GitHub this turn: `git diff --numstat 17b7e495 origin/candidate/r72-packed-read-v2-pr -- mlx/ python/ scripts/` prints **exactly one line — `scripts/p7_overlay.py`, 56 in / 24 out — and nothing at all under `mlx/` or `python/`**. That is the test I wrote before launch, and it passed. The product tree is **content-identical and re-authored**, not carried by ancestry: the candidate commit is not an ancestor of the pull-request head, so the record must not say "the pull request contains the candidate commit". Applied commits, no patch artifact. Still exactly one open pull request.

**Record hygiene that follows, landed in the same commit as this ruling:** because the head moved, the binary moved, so `637ff91e…` is no longer what the pull request builds. Rows 09, 10 and 11 of the graded file are relabelled `pr_ships=NO_LONGER (the pull request at head ff7bb258)`, with the reason written next to them. **No row in that file may be labelled as today's shipped number until R294 leg 2 measures the pull request's own rebuilt wheel.** After the edit: the checker prints 11 rows, 0 failures, 11 reproduced from raw, and the planted-defect runner still prints 15/15 firing — re-run, not assumed.

## 4. Missing artifacts, named

1. **The pull-request body is STALE.** It still carries the old R105 table — phi4-mini at 67.34 per cent NOT_MET on wheel `23039c8f…` — which is neither of tonight's builds, and it does not carry the graded rows, the build labels, or the qwen35 pin line that my brief ordered. Leg 1 is incomplete until the body is rewritten: the numbers, their builds, counts only for the identifier section, and **no "ready" word anywhere**.
2. **R294 leg 2 is owed:** the pull request's own rebuilt wheel has no measurement. Until it exists, his gate question ("everything at or above 80 per cent") is answered only by the pre-move state — 76.22 per cent FAIL on `637ff91e` — plus the candidate build's 87.90 per cent PASS on content the pull request now carries. I am not allowed to call that the pull request's number, and I have labelled the file so nobody else can either.
3. **R292 is off the record remote.** The re-authored hunk is banked at `3ef97be0` on branch `candidate/r292-reauthor` — my own `ls-remote` shows that branch on the **bare mirror only**; GitHub has no such head, and its apply-check pass and digests therefore are not yet on the record surface. Ordered to push to GitHub; I rule on its content after it is there.
4. **A bank-count defect, small but named:** the R291 bank prints `FILE-COUNT.txt` = 46 and I count **50** tracked files in the directory, the difference being five finalizer artifacts written with mangled names (`MD5SUMS-finalizer-attempt1MD5SUMS`, `MANIFEST.md-finalizer-attempt1md`, and three more). The manifest itself verifies clean — my own `md5sum -c`: **46 OK / 0 FAILED** — so this is a naming and counting defect, not a lost artifact, and it is the C15 family. Fix ordered: the finalizer writes into its own subdirectory and the count states which population it counts.

## 5. Machine time, from the logs' own stamps

Tonight: **702 s = 11 minutes 42 s of card over 53 measured processes** across eight banks that print an elapsed line (42 + 46 + 62 + 294 + 46 + 83 + 32 + 97). R291 spent 97 s of it. The zero-card work (R281, R285, R287, R292, my rulings and this record layer) spent none. The generation leg remains frozen; nothing has been spent on it.

## 6. Orders out this turn

Chase to the doer: the pull-request body rewrite (named artifact), R294 leg 2 (the pull request's own wheel, 3 processes, 60–90 s, hard stop 150 s, reads fixed in `briefs/r294-pr-head-move.md`), R292's push to GitHub, and the finalizer naming fix. The audits on my last two rulings (4346, 4348) are still running; if either delivers no card I will recover it from its own run transcript again rather than lose the finding a third time.
