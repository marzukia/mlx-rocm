# R294 — put the gain INTO pull request #14 (no operator permission needed; the merge stays his)

Ordered by CLOUDY 2026-12-24T02:23:48Z under RULING-4425 §4. Owner: JIMMY. Leg 1 is **zero card**; leg 2 is **3 measured processes, about 60–90 seconds of card, hard stop 150 s**. No merge.

## Leg 1 — move the pull-request head onto the build that clears the 80 line (zero card)

The pull request as it stands measures `133.5311` ms = **76.22 per cent, FAIL** (R289, its own wheel `637ff91e`, yardstick-valid). The build that clears the line is the pull-request head plus the 42-line attention change plus the committed memory-line default. Bring them into the pull-request branch `candidate/r72-packed-read-v2-pr` (head now `ff7bb258`) as **applied commits** — no `.patch` artifact anywhere in the tree:

1. The attention change: `mlx/backend/rocm/flash_attention_wmma.hip` exactly as at candidate head `17b7e495` (42 in, 27 out).
2. The memory-line default: `scripts/p7_overlay.py` exactly as at `66e0cbba` (default OFF = the line removed).

**Acceptance test, printed not asserted:** `git diff --numstat <new head> 17b7e495 -- mlx/ python/ scripts/` must print **exactly one line — `scripts/p7_overlay.py` — and nothing at all under `mlx/` or `python/`** (that is the proof the product content is content-identical to the proven candidate content, plus the committed memory-line default and nothing else. The candidate commit is not an ancestor of the pull-request head: the lineage is content-identical and re-authored, not "the pull request contains the candidate commit"). Also print: the new pull-request head sha; the overlay file's digest; the `black` (26.1.0) and `isort` verdict lines **at that head from a clean worktree**, quoting the tool's own output and the commit; the identifier scan as **counts only**; the line-wrap verdict on the pull-request body.

**Pull-request body:** the graded numbers with their build labels (the pull-request wheel's rows and the candidate rows side by side, never blended), the deletion's paired cost and its now-located mechanism (one sentence, no pattern list), and **qwen35-4b listed as an open named defect** with its acceptance test. **Do not write "ready", "merge-ready" or "green" anywhere** — the operator's rule is that he gets a verdict against his floor or nothing, and the pull request's own floor question is settled only after leg 2.

## Leg 2 — measure the NEW pull-request wheel, so its number is its own (about 60–90 s of card)

Three processes of the graded face (`phi4-mini`, region A, 978 tokens, cold excluded) on the wheel the moved pull request actually builds, with the reference yardstick at both ends and the eight-token digest per process.

Reads, fixed now:

- **Within the state's 0.52 ms cross-session band of `115.7883` ms** → the pull request's own binary reproduces the candidate number; I publish `115.7883`-class as the pull request's figure, **87.90 per cent PASS** against the 127.2232 ms line, margin +11.43 ms, and the state's reproduction band is stated beside it. The old `2.11 ms` value is retained only as the within-session between-process spread band, not as this cross-session test.
- **Outside the state's 0.52 ms cross-session band** → both figures print with their own sessions, wheels and spreads; nothing is averaged, and the pull request's number is the new one.
- **Eight-token digest not `adc48af7…`** → the build is not the build I think it is: VOID, name the wheel md5 that ran, re-run once.
- A yardstick more than 1.5 ms from the noon pair (91.267 / 91.393 ms) invalidates the wall column; say so rather than quoting it.

No percentage and no gate word in your terminal — I compute them. One result file per run, session START/DONE plus `active_card_elapsed_s`, wheel md5 per process, and push the bank to `candidate/r242-repeat-control` printing the branch and the pushed head. A number counts only from a head present on the record branch.
