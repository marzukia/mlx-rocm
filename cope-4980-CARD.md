VERDICT: BROKEN — the HOLD direction is supported, but RULING-4980 is not supported as written because assertion 5's pre-scrub identifier counts do not survive the repository's established identifier scan.

# COPE-4980 — RULING-4980 judgement audit

## SOURCES AND SCOPE

Read this run: `e844ed7f08f9574bd29a8cbf35bbf56c96097607:evidence/p13-1218/r4960-completed-gap-reviews/RULING-4980.md`; matrix card `273a7daa3e6d02d10f491a37bfe824e2b5f51886:evidence/p13-1218/r4980-structural-path-map/CARD.md` and its `RUN-RECORD.md`; attention card `d0153dbe04358dc5f8c5be966b024bfa6540ca8a:evidence/p13-1218/r4960-focused-gap-reviews/STRUCTURAL-PATH-MAP-4981-CARD.md` and `RULING-4979.md`; original blobs `fa229cb9fb032fe28a7ece3544743e314b5ff142` and `efc09ccd6802b79091ae5ba916193b5d9406bf75`; `scripts/r309_board_finalize.py:76-87,194-216`; both frozen pins; filtered `MAPPING.csv` rows; candidate/rollback commit stats and diffs; hosted and bare `ls-remote`; GitHub PR/check-run APIs; and the reference SSH readback. No fleet-memory entry is used as performance evidence.

Read-only audit: no compile, build, model load, benchmark, GPU job, or new gate execution. Reads were bounded; no full `MAPPING.md` was used. Banked measurements remain banked, not fresh passes.

## PER ASSERTION

1. **FOLLOWS: YES.** `git show --stat e844ed7f...` shows the one-file addition, and the file at that exact record says `VERDICT: HELD with findings`; its opening paragraph keeps causality and the merge gate `UNJUDGED/HOLD`. The record path and SHA match the assertion.

2. **FOLLOWS: YES.** `git show --stat` was read for both card heads before their hunks. Fresh `git ls-remote origin` and `git ls-remote /srv/fleetwork/mlx-rocm.git` each returned matrix `273a7daa3e6d02d10f491a37bfe824e2b5f51886` and attention `d0153dbe04358dc5f8c5be966b024bfa6540ca8a`. Denominator: two asserted branch refs per remote; 2/2 refs match on each remote. The separately moving `candidate/r242-repeat-control` ref is not one of these two asserted card branches.

3. **FOLLOWS: YES.** The matrix card's ranked list has packed QMV versus materialized dequant+GEMM high/inferred, eligibility fallback and M=18 canonicalization high/inferred, launch/occupancy and stream-k medium/inferred, activation quantization/staging medium but unjudged, and cache/scratch plus GEMM library selection medium/low/inferred. The attention card's ranked list has final projection first, explicitly inferred and causally unjudged, followed by attention, small ops, memory staging, launch/occupancy, and graph/capture; graph/capture is unjudged. These are qualitative structural hypotheses, not measured causal shares. Ordinal ranks are read directly; this audit quotes no throughput percentage.

4. **FOLLOWS: YES.** Candidate `c3b59f3e41380f4197f0df079bae2b6d766290e2` and rollback `def837d62b47c7724a214c6cce86abdec73148cd` each have `git merge-base --is-ancestor ... 432cc9044bdefa070d8c3e0bfe7e51997b6e6b12` exit 1; both merge-bases are `98c9ffe9a8ee72c5e84d4222e80a9a2961b6aa9a`. Denominator: two comparison commits, two negative ancestry checks. Scoped `git diff --name-only ... -- mlx` output is empty for record versus candidate and record versus rollback: 0 differing C++ paths. `git show --stat` and parent diffs show only `harness/f32_logits.py` for the candidate and only `evidence/p13-1218/r4948/test_r4948_finalize.py` for rollback. Deliberate bad case: the candidate-versus-parent whole-tree diff is nonempty (`harness/f32_logits.py`), so the scoped C++ equality check is not vacuous.

5. **FOLLOWS: NO as written; the gates, CI, and PR subclaims follow.** The ruling names no identifier pattern set or raw scan artifact. Applying the repository's established nine patterns in `scripts/r309_board_finalize.py:76-87`, with the finalizer's occurrence-counting method at lines 194-216, to one original card blob per arm gives:
   - matrix: 1 Tailnet-IP hit + 3 `andryo` hits = **4**, not 5;
   - attention: 1 Tailnet-IP hit + 1 `andryo` hit = **2**, not 3.
   Denominator for each count: one original Markdown card blob scanned by nine regexes, counting each regex occurrence once. The same scan of the scrubbed blobs gives **0** for each, so the after-scrub subclaim follows. A different ad hoc three-pattern scan that also counts `ssh -o BatchMode=yes` can produce 5/3, but that pattern set is not stated in RULING-4980 and is not the established nine-pattern denominator. The original blobs are deliberate bad cases: their nonzero counts prevent a vacuous zero-scrub check.

   Both scrub commits are Markdown-only (`git show --stat`: matrix `CARD.md`; attention `STRUCTURAL-PATH-MAP-4981-CARD.md`). Therefore Ruff check, Ruff format check, and targeted tests are correctly **NOT RUN**, not passes. GitHub check-run APIs returned `total_count=0` for each of the two card commits (denominator: two commit check-run collections; zero returned runs). The GitHub PR API returned PR #23 `state=open`, `merged_at=null`, head `1aea7c32ca6caf222461c09082c18c3a3a0e1d02`.

## COPES FOUND

- **Wrong denominator / unsourced count:** assertion 5 reports matrix 5 and attention 3 without naming its detector or pattern set. The established nine-pattern scan gives 4 and 2 from the same original blobs; the after-scrub zeros do not repair the pre-scrub contradiction. This is a load-bearing delivery-evidence error, so the ruling is BROKEN as written even though its structural HOLD direction remains supported.
- No additional cope hit is needed for assertions 1-4: the cards label mechanisms inferred/unjudged, do not use hardware as a cause, do not convert NOT RUN into a pass, and include the rollback comparison. Current ref/API reads prove current state, not historical continuity.

## REFUTED BY EXAMPLE

The known-good audit method in `cope-4974-CARD.md` assertion 6 applies the nine established identifier patterns and names the denominator. Applying that method to the original R4980/R4981 blobs refutes the claimed 5/3 counts: the direct results are 4/2. The verified llama.cpp reference head `9ad28c31f576d14d681ab4880dea4d61ad112af1`, frozen pins, and filtered mapping rows also refute any stronger reading of the cards as a same-harness end-to-end causal measurement; they do not refute the cards' expressly qualified structural-hypothesis labels.

## THE GAP

- No raw identifier-scan output or committed pattern set supports the stated 5/3 counts. An erratum must correct the counts or supply the alternate detector and its denominator.
- No same-harness MLX-versus-reference end-to-end denominator or new causal A/B is present. Causality and the merge gate remain UNJUDGED/HOLD; no gate is cleared here.
- Current hosted/bare refs and the PR API prove current state only. They do not independently prove the historical word “remains” or every historical run-record status. The audit is pinned to record `e844ed7f...`; later hosted history is not silently attributed to that record.
- No fresh Ruff, format, targeted-test, compile, build, model, benchmark, or GPU result is claimed. The environment for the unexecuted gates is Python 3.13.12 with ruff 0.17.8 available but not invoked.

## CHEAPEST NEXT TEST

Run the existing `identifier_patterns()` scan over the four pinned card blobs, printing one count per blob and naming the nine-pattern denominator. Expected canonical result: original matrix 4, original attention 2, scrubbed matrix 0, scrubbed attention 0. If those counts match, bank an erratum replacing 5/3 with 4/2; if they do not, preserve the raw output and re-open the audit rather than choosing a pattern set after the fact. This read-only test settles the BROKEN finding; the separate same-harness causal A/B and provisioned targeted tests remain required next work.

## GATES / ENVIRONMENT

gates: ruff check ✗ NOT RUN — no changed Python files; Markdown-only read-only audit; Python 3.13.12, ruff 0.17.8 not invoked.
gates: ruff format --check ✗ NOT RUN — no changed Python files; Markdown-only read-only audit; Python 3.13.12, ruff 0.17.8 not invoked.
gates: targeted tests ✗ NOT RUN — no changed Python files and no provisioned pytest execution; 0 tests run.
model_origin: toggle

## DELIVERY

Fresh branch `cope/4980-r4980-judgement-audit`, based directly on `e844ed7f08f9574bd29a8cbf35bbf56c96097607`. Card: `cope-4980-CARD.md`. Run record: `evidence/p13-1218/r4960-completed-gap-reviews/COPE-4980-RUN-RECORD.md`. Hosted GitHub and `/srv/fleetwork/mlx-rocm.git` are pushed and read back at exit; no CI wait, merge, or deploy.
