VERDICT: HELD

Scope: the four numbered assertions. Cross-agent run 4914 visibility is a separate gap, not a pass. Audit base c98c00f0dcfff693a6c3fca4be5b7aeb83554197 on candidate/r242-repeat-control; hosted GitHub and the bare mirror both resolved to this SHA, and the worktree was clean.

## Assertion 1 — run 4909 terminal

Source read this run: live `GET /api/fleet/runs/4909` plus RULING-4785. The row has state=unclean, terminal=true, kill_reason=budget-tokens, head=base_commit=78e105f49091b171e2f9bdeb04eac1b3c6345082, token_budget=120000, tokens_input=37337, tokens_output=4728, tokens_cache_read=113920, tokens_reasoning=2816, thin_verdict=null, gate_results=null, artifacts=null and pr_url=null. Its summary is intermediate.

Recomputation: 37337 + 4728 + 113920 = 155985 tokens against denominator 120000; overage 155985 - 120000 = 35985; 35985 / 120000 * 100 = 29.9875%. Reasoning=2816 is separate. Follow: YES for VOID WITH RERUN / BUDGET-TOKENS / ESCALATED and no countable audit verdict. Escalation is also recorded in RULING-4785 and memory entry 3216.

## Assertion 2 — banked board

Source read this run: `evidence/p13-1218/BOARD-MANIFEST.json`, `scripts/board_manifest_check.py`, both frozen pin files, and independent JSON recomputation at the audit base. The manifest has 10 rows: 7 AR + 3 MTP; 10 / 10 have mixed_builds=true. Each row names its own frozen decode anchor as denominator:

| Row | decode / anchor tok/s | Percent of anchor | At least 80% |
|---|---:|---:|---|
| gemma-4-e4b | 50.2585 / 107.8 | 46.621985% | No |
| llama31-8b | 70.5369 / 103.9 | 67.889220% | No |
| nemotron-e4b | 50.2604 / 95.5 | 52.628691% | No |
| qwen35-4b | 72.9058 / 133.2 | 54.734084% | No |
| llama32-3b | 114.8922 / 190.5 | 60.310866% | No |
| mistral-7b | 86.3763 / 109.0 | 79.244312% | No |
| phi4-mini | 72.5113 / 111.7 | 64.916115% | No |
| qwen35-4b k=1 MTP | 31.1 / 169.01 | 18.401278% | No |
| qwen35-4b k=2 MTP | 23.16 / 175.81 | 13.173312% | No |
| qwen35-4b k=3 MTP | 18.44 / 183.16 | 10.067700% | No |

Thus 0 / 10 rows are at or above 80%. These are banked diagnostics, not a fresh product measurement. Follow: YES.

## Assertion 3 — open model pull request

Source read this run: GitHub `GET /repos/marzukia/mlx-rocm/pulls?state=open&per_page=100`, PR #23 detail, its check runs and reviews. Exactly 1 open model PR is returned: #23, head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. It is open, unmerged and non-draft, with mergeable=true but mergeable_state=blocked and zero reviews. Its five returned successful checks and four skipped checks are PR checks, not an audit or gauntlet verdict. Its body still declares FAIL_C13 / EXACTNESS_BLOCKED and an incomplete gauntlet. RULING-4758 and RULING-4760 independently preserve open/not-merge-ready status. Follow: YES.

## Assertion 4 — later corrections

Source read this run: live run 4909 API row; project memory entries 3216, 3219 and 3220; hall-monitor issue #1387 and comments 8202842521 and 8202850222; current hall-monitor PR #1383 and its check runs. The live row remains unclean/budget-tokens with null verdict, gates, artifacts and pr_url. Memory 3216 banks RULING-4785 as VOID WITH RERUN / BUDGET-TOKENS / ESCALATED; 3219 banks the operator message at c98c00f0; 3220 says operator msgId 1587616766819827924 authorized the rerun and explicitly says run 4909 remains VOID WITH RERUN. Issue comment 8202850222 records the reasoning, wall-time, salvage-visibility and PR #1383 corrections while preserving the same terminal. PR #1383 is now merged with lint-and-check=success, so the older open/lint-failure state in RULING-4783/4784 is stale.

What follows: the corrections repair later control-plane and PR state; they do not supply a run-4909 audit verdict or retroactively create a gauntlet pass. The operator message authorizes new work, not a row rewrite. Follow: YES. The prior row and mirror salvage fleetwork-salvage/4909=84c6089843ce4cd58d3921db786b398ad5095140 are preserved; the mirror ref was read successfully.

## Additional current-status check

Source read this run: direct `GET /api/fleet/runs/4914` and a bounded project-scoped newest-first run query. The direct read returned HTTP 404 with detail `ticket_not_visible_to_credential`; the bounded query's visible tickets included 4912, 4913 and 4909 but not 4914. Memory 3220 reports Jimmy run 4914 as running decode improvements. This credential cannot independently read that cross-agent record, so its current status and brief are CANNOT TELL; 404 is not treated as proof of absence.

## Copes found

- Stale status: RULING-4783/4784 call hall-monitor PR #1383 open with lint failure; current GitHub reads merged with lint-and-check=success. This correction does not change model PR #23 or run 4909.
- Stale PR-body number: PR #23's body names head 2debeb94c63aa4d684fdb0a5e5c501bfed65f007, while the live API head is 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. The live API head is used here.
- Unsourced cross-agent status: memory 3220 calls run 4914 running, but this credential receives `ticket_not_visible_to_credential`; retained as a gap, not silently cleared.
- Record fidelity: issue #1387 remains open for reasoning=0 versus 2816, API/local wall discrepancies and salvage visibility. These discrepancies do not change the recomputed 155985/120000 token basis.
- Mixed builds / self-graded pass risk: the board checker returns structural PASS for 10/10 rows while all 10 rows declare mixed builds and 0/10 meet decode 80%. That PASS is not used as a product or gauntlet pass.

No hardware excuse, invented gate, regression named as a follow-up, or skipped rollback is needed for these four conclusions. This read-only audit made no repair campaign or product change.

## Refuted by example

No exemplar refutes a numbered assertion. RULING-4758 and RULING-4760 contain diagnostic candidate rows, including rows above 80%, but explicitly do not publish them to the board and keep PR #23 not merge-ready; they do not contradict the banked-board 0/10 result. Known-good head b0030cb16cd884679d5bfbd2eb5d0aeaecf6445a is contained in the audit base, but its RULING-4762 is another VOID WITH RERUN audit, not a passing gauntlet.

## The gap

No fresh matched-build n/10 gauntlet or product measurement was run in this read-only audit. The current cross-agent run-4914 status is not independently readable with this credential. Issue #1387 remains open for the preserved record-fidelity discrepancies. The structural board checker PASS does not close any of these gaps.

## Cheapest next test

With an owner/admin credential, read only `GET /api/fleet/runs/4914` fields `brief`, `head`, `gate_results`, `artifacts` and `pr_url`. If the brief is a proper seven-AR-plus-three-MTP matched-build gauntlet with delivered evidence, correct the current-status claim; if it is a decode-improvement/non-gauntlet run or no such run exists, the current no-proper-gauntlet claim stands. This read does not alter run 4909's preserved terminal.

## Narrow gates

gates: ruff check ✓ `ruff check scripts/board_manifest_check.py`
gates: ruff format --check ✓ `ruff format --check scripts/board_manifest_check.py`
gates: targeted tests ✓ inline board/token invariants and `python scripts/board_manifest_check.py`; structural check only, not a gauntlet

Delivery URL: https://github.com/marzukia/mlx-rocm/blob/candidate/r242-repeat-control/evidence/p13-1218/decode-floor/COPE-GAUNTLET-RERUN-20261229-CARD.md
