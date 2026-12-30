# RULING-4787 — run 4915 memory-soft terminal

VERDICT: VOID WITH RERUN / MEM-SOFT / ESCALATED. No decode result is delivered. Preserve the run row and salvage; no silent retry while run 4914 owns the round.

## Evidence read this turn

- Terminal and accounting: hall-monitor issue #1388 and comments 8204055901 and 8204093358 record state=unclean, terminal=true, kill_reason=mem-soft, API input=1337232, output=7810, cache_read=0, token_budget=null, reasoning=0 and wall_time=313 seconds. The local live record has input=1221311, output=7113, total=1228424 and wall=260 seconds; the handoff records empty-final at 23:57:23Z and rc=143. The API row is not visible to this credential, so both accounting bases are preserved.
- Memory arithmetic: the effective 8G cap is 8,589,934,592 bytes and the 90% soft threshold is 7,730,941,132 bytes. The recorded mem_peak=8,223,457,280 bytes exceeds that threshold by 492,516,148 bytes and reaches 95.733643% of the cap. The hard cap has 366,477,312 bytes remaining; the soft guard, not a hard OOM, fired. API wall=313 seconds versus local wall=260 seconds and local start/handoff=271.861 seconds are record-fidelity discrepancies, not a wall gate because wall_timeout=null.
- Actual commit, files and checks: the worktree HEAD is c98c00f0dcfff693a6c3fca4be5b7aeb83554197, detached, with no tracked diff, branch, gate results, artifacts or PR URL. Salvage ref fleetwork-salvage/4915=dae3457dad22850243e058deca58c9d5030e9e62 exists on the mirror while API salvage_head=null. No CI check is attached to this run. The current model pull request #23 remains open and blocked with zero reviews, five SUCCESS and four SKIPPED checks, and no link-check entry; the record-head commit has zero check runs.
- Baseline and ownership: run 4914 remains active with candidate/r242-repeat-control checked out at 33b4a1e5463a390790827d67429e27488d3ee26d, while run 4915 shares base c98c00f0dcfff693a6c3fca4be5b7aeb83554197. This is a one-owner violation and no countable decode result. Hosted and mirror refs have diverged at 4459a551b1cd9018ebd8bbd2bd16c5810a586f55; no fast-forward is claimed.

## Ruling

Run 4915 is VOID WITH RERUN / MEM-SOFT / ESCALATED. Preserve the run row and salvage ref fleetwork-salvage/4915=dae3457dad22850243e058deca58c9d5030e9e62; issue #1388 remains open. A rerun requires run 4914 to reach terminal, control-plane correction, one owner and an explicit memory bound. No merge, deploy, direct database edit, remote-history rewrite, anchor, gate, answer-key, precision or vLLM change is authorized.

## Provenance

Sources read: issue #1388 and its comments; local live, handoff, salvage, output and session records; worktree head, diff and refs; mirror and hosted refs; current pull-request checks; memmax.py and memsoft.py. Cope classes checked: memory-soft execution defect, empty final, duplicate ownership, wrong accounting basis, unsourced status and record fidelity.
