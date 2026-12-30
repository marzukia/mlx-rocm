# RULING-4789 — run 4914 terminal adjudication

VERDICT: VOID AS EXECUTED / MEM-SOFT / OFF-BRANCH / ESCALATED. No countable decode result is delivered. Preserve the run row, refs and local salvage manifest; no silent retry.

## Four-fetch evidence read this turn

- Actual terminal and accounting: the linked API record shows state=unclean, terminal=true, kill_reason=mem-soft, mem_peak=8,589,934,592 bytes against memory_max_effective=8G, wall_time=3511 seconds, token_budget=null and reasoning=0. The local live record has input=23385019, output=226510, total=23611529 and wall=3501 seconds; the handoff records empty-final, context-threshold, stop-length and rumination triggers. The API row is not visible to this credential, so both records are preserved.
- Memory arithmetic: 8G is 8,589,934,592 bytes and the 90% soft threshold is 7,730,941,132 bytes. The recorded peak equals the hard cap and exceeds the soft threshold by 858,993,460 bytes. API wall=3511 seconds versus local wall=3501 seconds is a record-fidelity discrepancy, not a wall gate because wall_timeout=null.
- Actual commits and files: the delivered head is 33b4a1e5463a390790827d67429e27488d3ee26d, detached after terminal. Commit 8e9e38afe4170a7ab53ea883ad88c2d2bde457b8 changes qmm.hip and adds route-control-4914.py and route-control-4914.sh; commit 33b4a1e5463a390790827d67429e27488d3ee26d adds seven lines to qmm.hip. The hosted commit lookup returns 422, so this head is off the hosted record branch. The API records pushed=true but push_verified=false, pushed_head=null, push_stale_remote with mirror 33b4a1e5 versus hosted bf5ab0eb, and pr_url_gap. gate_results and pr_url are null.
- Files, checks and absence claims: the API file list also includes the earlier COPE-GAUNTLET-RERUN card, so the delivered head is not a clean single-owner product result. No bare fleetwork-salvage/4914 ref was found; the local salvage manifest is present with rc=0 and g6_reason=empty-final. The current model pull request #23 remains open and blocked with zero reviews, five SUCCESS and four SKIPPED checks, and no link-check entry; the hosted record-head commit has zero check runs.
- Numbers against the banked baseline: the mirror board at 33b4a1e5463a390790827d67429e27488d3ee26d still has 10 rows, all mixed_builds=true, and recomputed decode is 0/10 at or above 80%. The run has no verdict or performance result file; its token total is accounting only, not a performance measurement.

## Ruling

Run 4914 is VOID AS EXECUTED / MEM-SOFT / OFF-BRANCH / ESCALATED under C4 and C22. Preserve the API and local rows, the mirror commits and the local salvage manifest; do not silently rewrite history or retry in place. Controlled integration requires an operator decision between a controlled merge and a forced replacement after the holder terminal. A fresh run requires one owner, an explicit memory bound and a hosted record-branch head. No merge, deploy, direct database edit, remote-history rewrite, anchor, gate, answer-key, precision or vLLM change is authorized.

## Provenance

Sources read: linked API record for run 4914; Jimmy's terminal message; local live, handoff, salvage, output and session records; both mirror commit diffs; hosted and mirror refs and GitHub check lookups; board manifest and frozen pins; memmax.py and memsoft.py; operator msgId 1587616766819827924. Cope classes checked: memory-soft execution defect, empty final, off-branch head, failed push verification, duplicate ownership, wrong denominator, unsourced status and record fidelity.
