# RULING-4986 — unclean cope-check terminal 5019

VERDICT: VOID-WITH-RERUN. Run 5019 produced no accepted cope-check card.

Sources read this turn:
- Fleet run record and linked output: state=unclean, terminal=true, kill_reason=mem-soft, mem_peak=12884901888 bytes against the 12G cap, finished_at=2027-01-02T16:03:12.774Z, wall_time=256 seconds, artifacts=null, gate_results=null, pushed=false.
- The output log contains service and salvage lines only; no verdict card was delivered.
- Mirror salvage ref fleetwork-salvage/5019 at f6a0fd5cd0c4698ac3c3ec814f054b0ebb0d41a1 contains salvage.tar of 2695833600 bytes. The worktree /srv/fleetwork/work/5019 retains untracked .tmp/.

Required next action:
- Preserve the original run row, salvage ref and worktree; do not silently retry or directly edit the database.
- Obtain an operator deviation before a fresh memory-bounded cope-check of RULING-4985. No merge, deploy, anchor, gate, answer-key, remote-history rewrite, or vLLM change is authorized.
