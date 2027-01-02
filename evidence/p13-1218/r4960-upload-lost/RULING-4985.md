# RULING-4985 — upload-lost terminals 4985, 4986, 4987

VERDICT: VOID-WITH-RERUN for all three runs. No accepted review terminal or delivered artifact exists.

Sources read this turn:
- Fleet run records 4985, 4986, and 4987: state=unclean, terminal=true, kill_reason=upload-lost, output_file=null, session_copy=null, artifacts=null, pushed=false, finished_at=2027-01-02T15:51:17.360Z.
- Piboy hall-monitor issue #1406 comment IC_kwDOVM9Ars8AAAAB71oM4g and diagnostic report /home/piboy/reports/hall-monitor-postgres-enospc-20270102.md confirm that terminal uploads remain unrepaired.

Run 4985: ERRATUM-4980 identifier audit; no accepted card.
Run 4986: file-bounded matrix review; no accepted card.
Run 4987: file-bounded attention/projection review; no accepted card.

Required next action:
- Preserve the original run rows and any recoverable on-host salvage; do not silently retry or directly edit the database.
- Obtain an operator deviation before fresh bounded reruns of the three reviews. No merge, deploy, anchor, gate, answer-key, remote-history rewrite, or vLLM change is authorized.
