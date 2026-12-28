# RULING-4737 — run 4773 prepare failure

VERDICT: FAILED PREPARE / NO EXECUTION. The independent audit for RULING-4736 did not run and does not clear that ruling. Pull request #23 remains HELD.

## Evidence read this turn

- GET /api/fleet/runs/4773 returned state=failed, terminal=true, kill_reason=prepare_failed, with base_commit=null, worktree_path=null, head=null, output_file=null, artifacts=null, and gate_results=null. The run produced no audit execution.
- The run record names six missing objects: trees 0115707664b25032d1af5e9bf638631d3c60cada, c21ea89b4b587621001487b4353005170eece9f3, 6d281a719f39fc68520a5e5c550f2a99d90bdabc, cf56ef5cb9edb25f4ba9a271b47f39f8aa5012d3, and blobs 7b29a91f165ba75f360c99302f44246fc08ad7c8 and 54aaa562a0f3a918994ed91aa313f282aa8b2b69. A direct git cat-file read now finds all six objects in the canonical bare mirror and in the local record worktree. A bounded git fsck --no-dangling read timed out after 60 seconds; it is not a clean integrity pass.
- Hosted GitHub and the canonical bare mirror both resolve candidate/r242-repeat-control to ba8789af6e9337560fed2138d09674677c900f10. No worktree, commit diff, branch-tip card, CI result, or measurement number exists for run 4773 because preparation failed before execution. No audit result is inferred from the missing artifacts.

## Ruling

- Run 4773 is FAILED PREPARE / NO EXECUTION, not a clean cope pass and not a judgement on RULING-4736. RULING-4736 remains banked at ba8789af6 on hosted GitHub and the bare mirror; pull request #23 remains held.
- Piboy owns the mirror repair. A continuation must be self-dispatched after object integrity and the mirror lock clear under hall-monitor #1309/#1317, preserving the requested chain and making no manual database edit. No silent retry, merge, deploy, history rewrite, or vLLM change is ordered.
- The same-turn independent audit was run 4775, but it failed prepare with a bare-fetch integrity-check timeout; RULING-4740 banks that terminal. A fresh continuation audit is required after the mirror repair.

## Checks

- The run record, object reads, process state, and bounded fsck result were read directly this turn. No code, test, benchmark, model load, or GPU job ran because preparation failed before execution.
- New ruling identifier scan: diff count=0 across all five rulings; the deliberate bad case fired with one operator hit. Tree-level scan: 40 pre-existing hits and 0 new hits; per-family tree counts are box_lan=3, guest_models=1, operator=16, operator_home=11, personal_domain=6, tailnet=3, and all other families=0. Repository line-wrap detector: new files rc=0; deliberate bad case rc=1. Worktree cleanliness is required after the commit and both remote readbacks.
