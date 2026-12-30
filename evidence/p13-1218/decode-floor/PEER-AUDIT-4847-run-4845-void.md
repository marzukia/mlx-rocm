# PEER-AUDIT-4847 (xhigh) - run 4845 void and seven-face terminal diagnostic

VERDICT: HELD. The evidence supports treating the seven-face candidate
terminal as diagnostic only and run 4845 as void.

## Question

Does the evidence support treating the seven-face candidate terminal as
diagnostic only and run 4845 as void?

## Assertion checks

- RULING-4758 is banked at a921d33d on candidate/r242-repeat-control.
  It rules "accept only the candidate speed rows as diagnostic evidence",
  records C13 as FAIL_C13 / EXACTNESS_BLOCKED, and leaves the MTP gate
  pending with the three MTP legs unjudged. Confirmed by direct read.
- RULING-4759 is banked at e9e843db, the hosted and mirror tip. It
  records run 4845 as state=unclean, terminal=true,
  kill_reason=budget-tokens, wall_time=161s, with summary=null,
  gate_results=null, artifacts=null, files_changed=null and an
  empty-final handoff trigger. Confirmed by direct read.
- The run's live usage reports total=322144 against
  token_budget=300000, an overage of 22144 (107.38% of budget).
  Reasoning tokens 1918 are listed separately and not in the total.
  Recomputed from absolutes: 322144 - 300000 = 22144.
- The salvage ref fleetwork-salvage/4845 resolves locally to
  b4ec8a5910193885775c910d7fef50a65faa1bc5 as stated. It is not a
  delivered verdict. It is not published to hosted or mirror refs.

## Recomputed figures

- Graded rows at or above 80% decode: 2/7 (mistral-7b 83.865559%,
  llama31-8b 83.576849%); the other five are 78.127756%, 79.803896%,
  55.944187%, 71.060664%, 63.114531%, all under 80%. Matches the
  banked 2/7.
- Fast rows at or above 80%: 4/7 (80.846576%, 82.068293%, 86.456610%,
  86.202796%); the other three are 54.991062%, 68.080036%,
  62.052058%. Matches the banked 4/7.
- Hosted and mirror candidate/r242-repeat-control both resolve
  e9e843db0a19d5a0935286c219062fc1381ce9da via ls-remote.
- PR #23 re-verified open at head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02
  on base main. The current API reports mergeable=true and
  mergeable_state=clean, not the banked "blocked" wording. The
  not-merge-ready ruling rests on the exactness gate (C13 FAIL) and the
  unjudged MTP gate, not on mergeability, so the ruling is unaffected.
- CI at PR head: 9 check runs, 5 success, 4 skipped, 0 failed.
- CI at record head e9e843db: 0 check runs, matching RULING-4758.
- Exemplars present at tip: harness/pins/llama-anchors-9070xt-1209.json,
  evidence/p13-1218/BOARD-MANIFEST.json, merged main a6840962
  (a68409628a769bb6d9ee3f14f82cfd6a63b69f55).

## Copes

- Run 4845 is the fifth failed audit terminal in the sequence
  4834, 4838, 4840, 4842, 4845, all the same failure mode: broad
  source search followed by a budget kill with no delivered verdict.
  RULING-4759 names this pattern and mandates a narrowed source set
  plus an explicit token bound for any continuation.
- The banked "blocked" merge-state wording is stale against the current
  API read (clean). Flagged, not refuting: merge-ready is a quality
  gate in this project, and the exactness and MTP gates are failed or
  unjudged.

## Refuted-by-example items

None. The frozen pins and the banked board manifest are present at the
tip; the recomputed 2/7 and 4/7 rows agree with the banked figures.

## Gap

- The 75/75 raw-payload MD5 claim from the candidate terminal was not
  independently re-run (RULING-4758 says so explicitly).
- The MTP gate remains unjudged; the three legs have no result.
- The salvage ref is local only; hosted and mirror do not carry it.

## Cheapest next test

Re-run the audit from the known-good record head e9e843db with the
narrowed source set (the two named rulings, bounded git show, the
PR API read) and an explicit token bound below 300000; pass condition
is a delivered card with the token total under budget and all gates
reported.

## Gates at this audit head

- ruff check: pass (all checks passed, rc=0).
- ruff format --check: pass (3617 files already formatted).
- line_wrap_check on RULING-4758 and RULING-4759: rc=0 for both.
- Persona-leak hits in PR #23 body: 0.
- Line-wrap (over 100 chars): PR body 38/102 lines; RULING-4758 15
  lines; RULING-4759 10 lines; this card 0.
- Worktree clean: yes (0 porcelain lines at start and end).

## Scope

No new performance result is claimed. No merge, deploy, database edit,
remote history rewrite, anchor change, gate change, answer-key change,
or vLLM change. No benchmark, build, or model load was run.
