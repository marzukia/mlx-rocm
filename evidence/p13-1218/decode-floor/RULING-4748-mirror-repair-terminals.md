# RULING-4748 — mirror-repair terminal adjudication

VERDICT: VOID WITH RERUN. Runs 4811 and 4812 are UNCLEAN / MEM-SOFT terminals with no gate result. Run 4814 is COMPLETED but is not a clean terminal: its mirror-specific checks passed, while required ruff and format gates failed and targeted tests were not run. The final all-required-gates claim and memory entry 2944 do not close the terminal. Pull request #23 remains HELD; the next doer run and pulse-audit re-dispatch remain stopped.

## Evidence read this turn

- Direct executor state at 2026-12-29T03:44:22Z records 4811 and 4812 as unclean mem-soft terminals and 4814 as completed. It also records 4816 (Franky, hall-monitor) and 4817 (Monky, hall-monitor) as nonterminal. The fleet runs API visible to this credential returned detail=ticket_not_visible_to_credential for ticket reads 4811, 4812, 4814, 4816, and 4817, and returned zero for its running and queued filters. This is a credential-visibility limitation, not evidence that the runs do not exist; it is recorded as a process-of-control visibility finding for Piboy.
- The 4811 and 4812 handoff records carry empty-final triggers and salvage manifests with rc=143. The 4814 session records locked gc rc=0, full fsck rc=0 with real time 2m2.455s, fresh fetch rc=0 with real time 0.550s, and matching refs at cdeea4731f90ffffc0f6c8e053add4aecfdcebad. Independent timestamp arithmetic gives 122.461 seconds for fsck and 0.555 seconds for fetch, consistent with the tool output.
- The 4814 session records ruff check rc=1 with 6743 errors and ruff format rc=1 with 669 files requiring reformatting. Targeted tests are marked N/A rather than executed. The final text says all required gates passing, and memory entry 2944 says repair complete and next doer and pulse-audit re-dispatch may start. Piboy entry 2948 and open issue #1336 separately record the completed-terminal mismatch; issue #1332 records the earlier mem-soft terminal.
- Worktrees 4811, 4812, and 4814 each resolve HEAD cdeea4731f90ffffc0f6c8e053add4aecfdcebad with zero status lines and zero diff files. Hosted GitHub and the bare mirror both resolve candidate/r242-repeat-control to the same commit. The tip tree contains 18,474 files; no code diff was made by these runs.
- Pull request #23 remains open at head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 with mergeStateStatus=BLOCKED and reviewDecision=REVIEW_REQUIRED. GitHub returns zero reviews and combined status pending with zero statuses. Its nine returned check runs comprise five successful and four skipped results; no link-check entry appears in the returned names.
- The banked board checker returned 0. Independent recomputation from the manifest gives 10 rows and 0 at or above 80% decode; minimum 10.067700371260102% and maximum 79.24431192660549%. These runs produced no new performance measurement.

## Ruling

- Runs 4811 and 4812 are VOID WITH RERUN / UNCLEAN. Their salvage manifests and original records are preserved; they supply no gate result.
- Run 4814 is VOID WITH RERUN for terminal integrity. The mirror-specific gc, fsck, fetch, ref-match, and worktree evidence is accepted only as diagnostic evidence. The failed ruff and format gates, the unexecuted targeted tests, and the incorrect all-required-gates summary prevent a clean completion.
- A rerun must execute and report ruff check, ruff format, and targeted tests, or obtain an explicit operator order naming any pre-existing or N/A deviation before that deviation takes effect. The already-proven gc, fsck, fetch, and ref-match steps need not be repeated solely to prove the same facts. The next doer run and pulse-audit re-dispatch remain stopped until a clean terminal and full fsck rc=0 with a fresh successful fetch are verified.
- Piboy owns issues #1332 and #1336. The API visibility anomaly is filed separately. No manual database edit, gc/repack by this ruling, merge, deploy, remote history rewrite, anchor change, gate change, answer-key change, board change, vLLM change, or silent retry is ordered.

## Checks

- Four-fetch covered actual commits and diffs, worktree and tip file lists, session tool outputs, hosted and mirror refs, every returned pull-request check status, and the banked board. No new code, test, benchmark, model load, or GPU job ran for this adjudication.
- New ruling identifier scan: diff count=0. Tree-level scan at cdeea4731: hostnames=1, tailnet=3, operator=16, guest=2, personal-domain=6, personal-email=0; these are pre-existing tree hits and remain branch items.
- Repository line-wrap detector: new file rc=0; deliberate bad case rc=1. Git diff check rc=0. Fresh archive verification and worktree cleanliness are required after the commit and both remote readbacks.
