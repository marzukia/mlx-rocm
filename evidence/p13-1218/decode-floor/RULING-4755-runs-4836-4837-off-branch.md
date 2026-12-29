# RULING-4755 — runs 4836 and 4837 off-branch terminals

VERDICT: VOID AS EXECUTED / RERUN REQUIRED. Runs 4836 and 4837 executed at pull request #23 head 1aea7c32, which is not contained in record branch candidate/r242-repeat-control at 8a59862d. Both ended without a final gate summary or verdict; run 4836 also has a rumination trigger. Neither supplies a gate result. Pull request #23 remains OPEN/BLOCKED and is not merge-ready.

## Evidence read this turn

- Hosted GitHub and the bare mirror both resolve the record branch to 8a59862db250d213f7e7cc2bc2ff76b8f8bbace4. The merge-base containment check for 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 returns rc=1. Both run worktrees are clean with empty diffs, but each tip has only 1414 tracked files and lacks evidence/p13-1218/BOARD-MANIFEST.json. Run 4836 triggers are empty-final and rumination; run 4837 triggers empty-final.
- CI and checks: the open pull-request count is one, #23 at head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. GitHub returns nine check runs, five successful and four skipped, combined status pending with zero statuses, zero reviews, and no link-check entry. The record head returns no check runs and combined status pending with zero statuses.
- Numbers: the record-head board remains ten rows with zero at or above 80% decode, minimum 10.067700371260% and maximum 79.244311926606%. The pull-request-head manifest is absent, so no valid board comparison exists at the executed head. Neither run produced a performance measurement.

## Ruling

- Both terminals are VOID AS EXECUTED / RERUN REQUIRED. The off-branch head, missing board manifest, and empty-final or rumination triggers are execution defects. No number from either run counts as a gate result.
- A later doer run must execute on a head contained in the record branch and must produce a clean terminal with a final verdict and gate results.

## Checks

- Identifier scan at the tip, counting git grep content lines plus git ls-files path lines and excluding the detector's own pattern file: hostname=0, tailnet=3, operator=13, guest=0, personal-domain=6, personal-email=0; new-file diff count=0. These are pre-existing tree hits and branch items.
- Repository line-wrap detector: new ruling rc=0; deliberate bad case rc=1. Git diff check rc=0. Fresh archive verification and worktree cleanliness are required after the commit and both remote readbacks.
