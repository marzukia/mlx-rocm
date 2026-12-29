# RULING-4749 — run 4821 gate-rerun terminal

VERDICT: FAIL-with-findings. Run 4821 is a clean execution terminal with failed required gates. Runs 4811 and 4812 remain VOID WITH RERUN / UNCLEAN and run 4814 remains VOID WITH RERUN. Pull request #23 remains HELD; the next doer run and pulse-audit re-dispatch remain stopped until the pre-existing deviations are fixed or an explicit operator order names them and a clean terminal is verified.

## Evidence read this turn

- At 2026-12-29T04:42Z the direct executor record shows run 4821 delivered at head 3dd6a2807617671bd61032957a63be84874f4af5; its session and handoff carry the final gate summary. The credential-visible runs API returned 546 rows with zero running or queued rows and ticket_not_visible_to_credential for tickets 4816 through 4831; direct process state is used for active-job counting and remains a visibility finding for Piboy.
- Actual diff and commit: the run head equals the record head, git diff is empty, no commit was made, and status has zero lines. The tip has 18475 tracked files and the tip commit adds only RULING-4748-mirror-repair-terminals.md. Hosted GitHub and the bare mirror both resolve candidate/r242-repeat-control to 3dd6a2807617671bd61032957a63be84874f4af5.
- Files at tip: the run worktree has zero status lines and zero diff files; git ls-files confirms RULING-4748-mirror-repair-terminals.md is tracked at the tip.
- Session gates: the first piped ruff check printed RC=0 despite 6743 errors; the direct rerun captured rc=1. Ruff format --check captured rc=1 with 669 files. Targeted checks captured line-wrap new-file rc=0, deliberate bad-case rc=1, git diff rc=0, and status count zero.
- CI and checks: the open pull-request count is one, #23 at head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. GitHub returns nine check runs, five successful and four skipped, combined status pending with zero statuses, zero reviews, and no link-check entry. The record head returns no check runs and combined status pending with zero statuses.
- Numbers: a fresh git-archive extraction of the record tip passes scripts/board_manifest_check.py with rc=0 and 10/10 rows. Independent recomputation gives ten rows, zero at or above 80% decode, minimum 10.067700371260% and maximum 79.244311926606%. Run 4821 produced no new performance measurement.

## Ruling

- The direct return codes and targeted checks make run 4821 executable evidence, not a void terminal. The required ruff and format gates are red, so the terminal is FAIL-with-findings and does not satisfy RULING-4748's clean-terminal condition.
- The pre-existing failures are not an approved deviation. No operator order naming them is banked on the record branch. The next doer run and pulse-audit re-dispatch stay stopped; pull request #23 stays held.

## Checks

- Identifier scan at the tip, counting git grep content lines plus git ls-files path lines: hostname=0, tailnet=3, operator=15, guest=2, personal-domain=6, personal-email=0; new-ruling diff count=0. These are pre-existing tree hits and branch items.
- Repository line-wrap detector: new ruling rc=0; deliberate bad case rc=1. Git diff check rc=0. Fresh archive verification and worktree cleanliness are required after the commit and both remote readbacks.
