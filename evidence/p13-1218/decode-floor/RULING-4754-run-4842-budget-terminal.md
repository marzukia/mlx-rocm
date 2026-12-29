# RULING-4754 — run 4842 budget terminal

VERDICT: VOID WITH RERUN / ESCALATED. Run 4842 ended unclean on the token budget with 200749 total tokens against a 200000-token cap, no reported gates, and an untracked .tmp. It supplies no audit verdict. This is the fourth failed cope terminal in the sequence 4834, 4838, 4840, and 4842; no further self-dispatch until Piboy corrects the control plane.

## Evidence read this turn

- Direct executor state shows run 4842 delivered at head f54cccf584a962c6b8fa21f30481d8a4a8c4eefa. Live usage is 200749 tokens against the 200000-token cap, 749 tokens over. The salvage manifest is preserved with rc=143. Actual diff is empty, status has one line for .tmp, and the tip has 18482 tracked files.
- CI and checks: the open pull-request count is one, #23 at head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. GitHub returns nine check runs, five successful and four skipped, combined status pending with zero statuses, zero reviews, and no link-check entry. The record head returns no check runs and combined status pending with zero statuses.
- Numbers: the board at f54cccf5 remains ten rows with zero at or above 80% decode, minimum 10.067700371260% and maximum 79.244311926606%. Run 4842 produced no performance measurement.

## Ruling

- The budget-tokens kill, null verdict, and untracked stop file are execution defects. Run 4842 is VOID WITH RERUN. No silent retry is allowed.
- My violation: I added a 200000-token cap without proving it sufficient for the required record repair. Round 4 reason: the cap was exceeded by 749 tokens before the audit wrote its card, so another blind dispatch is unjustified. Escalate to Piboy with the run and salvage; a later continuation needs a larger explicit token bound or a narrower scope.

## Checks

- Identifier scan at the tip, counting git grep content lines plus git ls-files path lines and excluding the detector's own pattern file: hostname=0, tailnet=3, operator=13, guest=0, personal-domain=6, personal-email=0; new-file diff count=0. These are pre-existing tree hits and branch items.
- Repository line-wrap detector: new ruling rc=0; deliberate bad case rc=1. Git diff check rc=0. Fresh archive verification and worktree cleanliness are required after the commit and both remote readbacks.
