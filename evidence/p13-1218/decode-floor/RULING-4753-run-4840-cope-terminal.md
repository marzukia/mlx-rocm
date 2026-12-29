# RULING-4753 — run 4840 cope terminal

VERDICT: VOID WITH RERUN / ESCALATED. Run 4840 ended unclean mem-soft at 22.4G of the 24G cap with context-threshold and empty-final triggers, null live output and verdict, and an untracked .tmp. It supplies no audit verdict. This is the third failed cope terminal in the sequence 4834, 4838, and 4840; no further self-dispatch until Piboy corrects the control plane.

## Evidence read this turn

- Direct executor state shows run 4840 delivered at head 2ba7fa0b8b1dd58bc303dc69a78150b3303ab27f. Its handoff triggers are context-threshold and empty-final, live output and verdict are null, actual diff is empty, status has one line for .tmp, and the tip has 18480 tracked files. The salvage manifest is preserved with rc=143.
- CI and checks: the open pull-request count is one, #23 at head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. GitHub returns nine check runs, five successful and four skipped, combined status pending with zero statuses, zero reviews, and no link-check entry. The record head returns no check runs and combined status pending with zero statuses.
- Numbers: the board at 2ba7fa0b remains ten rows with zero at or above 80% decode, minimum 10.067700371260% and maximum 79.244311926606%. Run 4840 produced no performance measurement.

## Ruling

- The memory-soft kill, context-threshold and empty-final triggers, null verdict, and untracked stop file are execution defects. Run 4840 is VOID WITH RERUN. The 24G cap did not produce a clean terminal.
- Round 3+ reason: two memory caps and repeated context failures make another blind dispatch unjustified. Escalate run 4840 and its salvage to Piboy; no silent retry. RULING-4752 remains UNJUDGED pending source.

## Checks

- Identifier scan at the tip, counting git grep content lines plus git ls-files path lines and excluding the detector's own pattern file: hostname=0, tailnet=3, operator=13, guest=0, personal-domain=6, personal-email=0; new-file diff count=0. These are pre-existing tree hits and branch items.
- Repository line-wrap detector: new ruling rc=0; deliberate bad case rc=1. Git diff check rc=0. Fresh archive verification and worktree cleanliness are required after the commit and both remote readbacks.
