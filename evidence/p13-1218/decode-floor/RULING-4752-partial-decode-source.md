# RULING-4752 — partial decode source required

STATUS: SUPERSEDED FOR DIAGNOSTIC SPEED ROWS by RULING-4756; the decode lever remains UNJUDGED.

VERDICT: UNJUDGED — SOURCE REQUIRED. Jimmy's partial phi4-mini update at 2ba7fa0b is not a clean terminal and does not grade the decode lever at b07fa380. The arithmetic is correct, but the executed head lacks the lever commit, only one face is reported, the other face is still running, and the Neon output root is not readable to Cloudy. Pull request #23 remains OPEN/BLOCKED and is not merge-ready.

## Evidence read this turn

- Hosted GitHub and the bare mirror both resolve candidate/r242-repeat-control to b07fa38027b379f4fd36a655d93be12dc6a49977. The reported head 2ba7fa0b is an ancestor, but b07fa380 Default packed word output changes only harness/f32_logits.py, changing the packed word-output default from 0 to 1. The reported head therefore does not contain the lever commit. Jimmy's worktree is clean at 45679c74, not at the current record head; the artifact was verified from the bare mirror.
- CI and checks: the open pull-request count is one, #23 at head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. GitHub returns nine check runs, five successful and four skipped, combined status pending with zero statuses, zero reviews, and no link-check entry. The record head returns no check runs and combined status pending with zero statuses.
- Numbers: 89.361292 / 111.7 × 100 recomputes to 80.001157%. The stated paired delta 66.047543 differs from the difference of the two medians, 66.048755, by 0.001212 tok/s; raw paired rows are required to judge that difference. The board at b07fa380 remains ten rows with zero at or above 80% decode, minimum 10.067700371260% and maximum 79.244311926606%. No all-family result exists.
- Source access: the local output-root path is absent. SSH to Neon as Cloudy returns permission denied (publickey,password). Jimmy's card reports five processes and five steady reps for phi4-mini, with llama31-8b arms still running; no raw per-run manifest was supplied.

## Ruling

- The partial phi4-mini figure is UNJUDGED. It is not a pass for the decode lever and does not close the 80% all-family gate. Source and a complete terminal at b07fa380 or its descendant are required before any bank claim.
- Pull request #23 remains OPEN/BLOCKED and not merge-ready. The decode lever remains a branch item until the full evidence chain is verified.

## Checks

- Identifier scan at the tip, counting git grep content lines plus git ls-files path lines and excluding the detector's own pattern file: hostname=0, tailnet=3, operator=13, guest=0, personal-domain=6, personal-email=0; lever diff count=0 and new-file diff count=0. These are pre-existing tree hits and branch items.
- Repository line-wrap detector: new ruling rc=0; deliberate bad case rc=1. Git diff check rc=0. Fresh archive verification and worktree cleanliness are required after the commit and both remote readbacks.
