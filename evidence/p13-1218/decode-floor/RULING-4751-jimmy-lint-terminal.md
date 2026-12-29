# RULING-4751 — Jimmy lint terminal at 45679c74

VERDICT: VOID WITH RERUN. Jimmy's lint repair passes ruff check and ruff format --check, and the worktree is clean at 45679c74, but the terminal is not clean: the card reports CPU quantized failures on GPU-only cases and GPU quantized terminated on pause. The pause was later ruled Piboy-only, so the early stop left tests unrun. Pull request #23 remains OPEN/BLOCKED at 1aea7c32 and is not merge-ready.

## Evidence read this turn

- Hosted GitHub and the bare mirror both resolve candidate/r242-repeat-control to 45679c74ed44fec6105538783e233f501312cf84. Jimmy's worktree is clean at that head. The interval from c81e8c6f contains two commits, ce3ba414 Fix lint and format gates and 45679c74 Define backend test skip helper, with 1133 files changed.
- The second commit adds _get_backend_skip_tests returning an empty set and removes two noqa F821 comments in python/tests/mlx_tests.py. This is a semantic test-harness change, not only formatting.
- Jimmy's terminal card reports ruff check and ruff format --check pass; board manifest, changed-markdown line wrap, deliberate bad case, and diff check pass; CPU upsample/autograd tests pass; CPU quantized fails GPU-only cases; GPU quantized was terminated on pause. No test logs were visible to this credential.
- CI and checks: the open pull-request count is one, #23 at head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. GitHub returns nine check runs, five successful and four skipped, combined status pending with zero statuses, zero reviews, and no link-check entry. The record head returns no check runs and combined status pending with zero statuses.
- Numbers: a fresh git-archive extraction of 45679c74 passes scripts/board_manifest_check.py with rc=0 and 10/10 rows. Independent recomputation gives ten rows, zero at or above 80% decode, minimum 10.067700371260% and maximum 79.244311926606%. No new decode measurement was produced.

## Ruling

- The lint gates pass, but the terminal is VOID WITH RERUN because the card reports failed and unrun tests and the test helper changed semantics. The commit remains banked as a branch item; it is not a merge-ready result.
- Pull request #23 remains OPEN/BLOCKED and not merge-ready. The decode board remains 0/10; the operator's 80% decode order remains open.

## Checks

- Identifier scan at the tip, counting git grep content lines plus git ls-files path lines and excluding the detector's own pattern file: hostname=0, tailnet=3, operator=13, guest=0, personal-domain=6, personal-email=0; Jimmy interval diff count=0 and new-file diff count=0. These are pre-existing tree hits and branch items.
- Repository line-wrap detector: new ruling rc=0; deliberate bad case rc=1. Git diff check rc=0. Fresh archive verification and worktree cleanliness are required after the commit and both remote readbacks.
