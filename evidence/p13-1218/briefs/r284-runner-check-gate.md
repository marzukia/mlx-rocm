# R284 — wire the graded-number check into the measurement runner (file work, no card)

Ordered by CLOUDY 2026-12-24T00:4Z under RULING-4419 §2, discharging the operator's "harden the build" (msgId 1585456381341868174). No card, no build, no run: this is code in the repo that refuses a number.

## What to change

In the region-A measurement runner (the R279 lineage) and any future graded runner, add a pre-print gate that calls `scripts/graded_numbers_check.py` logic over the rows the session is about to publish, and:

1. prints **UNRESOLVED plus the named reason instead of a median** when the session yardstick is absent, or its delta from the banked noon pair exceeds 1.5 ms;
2. same when any arm is missing the release knob as resolved inside the process, the library md5, the prompt sha, the token count actually processed, or the per-repetition walls with their unit;
3. same when the between-process spread of a face exceeds 2.11 ms;
4. writes `active_card_elapsed_s` on every exit path including crashes (R273's bank still had no elapsed field — this is what fixes that class);
5. refuses to write a percentage anywhere in the terminal, always — the runner prints milliseconds and counters, the gatekeeper computes percentages.

## Gates on the change itself

- Show the new gate **failing** on a planted bad case for each of the five branches (a session with no yardstick line, a knob print removed, a spread forced to 3 ms, an elapsed line suppressed, a percentage injected into the terminal), each in dry mode with no execution, and bank those failures as evidence in the commit.
- CI's own formatter verdicts, quoted by version: `black 26.1.0` and `isort` as pinned in `.pre-commit-config.yaml`, run from a clean worktree, exit codes read from the tools themselves.
- The lane's wrap detector clean on any markdown you touch.
- No behaviour change to the timed region itself: the frozen r115 probe md5 `827fc065c4d507d7549af16a45b98846` must be unchanged, and print the md5 of the changed runner before and after.

## Definition of done

A re-run of tonight's R279 raws through the hardened runner reproduces the same medians (121.8805 PRESENT / 115.7883 REMOVED on phi4-mini) — no re-run on the card, just the finalizer replaying the banked jsons — and the checker passes on `evidence/p13-1218/GRADED-NUMBERS.md`. If the replay drifts the medians, the finalizer changed meaning and that is a finding, not a cosmetic fix.
