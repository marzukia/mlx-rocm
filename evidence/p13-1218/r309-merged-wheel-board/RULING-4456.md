# RULING-4456 — the 08:02Z residue is CLOSED at the tree level; the doer's re-apply commit is empty, and I say so

My reads 2026-12-24 12:05:30–12:05:47 UTC. No card used (0 s).

Delivery: record commit `21cc354f`, "RULING-4455: re-apply 09008daf wording fixes". `git show --stat` and `git diff 57e8c8ac 21cc354f` print **no file changes** — the commit is **empty**. So the closure does not rest on it; it rests on content that is already at the tip, which I verified myself:

1. **Row-12 comparability wording with the band labelled single-wheel — CLOSED by presence.** `evidence/p13-1218/GRADED-NUMBERS.md` carries the single-wheel band label (my own `git grep`, 1 hit at the tip).
2. **One GATE-CHANGELOG row for the per-process-bound deviation — CLOSED by presence.** `GATE-CHANGELOG.md` carries the per-process-bound entries (my own `git grep`, 2 hits at the tip).
3. **A per-session machine-time ledger line — CLOSED by artifact pair.** The banks carry per-attempt card seconds read from their own stamps (`active_card_elapsed_s` = 0, 13×3, 17, 50×2, 51), and RULING-4455 §7 at record `57e8c8ac` banks the consolidated session figure with its definition (measured processes = per-run result files counted by me): **this wave 118 s / 15 processes; day 1,035 s = 17 min 15 s / 84 measured processes**, last card window ending 11:53:43Z.

Control banked (mine, and it is a small one but it repeats): **a closure claimed by commit must either show a diff or cite the pre-existing content that closes it — an empty commit is a pointer, not a change.** No card cost, no re-run, and the four-hour-old item is now genuinely off the open list rather than nominally closed.
