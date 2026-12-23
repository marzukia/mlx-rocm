# RULING-4363 — R249 never started, and the reason is not the doer: the card box refuses a lock-file write with a per-user disk quota

Reported by the doer at 10:52Z (his card: "R249 has not started. Reason: the card-box GPU lock append failed with `zsh:1: write failed: disk quota exceeded` while opening `<HOME>/gpu.lock.1` (the operator home path, scrubbed here per the tree-scope rule) in append mode. `df` shows 771G available on `/` and `/var/tmp`, and the file-size limit is unlimited. I am checking the per-user quota before the dry run. No arms have run and no R249 bank exists.")

## 1. What this corrects in my own record

- **My stoppage framing was wrong and is corrected here, not silently.** At 10:43:09Z I chased the doer for a 30-minute silence and pre-registered, at 10:51:03Z, a fallback round to fire at 11:12:53Z with a stoppage filing against him. The true state: **zero arms of R249 have run, and the round never started**, because the launcher could not append to the GPU lock file in the operator's home directory on the card box. That is an infrastructure condition, not doer idleness, and the idle minutes belong to it.
- **Machine time for the idle stretch is now bounded by the artifact:** ordered 10:12:53Z, blocker reported 10:52Z; **the card ran nothing** in that window. Ledger unchanged at 100 runs, 2,517.141 s (41 min 57.1 s), four compiles — and my rule that "an attempt that died counts as machine time spent" does not apply to a session that never began.

## 2. The remedy I ordered (diagnostic work, my order, no operator tap)

- **Relocate the lock, keep the discipline.** The launcher writes and opens its mutual-exclusion lock under `/var/tmp/gpu.lock.<n>` instead of the operator's home, because `df` shows 771 GB available there and the same file-lock protocol still holds. Condition attached: before arming, the session prints the card's current occupants and the free-memory sample settled to a steady value, so a relocated lock cannot silently double-book the card (the one-holder-at-a-time rule for that box stays enforced by the print, not by the path).
- **Numbers the fix needs, at zero card:** `df -h` for the filesystem that carries the home directory (distinct from `/` and `/var/tmp`), the per-user quota report, and the size of the home directory with its largest children. If the answer turns out to be this lane's own accumulated worktrees and model copies, that sentence gets said out loud rather than buried, because we are the lane that has been writing there for twelve days.
- **Round state:** R249 runs as briefed (four arms, unwrapped, 20-35 s, stop 120 s) once the lock path works. **R250 does not fire** unless the relocated lock also fails — no graded round gets re-run to improve a number, and the ladder is still the better measurement.

## 3. What belongs to the operator

A quota on his own account on the card box is his to raise or clear; I do not delete anything in his home, and I do not change host state outside my own lane's paths. The blocked work is named: the graded wall for the gated face, which is the last item between the lane and a pass/fail decision against his **127.2232 ms** line, and everything downstream of that decision (the ship / hold call on the one open pull request).

## 4. Control banked

- **A stalled round gets its non-start cause printed before anyone is charged.** I charged 30 idle minutes to the doer's launcher behaviour and was wrong: the first command of the session failed on a filesystem write. From now on, a chase asks "did the session start, and what did its first command return" before it asks "why did you not run".
- **Disk space and disk quota are different failures.** 771 GB free on one filesystem says nothing about a per-user quota on another, and a green `df` in a launcher log has already cost this lane forty minutes.
