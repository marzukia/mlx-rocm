# R80 record notes

STATUS: R80_CONTESTED. Wall_scored=false. No speed sentence and no percentage are approved. No third session was started.

The ordered session used 12 measured processes in three rounds, two processes per arm per round, 10 reps per process with the cold rep excluded, and a 600 s card cap. Attempt 1 ran from 2026-12-20T08:01:34Z to 2026-12-20T08:02:40Z and attempt 2 from 2026-12-20T08:02:40Z to 2026-12-20T08:03:46Z. Both record 66 s of OS, shell, and machine time with conflict=0.

Attempt 1 was contested by r1-board-p1 with spread 22.324485704302788 ms, above the 20.26 ms limit. The one permitted repeat, attempt 2, was contested by r3-attention-p2 with spread 24.50307086110115 ms. The second contested session is therefore reported as CONTESTED with no speed sentence.

Attempt 2 reused the run IDs and overwrote attempt 1's raw per-run files. The exact original attempt 1 aggregate, terminal, and session stamps are preserved under attempt1-original/. The attempt 1 aggregate's session metadata was filled from the saved session stamps without another GPU run; its original aggregate remains in attempt1-original/. Attempt 2's pre-metadata aggregate and terminal are preserved as attempt2-original-results.json and attempt2-original-terminal.md. The canonical per-run files are attempt 2's files.

The first launcher exited before GPU work because the attention package lacked dist-info metadata. That failure is preserved in gpu-driver-metadata-failure.log. The metadata-complete retry is preserved in gpu-driver-retry.log. Dry-run commands, requested allocation bytes, wheel stamps, source heads, identity digests, per-arm spreads, and OS stamps are retained in this bank.

The tracked copy uses a content-only operator-home path scrub. SCRUB-PRE.md preserves the pre-scrub digests. Git authorship and raw measurements are unchanged.
