# Chart provenance — the image the operator attached at 21:15:01Z on 2026-12-23

Banked under C27 (bank the artifact you send). The image is the operator's own attachment (message 1585405396670222539, size 520448 bytes on disk), copied here byte for byte: `charts/board-1223j.png`, md5 5fcdf63e6635f19f3d1de9fef62ba4b1.

**Identification, corrected by audit 4334 at 22:16Z: I cannot prove this image is the 21:13Z send.** Its footer set matches neither the generator state before the operator's order nor the state after it, so the earlier title line ("the figure sent at 21:13Z") was an unsupported identification and is replaced by what is provable — this is the file he attached himself at 21:15:01Z, in the message asking why mistral downgraded. Two other corrections the same audit forced, banked here so they cannot drift: a locked row did move between two banked cuts (the blocked face prints 78.3 per cent, 130.005 ms, on one chart and 79.0 per cent, 128.909 ms, on this one), and the uncorrected cross-build figures (the 140.915 / 128.725 / 122.4 projection block) are printed in this image's own footer, not merely in my message text. And the one thing that may dissolve the original complaint: in this image mistral's prefill row is 104.6 per cent and green; the only mistral figure under 80 anywhere in it is its frozen decode row at 78.7 per cent.

Rows as displayed, each with its own ruler. All prefill rows come from the shipping build, library digest 2c9dfd4e5611b5defd39e3d745d4c95d.

- gemma-4-e4b, 152.2 per cent, 5946.09 tok/s — source: the 08:16 board, candidate arm, window A; median 165.150618 ms on 982 tokens.
- llama31-8b, 155.5 per cent, 4479.14 tok/s — same board, same arm and window.
- nemotron-e4b, 131.2 per cent, 5946.95 tok/s — same board; median 165.126793 ms on 982 tokens.
- qwen35-4b, 102.7 per cent, 4076.50 tok/s — same board. This face carries a score warning: its logits digest differs from the banked one, and that board made no wall quote from it.
- llama32-3b, 108.9 per cent, 9203.36 tok/s — same board.
- mistral-7b, 104.6 per cent, 4389.89 tok/s — same board.
- phi4-mini, 79.0 per cent, 7586.70 tok/s — source: a different session at 11:41Z, the graded window, median 128.90901393257082 ms with standard error 0.31804755800480633 ms.

## What must be said about this ruler, and was not said on the figure

- The seven rows are not one measurement session: six from the 08:16 board, the blocked one from 11:41. Same build, different sessions.
- The 08:16 board's own record prints a control-band failure on three faces (the blocked face, mistral and llama31 had their paired controls outside the allowed band) and refuses cross-window verdicts in its own text. The rows are quotable as that session's medians; they are not band-cleared.
- The blocked row's own bank prints "final decision: unresolved", controls out of band, and a within-arm range of 24.782846914604306 ms. The value is a real central estimate with a small standard error; the scatter of that instrument is larger than every term argued tonight.
- Two "locked" values for the blocked face exist in the record: 78.3 per cent (the 08:16 reading, 130.005 ms) and 79.0 per cent (the 11:41 graded reading). The chart footer names both.
- Decode column: the frozen 12-19 battery, unchanged by operator order; not this lane's current fight.

## Machine time behind the locked rows, from the bank's own stamps

The 08:16 board: 30 arms, start 2026-12-23T08:16:21Z, done 08:20:50Z, 269.363950 s (4 min 29 s). The 11:41 graded repeats: separate session, stamps in that bank.
