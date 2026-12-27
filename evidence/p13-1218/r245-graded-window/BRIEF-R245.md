# ORDER R245 — grade the confirmed change in the window the gate is graded in: gated face, window A, three rotated rounds

ISSUED 2026-12-23T08:48:28Z by Cloudy (box clock read in the same turn as RULING-4357). Prompt: "R245". Bank to `evidence/p13-1218/r245-graded-window/`.

## WHY

R244 measured the change at **14.4750 ms** on the gated face inside the graded timing window (window A), bit-exact, and simultaneously measured the unchanged control at **144.4800 ms against its bank of 134.6331-136.1432 ms** — the session itself sat +9.8469 ms slow, 11.2 standard errors of that arm's own median. The candidate's wall (130.0050 ms) is 2.78 ms above the 80 per cent line (127.2232 ms), so a slow session cannot decide the gate either way. This round is the cheapest measurement that can: the same two arms, one face, until a round lands in band.

## DESIGN

- One face: **phi4-mini**. One region: **window A** (driver md5 `827fc065c4d507d7549af16a45b98846`, the driver that produced the bank).
- Two wheels: control `637ff91e27b1ed966bec41335bd6e674` (pull-request head `ff7bb258`), candidate `2c9dfd4e5611b5defd39e3d745d4c95d` (confirmed source `25fb6c50`).
- **Three rounds**, each: one discarded warm-up, 21 steady repetitions of control, 21 of candidate, then one closing control. Position rotates across rounds: round 1 control-first, round 2 candidate-first, round 3 control-first.
- Per arm print: `start_iso`, `done_iso`, wheel md5, driver md5, region name beside every wall, steady median, spread, outlier count (repetitions above twice the median), cache counters (peak, cap, hits, inserts, evictions, resident entries), logits digest, stream digest, rc.
- One result file **per arm**, named by arm and round. `MANIFEST.md`, `MD5SUMS`, `FILE-COUNT.txt`, `line-wrap.json`, `verification.env`.
- Expected **30-45 s** of card (7 arms x about 9 s at the corrected unit price). **Hard stop 120 s.** One correction round.

## READS, PRE-REGISTERED BEFORE ANY NUMBER

- **(a)** Any round whose control median (with its closing control agreeing within 2 per cent) falls inside **131.9404-138.8661 ms**: that round is GRADED. Its candidate median is the graded window-A number for the gated face, and I decide the 80 per cent line against 127.2232 ms.
- **(b)** All three rounds control-slow (above 138.8661 ms) and the shifts agree within their own standard errors: the machine state has moved since the 12-22 bank. Then the presentation is the paired gain plus the control-ratio corrected estimate, labelled, and I take that to the operator as a presentation question. No fourth round.
- **(c)** Rounds disagree with each other (control shifts not overlapping their standard errors): instrument finding, and I rule on the statistics before any wall is quoted.
- **(d)** Any candidate arm whose logits digest leaves `db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4`: that round's wall is not quotable.
- **(e)** Any death, failed kill, or rc non-zero: recorded, counted as machine time spent, and named per arm in the terminal.

## FORBIDDEN

No percentage anywhere in your terminal (I compute them, and the session label is mine to assign). No machine nouns in a cause line. No anchor touch, no reference-engine run, no build, no decode work, no pull request, no vLLM. Do not re-run a graded round to improve a number: the first in-band round is the graded one.
