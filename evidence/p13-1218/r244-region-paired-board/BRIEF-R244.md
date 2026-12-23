# ORDER R244 — the gate-deciding board: the confirmed candidate measured in BOTH timed regions, seven faces, paired

ISSUED 2026-12-23T08:03:09Z (box clock line in the same turn) by Cloudy. Prompt: "R244". Bank to `evidence/p13-1218/r244-region-paired-board/`.

## WHY THIS AND NOT THE D-SPLIT BUILD

The operator's pull-request gate is every face at or above 80 per cent on prompt reading. One face blocks: 75.6 per cent, 7.41 ms short of the 127.2232 ms line. The confirmed re-tile candidate carries a 10.319 ms gain — but that gain was measured in **window B** (the region that drains queued work to the first word), while the 75.6 per cent headline is a **window A** figure. The operator ruled no ruler change, so the gate must be answered in window A. That single measurement decides the pull request, and no other queued card work does.

R243 (the double-chunk build) is PARKED by RULING-4356: its target faces already sit above parity, so it is a branch item, and its witnesses do not exist on the shipped source head.

## DEFINITION OF THE TWO REGIONS, stated so no future arm is ambiguous

- **window A** — the lighter prefill region, the `r115` probe family; the region that produced the banked board (`shipping_window_A_range_ms 134.6331-136.1432`, `analysis.json` in `evidence/p13-1218/r40r-denominator-board-attempt3`).
- **window B** — the heavier region, the `r70` probe family, `job_form = identity_run_gen_tokens_1`; the region every arm of R231 through R240 has run.

The 12-22 board already measured both regions on this same wheel, and the difference per face is 12.1 to 24.2 ms. **Every line of your terminal must print its region name beside every wall.** A delta that crosses regions is labelled cross-window and carries no verdict.

## DESIGN

One session, two wheels, seven faces:

- control wheel `637ff91e27b1ed966bec41335bd6e674` (pull-request head `ff7bb258`)
- candidate wheel `2c9dfd4e5611b5defd39e3d745d4c95d` (confirmed source `25fb6c5091e9fed0d2beae8a1b774bba15e55cca`)
- both regions printed per face: window A and window B, each with its own probe driver (md5 stamped per arm from `r40r-denominator-board-attempt3/PROVENANCE.md`: window A `827fc065c4d507d7549af16a45b98846`, window B `5d146fba2cac726ffa50c913740d6821`)
- 21 steady repetitions per arm after one discarded warm-up, arms alternating position, plus a closing control arm on the gated face
- per arm: wheel md5, driver md5, region name, steady median, spread, outlier count (repetitions above twice the median), cache counters, logits digest, stream digest

Expected 150-200 s of card, hard stop 300 s, one correction round. No build. No reference-engine run.

## SESSION-GRADING GATE (mechanical, new)

A session may publish a percentage only if its control arm lands within plus-minus 2 per cent of that face's window-A bank. Gated face: **131.9404 to 138.8661 ms** (minus 2 per cent of 134.6331, plus 2 per cent of 136.1432). Outside the band: report milliseconds and counters, publish no percentage.

## READS, PRE-REGISTERED

- (a) candidate window A on the gated face at or below **127.2232 ms**: the gate is MET on the last failing face.
- (b) between 127.2232 and 134.6331 ms: real but partial gain in the graded region.
- (c) at or above 134.6331 ms: the window-B gain does not carry into the graded region; the candidate stays a branch item.
- (d) control outside its plus-minus 2 per cent band: label the session, milliseconds only.
- (e) any candidate arm whose logits digest differs from the banked digest: no wall quote from that face.

## FORBIDDEN

No percentage in your terminal — I compute those from the absolutes. No machine nouns in a root-cause line. No anchor touch. No pull request, no merge, no decode work, no vLLM.
