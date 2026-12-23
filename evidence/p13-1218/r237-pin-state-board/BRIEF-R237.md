# ORDER R237 - graded-region number for the accuracy option (pin off), paired, on two faces

SOURCE=RULING 4348. The accuracy trade (pin off, 2.31-2.78 ms gain, mean score drift 0.4614 bfloat16 steps, worst 6.0830, words unchanged) is banked only on the harness-population ruler, and it is one of the operator's open decisions. This order prices it where the gate is graded. Our side only, no reference number touched, no permission needed.

PRECONDITION - PROVE THE SWITCH EXISTS BEFORE ANY ARM RUNS (this is the flag-absent null control, third lesson from this lane): read the engine source at file:line and name the exact environment switch or configuration that disables the pin, quote the line, and have the binary print its EFFECTIVE pin state in every arm's log. If the switch is not present in wheel 2c9dfd4e as configured, or if the only route is a rebuild, STOP AND REPORT - do not build, do not guess an environment variable name, and do not run an arm whose state the binary cannot print.

VEHICLE: candidate wheel 2c9dfd4e5611b5defd39e3d745d4c95d only (the pin-off state is a configuration of the same build, so one wheel). NO REBUILD. Prefill only, instrument OFF, decode FROZEN.

DESIGN - arms per face, one process per arm, 21 steady repetitions each (22 with the cold repetition excluded), on two faces: phi4-mini and llama31-8b.
1. WARM-UP arm on phi4-mini, 3 repetitions, DISCARDED from every statistic but printed and stamped as discarded.
2. Per face, two arms: pin-ON (the configured default) and pin-OFF, alternating which runs first per face so the position term is measured and not assumed.
3. CLOSING arm: repeat the pin-ON configuration on phi4-mini, printed separately and never averaged with its twin.
Six arms total counting the warm-up.

MANDATORY RECORD, per arm: the binary's own printed effective pin state, wheel md5, source head, prompt sha, token count actually processed, start and end stamps, EVERY per-repetition wall, median, spread, median absolute deviation, identity verdict with the logits digest (the pin-off arms will legitimately differ from the banked digest - print it and flag it, do not re-pin and do not call it a failure), cache peak, effective cap, evictions, resident entries and active bytes. Per session: START, DONE, executed arm order. One result file per arm with its own digest, plus MANIFEST and MD5SUMS.

GUARDS: 90 s per arm, session abort at the first failed arm, device-scoped occupant check (other-card processes reported, never a stop cause), post-fault device snapshot plus the arm's last three walls, and a no-work dry run printing every resolved command line with the pin state each arm will report before the session starts.

COMPARE AND PRINT WITHOUT JUDGING, per face: pin-on median, pin-off median, delta in milliseconds and per cent, both spreads, and for the two phi4 pin-on arms their agreement percentage. Also print each arm's ratio against the 12-22 banked wall for that face (evidence/p13-1218/r231-board/banked-board.json). NO anchor percentage and NO percentage against the 80 per cent line in your terminal. Denominator label: GRADED_BOARD_PREFILL_PAIRED_PINSTATE.

PRICE: five measured arms at the 21-repetition unit rate (about 9-12 s each) = expected 60-90 s of card, plus the dry run and the source read. HARD STOP 4 minutes. ONE correction round, then stop and report. Print actual elapsed per arm and per attempt; count a failed attempt as machine time spent.

READS I WILL RULE, pre-registered: (a) both pin-on arms agree within 3 per cent AND pin-off is faster by at least 2 ms on phi4-mini - the accuracy option has a graded-region price, and I put it to the operator beside his accuracy decision as an additional saving on the gated face; (b) pin-off faster but under 2 ms on phi4-mini - real but small, reported as a stack value only, with the score drift restated; (c) pin-off not faster, or slower - the harness-population gain did not transfer, and I tell the operator his accuracy option buys nothing on the graded ruler, which changes my recommendation; (d) the two pin-on arms disagree by more than 3 per cent - ruler unstable, board sentences freeze again and the campaign narrows; (e) the switch cannot be proven present at source - zero card spent, report only.

NOTHING ELSE RUNS WHILE THIS RUNS: no reference-side run (that stays the operator's pending call), no instrument repair, no decode leg, no new candidate, no pull-request movement. PR #14 stays OPEN at ff7bb258 until I rule.
