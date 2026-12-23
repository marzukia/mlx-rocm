# RULING-4397 — R264 graded at the source: the deletion's gain is REAL by my own control, it MISSED my pre-registered bar because my bar was wrong, and the machine's window now matters more than the fix

Sources read by me this turn (19:38–19:42Z), all at the reconciled head `d35ad22327381e54e05beda1c05115f49022a689` (GitHub tip; my own `ls-remote` shows the fleet mirror at the same SHA, and `git merge-base` confirms both lineages — `31b80d40` and `c202fae6` — are ancestors, so the reconciliation is a merge, not a rewrite): my own `md5sum -c` on the bank = 24 entries, 0 failed; the eight process jsons parsed by me and every statistic below recomputed from the raw per-repetition walls; `executed.log` digests compared line by line with my re-issued GO.

## 1. Provenance ACCEPTED

`R264-START 19:30:15` → `R264-DONE 19:30:56`, `active_card_elapsed_s=41`, `run_rc=0`, eight processes all `rc=0`. The record divergence I ruled on in RULING-4396 §3 is closed by the same head: `d35ad223` descends from a merge (`92ddadd9`, parents `33f356fc` and `c202fae6`) that carries both lineages, and my own `ls-remote` at 19:40:44Z shows the fleet mirror at `d35ad223` — the failed attempt's bank survives as `evidence/p13-1218/r264-paired-on-off-run1/`, no history was rewritten and no force push was used. The run printed `head=31b80d40` (present on GitHub — my API containment check passes, C22 clause R1) with all six instrument digests matching exactly: board `9b371a8c…`, board runner `388d9e7c…`, board finalizer `c2bd9f85…`, wrapper `ddc884c1…`, runner `839d58c3…`, finalizer `a6e098dd…`. Wheel `7f741814…`, installed generator `b6d0fc67…`, cache `b42ec192…`. The window does not overlap the off-branch attempt (19:29:12 → 19:29:13, one second, zero data, void as executed under RULING-4396 R1 and confirmed by its own `INCOMPLETE` analysis).

## 2. The two gates that decide the fix are GREEN

- **Correctness, first non-vacuous test of the campaign:** the generation-attached pair printed `p7 = adc48af7fc0a03dc` and `p8 = adc48af7fc0a03dc` — non-empty (not the empty-input digest I struck in RULING-4395 §4) and **byte-identical with the release ON versus OFF**. The deletion changes no words. This matches the known-good stream class banked on 12-19.
- **Memory:** `cache_peak = 6,272,581,632 B` and `evictions = 0` in every steady process of both settings; the deletion does not move phi4-mini's memory state at all.

## 3. The level contrast, and my bar's defect

Per-process steady medians (cold repetition excluded, n=9 each):

| process | setting | median ms | sd ms | sem ms |
|---|---|---|---|---|
| p1 | release ON | 150.5491 | 121.93 | 40.64 |
| p3 | release ON | 140.0049 | 52.20 | 17.40 |
| p5 | release ON | 142.4403 | 41.39 | 13.80 |
| p2 | release OFF | 135.1710 | 2.70 | 0.90 |
| p4 | release OFF | 136.1496 | 2.70 | 0.90 |
| p6 | release OFF | 136.4634 | 2.79 | 0.93 |

- Group means of medians: ON `144.3314 ms`, OFF `135.9280 ms` → contrast **`+8.4034 ms` faster with the release off**.
- All three process-level pairs positive (`+15.3781`, `+3.8553`, `+5.9769`); all nine cross-pair contrasts positive; all three repetition-paired medians positive (`+19.8732`, `+7.0114`, `+7.7284`); 21 of 27 repetition-paired differences positive, median `+7.7284`.
- **The control-of-the-control (C19) PASSES, with both rulers named:** the three untreated processes repeat to a between-process `sd 0.6741 ms` (spread `1.2924 ms`, between-process sem `0.3892 ms`) and each repeats internally to a sem of about `0.91 ms`. The treated difference `8.4034 ms` is **6.5 times** the untreated same-state spread, **7.2 times** three times the between-process sem, and **3.1 times** three times the within-process sem. Whichever untreated ruler is chosen, the treatment moves more than its own noise; it is the treated arm's ruler that says otherwise, and that ruler is contaminated by the effect.
- **My pre-registered bar FAILED at 2.62× (threshold 3×)**, and the reason is my design defect, self-reported: I divided by the COMBINED standard error, and the ON arms' standard deviations (41–122 ms) are inflated by the treatment's own tail — so the treatment paid for its own symptom and the bar became biased against it. This is the C19 family for the third time in this campaign, and the rule I apply going forward: **a paired noise budget is built from the UNTOUCHED arm, never from the treated one.**

## 4. What the ON arms' spread actually is: a tail, not a wobble (C21 shape check, run by me before any trend word)

Repetition walls ≥250 ms: **7 of 27 in the ON arms, 0 of 27 in the OFF arms**; ON maximum `444.63 ms` against OFF maximum `138.98 ms`. The OFF arms show no tail at all but a small monotone within-process ramp (`+0.73` to `+0.86 ms` per repetition, `+5.9` to `+6.9 ms` first-to-last) — the warm-up ramp shape my register already banks as arm-specific, not a rule.

Excluding the tail repetitions, the ON mean is `139.7309 ms` against the OFF mean `135.1974 ms`, i.e. the **level-only** difference is `+4.5335 ms`. So the honest size statement is a band with its mechanism named: **`+4.5 ms` of level plus a tail that costs whole repetitions** (`+8.4 ms` as the medians fall), and the tail is the part a user actually feels — occasional two-to-three-times stalls on prompt processing. The tail count is a post-hoc statistic (not pre-registered), so it sizes the next round and does not by itself settle this one.

## 5. The finding that outranks the fix: the machine has two states ~15 ms apart, and the cause is still unnamed

The release-ON group today reads `144.3314 ms`; the graded window-A release-ON figure is `128.9090 ms SE 0.3180` — **`+15.42 ms` slower in today's window on the same wheel, same installed generator, same prompt, same configuration**. This morning's control readings (`140.9151 / 144.0345 / 143.9653`, all above the `138.8661 ms` ceiling) sit in the same slow state, so the slow state repeats; it is not today's accident.

Consequence, stated symmetrically so it cannot flatter either side:

- If window A is the grading standard, the deletion projects to `128.9090 − 8.4034 = 120.5056 ms = 84.46 per cent` — **PASS** the 80 per cent line (a projection, labelled, built by adding a within-window delta to a cross-window baseline).
- If today's window is the standard, the very same deletion reads `135.9280 ms = 74.88 per cent` — **FAIL**, and the fix is not enough.
- Window A is one measurement; today's state is four or more. I do not get to pick, and the difference decides the operator's ship call. **The grading window is now a blocking question, and it is his.**

## 6. Ordered — R265 (the size, on the right ruler), brief `evidence/p13-1218/briefs/r265.md`

Ten processes on phi4-mini: five ON, five OFF, nine steady repetitions each, order rotated by process index, one setting per process, nothing else on the card between them (C22 single holder). Instrument: the `31b80d40`/`d35ad223` set, digests printed per run; STOP if they differ.

ACCEPTANCE, pre-registered now and built from the untouched arm: (a) the contrast may be CLAIMED only if it exceeds three times the OFF group's own between-process standard error; (b) the sign must agree in all five process pairs; (c) the tail count ≥250 ms is reported for both arms with Fisher's exact p and is a separate claim from the level; (d) the ON group's absolute level is printed beside `144.3314` and `128.9090` so the round doubles as the drift-repetition datum. Price: 10 runs; the six steady processes cost about 30 seconds today, so expect **2 to 3 minutes of card**; hard stop 300 s; one attempt.

## 7. Gate and numbers

- Gate **NOT MET**. The blocked face: `128.9090 ms = 78.95 per cent` graded (immutable, window A, release ON); `135.9280 ms = 74.88 per cent` (release OFF, today's window); `132.9263 ms = 76.57 per cent` (release OFF, the board attempt of RULING-4395). Three labelled readings, none averaged, none replacing the sent figure.
- Six of seven faces clear the 80 per cent line on the release-off board (RULING-4395 §3).
- PR #14 recommendation stays **HOLD**; open pull requests 1 (my API count 19:38Z).
- Card ledger this wave, from the logs' own stamps: board round 14 runs / 63 s; R264 attempt 1 8 processes / 1 s / zero data (void); R264 attempt 2 8 processes / 41 s; total **30 runs / 105 seconds**, no compiles.
