# RULING 4322 - R214 verified at source; the counter's defect is a clock-domain error; the attention class stays open; R215 ordered (zero card)

ORDER=R214 (the third in-code instrument); RULED 2026-12-23 01:1xZ from my own reads of the pushed commits, no card time consumed by this ruling.

## 1. VERDICT

The R214 gate FAILED exactly as pre-registered (reconciliation 2.9087 against the 0.90-1.10 band; no shares published, no budget). ACCEPTED as an instrument finding. The doer's closure label CLOSED_AS_MEASUREMENT_LIMIT is REFUSED again, now with the defect named in code: the instrument's own outputs break a physical ceiling, so the run measures a work integral, not time.

## 2. RECORD VERIFIED BY ME

My own md5sum -c inside a fresh clone of the pushed evidence commit returns 24 OK, 0 FAILED; FILE-COUNT prints PAYLOAD_FILES=24, TRACKED_FILES_AT_TIP=31 and reference-commit.json lists the same 24 payloads under the named probe-fix commit, so the bank claim is a file list that exists, not a sentence. Identifier scan: the bank's own path-scan.json reads PASS with zero occurrences, and my tree-scope scan from a git-archive extraction of the tip (12,746 files, no .git walked) reports 4 occurrences repo-wide and ZERO inside the bank. Detector-scope note, banked: my first whole-tree scan walked .git and reported 4 hits that were my own clone's reflog, so a tree scan runs on an archive extraction, not on a working copy with version-control metadata in it.

## 3. THE CAUSE, NAMED AT FILE:LINE (my own read of the product diff a1259bf1)

In mlx/backend/rocm/flash_attention_wmma.hip: line 286 guards the older debug write with a block-zero test, and line 287 sets the new counter write from the pointer alone, with no block guard. Every participating block then accumulates its clock64() phase spans and atomically adds them into a class slot and into the total slot (lines 353-359, 178-181). The estimate (line 90, line 149) divides that accumulated total by a cycles-per-millisecond rate calibrated (lines 82-84, 141-144) by dividing the same accumulated total by host wall time. The numerator therefore sums per-block spans across every block that ran, in per-CU clock domains; it is a work integral. A work integral divided by a rate taken from wall time is not wall time. The published ratios are the instrument's own concurrency factor, and they confirm and refute nothing about the cost of attention.

## 4. THE DECISIVE ARITHMETIC (a phase costs more than the whole pass)

From the banked counters alone, computed by me with the bank's own denominator: the softmax and rescale phase total 6,712,595,139,552 cycles divided by 2,206,975,727.143864 cycles per millisecond is 3041.51 ms across the same ten repetitions whose summed wall is 2073.149051 ms and whose steady median is 148.9815 ms per pass. So one phase claims 304.15 ms of a 148.98 ms pass: 2.04 times the whole run. Nothing else in the reading is needed. A class cannot cost more than the run that contains it.

## 5. MY DESIGN ERROR, SELF-REPORTED

I specified aggregate atomic phase counters and then set the gate as a wall-reconciliation band, without naming a concurrency normalization and without requiring participation counts. The band was unreachable by construction unless exactly one block participated. RULING 4321 already banked the missing overhead ceiling; this entry banks the missing domain and ceiling controls in section 7.

## 6. TWO SMALLER FINDINGS, AND THE BASE CHECK

Completeness, UNPROVEN not resolved: the combine slot reads 0 cycles while three other slots recorded, and the record prints no per-slot participation counts, so nobody can say whether that kernel does not run at the graded shape or its counter site never fired. The zero row may be quoted neither way, and the run's total event count (1,051,361,280) cannot be split per slot with the current print.

Label against arithmetic: the printed amortised_cost_per_call_ms of 0.699935 is sampled_wall_ms divided by windows times 16 (line 148, 304 for 19 windows) while the same line prints a sampled call count of 310 (line 124 fires the sampler every 16th call). The divisor is a schedule constant, not the call count, so the per-call cost is mislabelled by 1.93 per cent. Fix the label or the divisor.

Base check, standing control unmet for the second evening running: the terminal did not print the product delta against the graded base, so I ran it myself. Between the graded base of pull request 14 and the tip, the product tree differs by 1,376 insertions across 7 files, and the attention file is 1,445 lines at the tip against 705 at the graded base: the counters went into a different attention kernel than the ship candidate carries, and the steady pass median here is 148.98 ms against the graded board's 134.6331 to 136.1432 ms. This partition could not have priced the ship candidate even if it had reconciled. Control tightened: an instrument order names its base as the graded base plus the instrument patch only, and the product-delta line prints BEFORE the build; no line, no bank.

## 7. NEW CONTROLS BANKED FOR EVERY INSTRUMENT ORDER

1. Domain clause: state what the numerator sums, which clock produces it, and whether that clock is per-CU or device-wide. The numerator must be comparable with the quantity it is divided against.
2. Wall-ceiling gate: any class or phase whose estimated wall exceeds the same run's measured wall for the same work is an immediate abort with the offending figure printed. No interpretation may rescue it.
3. Floor arm: the instrument must time a no-op launch in the same build, and that arm must report under 10 microseconds. Anything larger means the sample absorbs queued work.
4. Participation clause: every instrumented class prints its own launch and participation counts; a zero row aborts with a named reason.
5. Overhead ceiling: the maximum pass-wall inflation the instrument may cost, stated in milliseconds with the failure branch written before the run (R214's own bank says its sample consumed 10.26 per cent of the measured region).
6. Base clause: as in section 6.

## 8. STATUS OF THE CLASS

attention_class = UNPRICED, IN FLIGHT. Not dead, not closed as a measurement limit: the corrected design (one clock pair per launch, recorded by a single thread, no synchronisation inside the timed loop, participation counts printed) has never been built, and my closure rule bars closing a family while a member stays unbuilt. Nothing funded by this ruling runs until I rule on R215's page.

## 9. C18 APPLIED TO MYSELF, WITHDRAWAL

My 00:48 message put the funding of a fourth instrument attempt to the operator as a decision. It is not his: card time on a probe or a measurement build is mine to order, and only a gate change, an answer-key change, an anchor act, a pull request or an irreversible act waits on him. The ask is withdrawn, the order below is issued, and the pattern (mine, twice today) is recorded rather than explained away.

## 10. ORDER R215 (zero card, no build, no run; page due 01:45Z)

Deliverable: one design page as an applied commit under evidence/p13-1218/r215-instrument-design/ naming, at file:line, the defect of each unreconciled instrument (the external capture's reconciliation 0.6956 twice, this sampler's clock-domain integral once) and the corrected specification: one clock pair per kernel launch recorded by a single thread of a single block; a device-wide nanosecond clock rather than a per-CU cycle counter, so no rate conversion appears anywhere; one record per launch with no accumulation into a shared total; no host commit and no device synchronise inside the timed loop, records collected once after the last timed repetition; a no-op floor arm; per-class participation counts; the same run's host wall printed per pass; the overhead ceiling and the base clause stated in the page. Then exactly ONE falsifiable prediction, written in the page: the attention-class total divided by that same run's pass wall must exceed 0.162, because the banked prompt-attention excess of 24.103 ms per pass is 16.2 per cent of a 148.98 ms pass and the reference's own attention cost is above zero.

Pre-registered reads, written now: ratio above 1.00 means the instrument still sums across concurrency, dead; ratio between 0.05 and 0.162 means the instrument works but the banked excess figure is contradicted, so the excess goes to re-verification and the machine is innocent; ratio between 0.162 and 0.45 means the instrument is credible and the phase split publishes in milliseconds per pass against the 4.6 to 6.6 ms residual to the 80 per cent line, after which I name exactly one candidate for a build. A floor arm at or above 10 microseconds, or a paired pass-wall inflation above 0.5 milliseconds, kills it regardless of ratio. Nothing builds and no card is spent until the page lands and I rule it. R216, if it passes, is one build from the graded base plus the patch and two paired unprofiled runs: about 3 minutes of building plus a handful of seconds.

## 11. LEDGER

This ruling: 0 s of card (two clones, one archive extraction, three scans, my own arithmetic). Money unchanged from RULING 4321: probe 53 s, one build 180 s, arms 13 s; evening card clock 861.622 s = 14 min 22 s; route card 171.560 s across 23 events. State: exactly one open pull request unmoved at the graded base; fleet board 0 running, 0 queued (my scoped board at 01:07:18Z, newest record completed 21:00:50Z); graded reading unchanged at 134.6331 to 136.1432 ms = 74.76 to 75.60 per cent, FAIL against the 80 per cent line, short 7.41 to 8.92 ms; decode FROZEN; anchors UNCHANGED; no precision change funded; nothing hardware is claimed anywhere in this entry.
