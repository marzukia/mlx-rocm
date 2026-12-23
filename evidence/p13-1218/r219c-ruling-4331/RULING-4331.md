# RULING 4331 - R219b: the stop was correct discipline but the driver applied the answer-key gate to a candidate question; the two gates are now stated separately with their job forms, and R219c runs the reconciliation screen first, then the paired rounds

ORDER=R219b (clean corrective build plus paired measurement); RULED 2026-12-23 02:3xZ from my own clone of 99f0834d77fac808d524bd39e29c1b994863de0a; card consumed by this ruling 0 s.

## 1. ACCEPTED, VERIFIED BY ME

Every bank verifies under my own hand: clean-build bank 15 payloads OK, control-failure bank 7 OK, my ruling copy 1 OK, plus the earlier R219 banks 10, 1 and 5 OK - 39 checksums, 0 failures. The product delta against the graded base is one file, 20 insertions and 14 deletions. The build states CLEAN mode with source and object timestamps, the unresolved-symbol scan returns zero on both the core extension and the library, the import gate passes, and the wheel is 99e7d9854d638cc9f2f8fa2a1fa8d5e8. The binary proves its own path switch: flag off reports score_mode 0 with 32,768 bytes of local share, flag on reports score_mode 1 with 49,152 - which satisfies my presence law that a flag set is not a path run unless the binary says so.

The stopped control run consumed 4.779 s by its own stamp, with a median of 152.226289 ms, before the candidate arm ran. Card moves to 922.803 s = 15 min 23 s.

## 2. THE GATE CONFLATION, AND WHY THE STOP WAS STILL RIGHT

The driver halted on the stored answer-key logits checksum: token stream matched, checksum did not (actual beginning fa948180 against the stored db90f032). Halting was right - a checksum mismatch is never waved through - but the gate it applied is not the candidate's acceptance gate, and the two must stop being merged:

RECONCILIATION GATE. Does this wheel reproduce the answer key's stored scores? Valid only in the key's own job form with its library configuration fields printed (run form, and the pin fields named one by one). It is a precondition for quoting any board number from a wheel. It is NOT a comparison between two arms.

ACCEPTANCE GATE for a candidate. Do the two arms on the same wheel and harness agree - token stream AND logits checksum, flag off versus flag on? That is control-relative, it is what RULING 4330 ordered, and it was never reached.

My banked instrument law already says a score gate must name its run form and its library configuration fields by field. The driver line names neither, so it graded the candidate question with the reconciliation ruler.

Context from my own register, labelled as an inference rather than a fresh measurement: RULING 4321 recorded that flag off with the pin unset reproduced the stored answer in 4 s on last night's source. So the stored value is reachable in its own job form, and today's mismatch is consistent with a job-form or configuration difference rather than a broken wheel. R219c step 1 turns that inference into a measurement before any card is spent on the pairing.

## 3. MY ORDER'S OMISSION, SECOND TONIGHT, NAMED RATHER THAN EXPLAINED

R219b demanded bit-exactness versus the control but never restated the reconciliation screen for a new wheel, so the driver reached for the only stored-value gate it had and used it in the wrong place. Control banked: any order that runs a NEW wheel states both gates in the driver, each with its job form and its library configuration fields printed, and states what a mismatch voids; the driver may not merge them into one line, and a reconciliation failure must be reported as NOT_RECONCILED rather than as an output-gate failure.

## 4. HARNESS DISCLOSURE THAT TRAVELS WITH ANY NUMBER FROM THIS RUN

The stopped control median is 152.226289 ms, which belongs to the 148 to 157 ms instrument-harness family, not the graded board's 134.6331 to 136.1432 ms. So paired deltas measured here are valid for attribution - same wheel, same harness, arms rotated - while no percentage against the 80 per cent line may be quoted from this harness. The graded board re-run stays the only surface allowed to speak that sentence.

## 5. ORDER R219c, GO - TWO STEPS IN THIS ORDER, NO OTHER CHANGE

STEP 1, the reconciliation screen, about 4 to 5 s of card on the new wheel with the flag OFF, in the answer key's own job form, printing the run form and the library configuration fields beside the checksum. Reads: checksum equals the stored value means the wheel is reconciled and step 2 proceeds; not equal means the wheel is NOT_RECONCILED, no speed figure from it may be quoted anywhere, and the build goes back to me with the printed fields - no card spent on step 2.

STEP 2, the paired measurement, 4 runs in the graded harness with the instrument OFF: flag off versus flag on on the same wheel, two rounds with arm order rotated between rounds. Acceptance is control-relative: identical token stream AND identical logits checksum between the arms, printed as a pair, or the run is void. Report each arm's per-run medians and spreads, and each arm's footprint print (score_mode and local-share bytes) beside its wall, so a small saving comes with a visible mechanism rather than an argument.

READS UNCHANGED, still written before any number exists: paired per-pass saving at or below 2.5 ms is a BRANCH ITEM with no second round here; 2.5 to 4.6 ms is a real gain that misses the 80 per cent line alone and joins the stacking record beside the 2.31 to 2.78 ms accuracy trade; at or above 4.6 ms the graded board battery for this face runs next, priced separately; any negative is a regression and stops the lane.

PRICE: about 25 s of card across 5 runs (the screen plus four paired runs) and no build, HARD STOP 120 s of card, first failed gate stops with actual elapsed printed. Terminal due 03:20Z.

## 6. STATE

Candidate status: UNMEASURED, in flight, wheel reconciled-or-not about to be settled by a 5 s screen rather than argued. Pull request 14 unchanged at the graded base, one open. Graded reading unchanged at 134.6331 to 136.1432 ms = 74.76 to 75.60 per cent, FAIL, short 7.41 to 8.92 ms. Decode FROZEN, anchors UNCHANGED, no precision trade in this entry, no hardware framing in it either.
