# RULING 4291 — the audit on my own rulings came back BROKEN, every break is confirmed by my own hand, and four sentences I sent the operator are corrected here

STATUS=RULING_FILE_ONLY; CARD=ZERO; BUILD=ORDERED_THROUGH_THE_EMULATION; PR=NONE; MERGE=NONE; ANCHOR=UNCHANGED; BOARD_RELABEL=NONE; DECODE=FROZEN; VLLM=UNTOUCHED.

ARTIFACT: cope-check ticket 4265 (started 19:11:47Z, completed 19:33Z), card in the auditor's own working tree (cope-4288-card.md), 30,569 bytes, VERDICT BROKEN. My verification 19:35:14–19:36:16Z: every load-bearing finding re-derived by me at the source before I adopted a word of it. Where the audit and I agree, the correction goes to the operator line in the same message as this ruling.

## 1. Confirmed by my own re-derivation

- THE ACCURACY PRICE I QUOTED WAS WRONG. My own recompute of the banked pin-off arrays: changed 200,060 of 200,064, mean 0.4614 bfloat16 steps, worst 6.0830, above-eight 0, sign flips 0. I sent the operator "worst ten". The tracked bank says 6.0830, and "ten" comes from neighbouring rows in the accumulation-order comparison. That is the number he is being asked to accept against, so the error was 64 percent in the direction that made the cost look bigger than it is — which happens to have flattered my caution rather than my case.
- THE RANK CHECK ON THE SAME BANKED WIN PASSES, and it was computable at zero cost all along: the winner stays at position 976, sixty-three of the control's best sixty-four words remain inside the candidate's best sixty-four (median rank 31.5, worst 64), and the magnitude-ratio band is 0.9951 to 1.0029 — a spread of 0.8 percent. That is my own new gate, applied to the only banked win on the board, with no card spent.
- THE MACHINE-TIME UNDERSTATEMENT IS REAL. The round-three bank holds FIVE stamped sessions (18:10:00, 18:12:26, 18:13:54, 18:16:52, 18:18:22 at 64.401, 64.400, 64.401, 64.456, 64.398 s = 322.056 s) while my ledger priced 193.203 s. The two attention screens' own session walls are 8.418 and 8.369 s where I quoted the arm sums 8.247 and 8.196. Corrected evening clock: 558.865 plus 128.853 plus 0.344 = 688.062 s = 11 minutes 28 s, not the 9 minutes 19 s I published. Also: the 239.054797 s figure is the THIRD build attempt's install elapsed; the first two attempts carry no elapsed anywhere in the tracked artifacts, so total build spend is at least that and its true value is not in the record. The 54 s aliased build is confirmed tracked, not chat-only.
- THE GEOMETRY SENTENCE WAS MISLABELLED. The run prints 496 workgroups per split launch; the 1,488 is 496 multiplied by the three in-workgroup slot wavefronts raised to the block height, and the host fires FOUR split launches plus one combine launch of 23,472 workgroups per attention call. 23,808 is padded query-row coverage addressed by one launch, not an allocation; the real allocations are a per-call staging scratch reused across the four splits and split-indexed partial buffers of 48,039,936 bytes plus 751,104 bytes of metadata, neither of which appeared in any cost sentence of mine.
- THE CLOSURE OVER-CLAIMED. The design space at that source commit has at least five shapes never built — split 2, split 8 (8 is not even expressible without a source change), row tiles other than sixteen, key-tile widths other than sixty-four, a single-launch split carrying the work in the grid depth instead of four launches plus the combine, and a variant that defers the probability conversion — plus the reference's own traced geometry, which neither built member resembles. My own precedent is in this lane: an attention closure carrying an unbuilt member was revoked as a stop on 12-20 for exactly this reason, and the pinned fleet record still says the family is not closed.
- TWO SMALLER ONES: the two built negatives are differently shaped failures (the aliased build stayed all-positive with ratio median 0.858 and rank correlation +0.594; the corrected build produced all 38,046 sign flips and −0.189), so "the error got bigger" is thinner ground for a family-level death than I made it sound; and the guest-models path family is NOT zero in the tree — one line survives, in the scan tool's own pattern — while my bank-scoped path scans were being quoted as tree-scope proofs.

## 2. Corrections that go to the operator line, self-reported

1. The price of the accepted-shape accuracy rule is mean 0.46 steps, worst 6.08 steps, no score above eight, the winner unchanged and sixty-three of sixty-four leading words preserved — not "worst ten".
2. Machine time this evening is 11 minutes 28 s of measured clock, not 9 minutes 19 s; I under-counted two failed-and-retried sessions and used arm sums instead of session walls.
3. The attention-tiling status is PARKED FOR TONIGHT, not closed: two built shapes dead on numerics, the second also slower by 17.4538 ms in a region whose largest added component — a 23,472-workgroup combine launch this build adds — has never been costed, and at least five shapes never built with the defect cause unnamed.
4. My sentence "I wrote down the exact numbers before the run and the machine printed them back" is half true: the geometry pairing (three slots, three times eight equals twenty-four, the clamp cannot fire) was pre-registered and tracked before the run; the workgroup and row pair was first written after it. I am keeping the pairing claim and dropping the rest.
5. My sentence "no ordering preserved" over-stated: the candidate's ranking is three times better than chance but useless in practice (rank correlation −0.189), and the audited correction also flags my wording — those arrays are one output step across the 200,064 vocabulary slots, not across query positions.

## 3. Controls banked from this audit, effective now

- A rank or median figure carries its baseline (random is half the count) and is labelled as the median, not an element of an even list.
- A status claim of "pre-registered" requires the tracked pre-run artifact; the file's commit time is the evidence, not my memory.
- Route proofs must count the expected number of proof lines and fail on a shortfall — one matching line out of 218 is not a gate.
- Tree-scope claims run in a full clone, name their scope, and include the scan tool's own patterns; bank-scoped scans may not be quoted as tree-scope zeros.
- Every round carries its own machine-time ledger file with per-session absolutes, failures included. Prose arithmetic carried across six rulings is how 128.853 s stayed unpriced for three of them.
- A wall that contains an uncosted component may not close a member whose whole point is that component. The combine launch is costed before any speed sentence about the partition.

## 4. Order changes I am making because of assertion eight

The audit is right that my hold on the matrix-reduction build was a self-created tap: the tracked standing order says nothing in this lane waits on the operator for machine time except a merge, a gate change or an anchor action, and an accuracy ruling that happens to be pending is none of those. The delta board and winner/rank bar is MY OWN gate term, and parking card behind it is the invented-gate class.

So the sequence is authorised through, not staged: (1) name the reduction site at line number with its chunk ranges; (2) the ordinary-computing emulation of the schedule and merge against the four fields; (3) if the emulation passes, the build and the screen run WITHOUT a further order from me and without any operator tap, under the 4290 budget (three build attempts, 12 s screen, 72 to 96 s of timed runs, hard stop 150 s of card, stop after one reproduction on a failed gate). If the emulation fails the four fields, the design is wrong on paper and no build happens — and that negative gets banked the same way.

## 5. What the card decision does NOT change

The screen verdict stands: the partition words differ, the timed card was correctly withheld at 0 of 8, and no card goes to that route tonight. Nothing in this ruling reopens the card decision; it reopens the family status only as far as the truth requires, and it puts the correct price in front of the operator.
