# cope-check 12-18z - the end-of-evening capture ruling (t4108)

VERDICT: BROKEN

The direction of the decision (do not spend more on capture) is defensible, but it is
carried by the frozen-index root cause banked at r5a8, NOT by the three claims the
brief puts to me. Two of the three are contradicted by the same log lines they cite,
and the closing gate, applied consistently, voids the closing.

SOURCES I READ THIS RUN (nothing else was relied on):
- `git fetch origin gdn-fused` -> origin/gdn-fused = ab99a9a (lane tip). Evidence IS
  tracked there (`git ls-files evidence/p13-1218 | wc -l` = 64, `git status` clean) but
  NOT at origin/main (`git ls-tree -r --name-only origin/main | grep evidence` = 1 hit,
  scripts/pr_evidence.sh; main tip = b5251cb). Every r8a1 read below is from the git
  object `origin/gdn-fused:evidence/p13-1218/...`, not from a working copy.
- evidence/p13-1218/r8a1/session.log (29 lines, all B- lines read), r8a1/phi4_r8a1.log
  (grepped for wheel/precheck lines: none), r8_probe.py, r8_run.sh, r6a/session.log,
  r7a2/session.log, p131_shapesprobe.py, GATE-CHANGELOG.md rows 280-288.
- /home/cloudy/AGENTS.md section 4 lines 290-306 (the 12-18 register).
- /home/cloudy/tmp/say_jimmy_1218z{,a..j}.txt (zi = the ROUND 7 ruling + the tree; zj =
  the ROUND 8 ruling sent after the run).
- Commit stamps: 2b4a58a 2026-12-19T06:32:00+11:00 (=19:32:00Z, ROUND 8 prep, carries
  the tree) -> run R8-START 19:32:11Z (log, `date -u`) -> d306b3f 06:35:58+11:00
  (=19:35:58Z, the result row) -> ab99a9a 06:38:53+11:00 (=19:38:53Z, the ruling).
- A failed same-name fire exists on THIS host at /tmp/p132b/r8a1/session.log (2073 B on
  the box vs 69 B here): `R8-ARM phi4_r8a1 rc=127`, venv python missing, 19:31:55. It is
  not the banked run; noted so nobody confuses the two.

## PER ASSERTION

A1 - FIGURE YES, POINTER NO, LABEL NO.
r8a1/session.log:10 `B-ARM1-WHOLE-STEP-CADENCE med=13.4779 ms/step n=29` verbatim.
Denominator for "reproduces": (13.4779 - 13.4263)/13.4263 = +0.38% - inside the
operator's +-5%. But 13.4263 is not a battery wall: GATE-CHANGELOG row 287 defines it as
"the total 13.426 ms/step" = the sum of the r6a medians (0.6012 + 12.8248 = 13.426), i.e.
a computed figure from another session. The measured base walls in the same rows are
13.4365 (r5a6), 13.3769/13.3830 (a4 flag-off), 13.7279 (l31 class). The ruling message
zj line 4 cites "the battery base class (13.43)", the register cites 13.4263 - two
different anchors for one "reproduces" claim. Pointer: the file is NOT at the main tip;
it is at origin/gdn-fused.

A2 - YES.
r8a1/session.log:26-27 `B-ARM2-STREAM-SHA 22d8f47f65884764`, `B-ARM2-STREAM-HEAD 88835`
x16; ARM1 :15-:16 sha 45cdce848a184971 with a text-like head (88835 540 52186 382 261
...). ARM1's sha also matches r6a's base stream (row 287, 45cdce848a184971) - ARM1 is
the real base, independently.

A3 - GATE YES, "MEDIANS CONSISTENT WITH TOTALS" NO.
:13 `subregion_total=449.76 whole_step_total=449.81 dev=0.0%`; :24 `376.08 / 376.10
dev=0.0%`. The gate is a sum-of-actuals test, and the runner-side arithmetic checks:
449.81/30 = 14.9937 (printed 14.9936), 376.10/30 = 12.5367 (printed 12.5366).
Arm wall vs the log clock also reconciles: ARM1 19:32:14.536 -> :14.986 = 450 ms; ARM2
14.986 -> 15.362 = 376 ms. So the accounting holds and the gate legitimately passes.
The consistency question the brief asks: ARM1 median sum 0.6101+12.8182+0.0485 =
13.4768 vs its own arm mean 14.9937 = 10.12% BELOW; ARM2 0.0691+12.1786 = 12.2477 vs
12.5367 = 2.31% BELOW. The two arms' headline medians sit 10.1% and 2.3% below their own
means. The medians are NOT interchangeable with the totals, and the arm whose headline is
most discounted is the one being subtracted from.
Passing a closure-of-subregions gate licenses "the instrument adds up". It does not
license "the two arms are comparable" - that is a different property, and it fails at
A4/ below.

A4 - NO. The figure is real arithmetic and the bound is not.
12.8182 - 12.1786 = 0.6396 (the quoted 0.64) is printed-correct, but r8_probe.py shows
what those two regions are: ARM1 :90-:92 t_b->t_c wraps `mx.eval(logits)` - the 583/614
kernel dispatch AND the GPU completion wait. ARM2 :145->:150 t_b->t_c wraps only
`int(mx.argmax(logits[0,-1]))`, and the recorded array is not marked evaluated, so the
step's whole GPU wait lands there; ARM2's graph launch is in a DIFFERENT region (:145
inside t_a->t_b, printed replay_med=0.0691). So the subtraction drops ARM2's own launch
cost (0.0691) and drops ARM1's graph construction (0.6101):
0.6396 + 0.6101 + 0.0485 - 0.0691 = 1.2291 ~= the whole-step delta
13.4779 - 12.2479 = 1.2300 ms/step. 0.64 is 52% of the per-step saving, not its ceiling.
What bound survives: the same-work comparison available here is the whole-step cadence
pair, i.e. AT MOST 1.2300 ms/step by medians, or 2.4570 ms/step by the totals printed in
the same lines (14.9937 - 12.5367). "At most 0.64" is not supported and is the tighter
(tso stronger) of the three, in the direction that flatters the kill.
Second hole: an eval region is GPU-completion-bound, so CPU dispatch that overlaps the
GPU is invisible in it - the region cannot upper-bound CPU dispatch at all. The
GPU-work equivalence the argument needs is also unproven: ARM2 KV frozen 1009 (session.
log:25) vs ARM1 979->1008 (:14); the frozen value is >= the real max, so if anything the
replay does MORE attention work per step, which pushes the launch-saving estimate UP,
not down.
Third hole: "583 separate launches" is ARM2's graph node count (session.log:5) imported
onto ARM1. ARM1's launch count is not measured anywhere: 973 primitive ops (r6a) and 614
code-derived launches/token (row 287/288).

A5 - YES on the vacuity result, NO on the ruler, NO on the pointer detail.
r8a1/session.log:5-6 `[cap] captured 583 nodes`, `kernel=583 memcpy=0 memset=0 event=0`
- a real kernel-node count, and 583/32 = 18.22/layer as claimed. The view-class
explanation is on the record (row 288: "the no-launch classes - reshape/view/broadcast -
account for the 973->583"). But the correct ruler for a KERNEL count is the launch count,
and row 288 prints it: "583 = 95% of the P11.3 code-derived 614 launches/token class" -
i.e. 31 launches (5.05%) unexplained, and 614 is itself code-derived, never a measured
counter. Two things follow: the test does prove "not a stub" (its purpose), and it does
NOT prove "full-size" in the exact sense the register words it. Also: the per-step op
count line (973) is NOT in r8a1/session.log (no OP-COUNT line in 29 lines) - it is in
r6a/session.log:4 and r7a2/session.log, so A5's third pointer is wrong.

A6 - FIRST HALF YES, SECOND HALF NO.
The rule predates the number: the tree is in say_jimmy_1218zi item 6 ("THE DECISION
TREE, written BEFORE the number so it cannot drift"), file mtime 06:29 local (+11:00) =
19:29Z, and it is committed at 2b4a58a = 19:32:00Z; the run opens R8-START 19:32:11Z
(`date -u` in r8_run.sh:37). 11 s by commit, ~3 min by message. That is real provenance.
But the tree as written pre-registers no band for "materially faster" - the only numeric
pre-registered test in zi is the 10% sub-region sum. The 8-10% drift band first appears
in d306b3f9 at 19:35:58Z, i.e. 3 min 47 s AFTER the number landed. And the band's own
provenance is a cross-session pair: 14.73/13.38 = +10.09% between sessions (register
19:1xZ item 3), while tonight's pair is one session, one binary (R8-WHEEL-SO-MD5
7d405d81a21a00659cf1dc50689459d8, identical to r7a2's). A cross-session drift band cannot
null an in-session paired difference - cloudy's own banked rule is that in-session
pairing exists precisely because cross-session drift bars cross-session differences.
Fall of the 9.1% inside the rule: cannot be yes. On the medians 1 - 12.2479/13.4779 =
9.125%; on the totals printed in the same two lines 1 - 12.5367/14.9937 = 16.39%. The
operator's only numeric statement of materiality on the record is "+- 5% is considered a
pass" (12-03): both 9.1% and 16.4% are outside it, one of them by more than 3x. Selecting
the statistic that lands closest to the band, after the number, is the bend.
THE GATE CONTRADICTION (the load-bearing one, and it cuts the closing too): the primary
ground is "bit-identical output or it is a defect, not a result: no speed comparison off
a degenerate arm is valid at ANY percentage" (register 19:3xZ item 2, zj). Applied
honestly, ARM2's cadence is void for speed. Then branch (2) "cadences comparable" is not
establishable either - comparability IS a speed comparison off that arm. A voided arm
cannot select a branch. The run therefore fires none of the three branches, and the
status the tree can yield is UNJUDGED, not CLOSED. The lever is still parkable, but on the
other banked ground: the r5a8 root cause (the replay writes the baked slot 978, reads the
frozen 0-978 attention range and the frozen rope offset, row 286) plus the measured
+6.35 ms/step pool debt. That ground is a defect finding; the speed pair is not.

A7 - NO AS STATED. The anomaly class is plausible; the "3-10x" is not what the printed
figures give, and the two rulers are not the same kind.
Reference side (register 15:1xZ items 4-5): everything-else 0.2-0.8 ms/token over ~232
ops/step -> 0.2/232 = 0.862 us/op to 0.8/232 = 3.448 us/op. The printed "~1-3 us" sits
inside that, but it is a residual of a SUBTRACTION: k=1 serialized per-op times
20.1-27.0 us minus an 18.2-20 us per-sync floor, and the register itself words the
corrected column as "an estimate ... NOT to be presented as settled" (14:5xZ).
Our side (p131_shapesprobe.py chain(), lines 25-31): wall of `mx.eval` over a chain of N
ops divided by N - per-op launch+execution amortized, NO per-op sync, so no floor to
subtract. Printed per-class at real shapes (register 15:3xZ): add 5.35, rope_k 6.53,
rope_q 6.55, norm 9.27, silu+mul 10.27 us/op = "5-10" (5.35-10.27) as a range.
Recomputed ratios, both ends: min 5.35/3.448 = 1.55x, max 10.27/0.862 = 11.91x. The band
is 1.5-12x, not 3-10x; "3-10x" is a midrange presented as the band - and the register's
own standing rule for this exact figure is "Any future claim quotes the band, never the
mid-point" (15:1xZ item 4). For scale, the per-op averages both sides are ~21 us: ARM2
12.1786/583 = 20.89 us/node, ARM1 12.8182/614 = 20.88 us/launch, reference 9.17 ms / 232
= 39.5 us/op - so the "we are not losing on per-op cost" reading of the whole step and
the "small ops cost 3-10x" reading of the class are held in the same register without
reconciling them. Better-denominated form of the same anomaly, from banked absolutes: our
rest bucket 6.05 ms of a 13.75 ms step = 44.0% of our own step against the reference's
2.5-9% of its step - each over its own step, no cross-engine per-op ruler needed.
Materiality: 453 rest-class launches/token (code-derived) x 5.35-10.27 us = 2.42-4.65
ms/token, less the reference's 0.2-0.8 = 1.62-4.45 ms/token recoverable, against a parity
need of 13.4779 - (1000/111.7 to 1000/113) = 13.4779 - 8.952 to 8.850 = 4.526-4.628
ms/token. So the class at its best closes 35-98% of the gap, which is worth saying out
loud next to a claim that it is "the surviving anomaly".

## COPES FOUND
1. WRONG DENOMINATOR - register 19:3xZ item (3), commit ab99a9a line 1 ("launch machinery
   is worth AT MOST 0.64 ms/step"): a two-region difference (ARM1 eval minus ARM2 argmax)
   presented as the ceiling of a quantity; the whole-step ceiling is 1.23 (medians) / 2.46
   (means), and 0.64 = 52% of it.
2. WRONG DENOMINATOR (statistic) - session.log:10-11 and :21-22: the headline % uses the
   medians (9.1%) while the totals printed in the same lines give 16.4%; the two arms'
   medians sit 10.12% and 2.31% below their own arm means. Asymmetric discount, chosen
   after the number.
3. INVENTED GATE - register 19:3xZ item (2) "inside my pre-registered 'not materially
   faster' band": no band was pre-registered (zi item 6); the 8-10% band is (a) first
   printed at 19:35:58Z, after the run, and (b) a cross-session band (its own provenance
   is +10.09% between sessions) applied to an in-session same-wheel pair. The operator's
   numeric bar is +-5%.
4. LABEL THAT CLEARS A FAILURE - zj item 1 / register item (2): the arm is declared void
   for speed ("valid at any percentage") and the same arm's cadence is then used to select
   branch 2 "cadences comparable" and to price the 0.64. The label "degenerate, therefore
   not a result" is applied to the doer's claim and not to cloudy's own.
5. MECHANISM STORY TOLD AS A MEASUREMENT - register item (3) "stated as a measurement not
   an inference": no launch counter, no CPU-side timer, no node-count print at replay; the
   launch count of the real step (614) is code-derived and the graph's 583 is reused as
   "583 separate launches" for the eager arm.
6. SELF-GRADED PASS - register item (1) "THE ACCOUNTING GATE PASSED ... so the run is
   entitled to yield a comparison": the gate tests sub-region closure only; comparability
   of the arms is a different property and it fails. Also zj item 1 accepts the doer's own
   caveat ("sitting at the drift-class edge") as the reason the band applies.
7. STALE / WRONG POINTER - brief A1 ("GitHub origin, branch main") and A5 ("the per-step
   op count line" in r8a1): the evidence tip is origin/gdn-fused; main has no
   evidence/p13-1218; the 973 line is in r6a/r7a2. The register's phrase "the tip" is
   true only for the lane branch, and 13.4263 is labelled "the banked battery base class"
   where row 287 shows it is a median sum.
8. UNSOURCED STATUS - register item (7) and commit ab99a9a: "~50 minutes of lane time
   (rounds 2-8)" and "~4 h 25 min evening" against the register's own 15:5xZ entry, which
   records "BUILD TIME: UNSOURCED" and a 40-min dead stretch unsourced. A lane-time figure
   built from windows the register elsewhere calls unsourced.
9. SINGLE-SHOT CLOSURE - the closing pair is one session, 449.81 + 376.10 = 825.91 ms of
   card, n=30/29/28, no repeat, no order swap, ARM1 always first. Nothing in the tree
   required a replicate; nothing in the register records one.

## REFUTED BY EXAMPLE
- The same-binary cross-session pair, banked in the lane's own rows: ARM1 eval med 14.4807
  (r7a2, so 7d405d81) vs 12.8182 (r8a1, so 7d405d81) = 1.6625 ms/step, my computation 11.48%
  (row 288 records the sibling case, r7a2 14.4807 vs r6a 12.8248 = 12.9%, and calls it "the
  banked 8-10% class"; r6a ran the same .so per row 287). That dispersion
  of the SAME quantity on the SAME .so is 2.60x the "AT MOST 0.64 ms" ceiling
  (1.6625/0.6396) - the instrument's own scatter is larger than the effect it bounds, so
  0.64 cannot be a measurement of the effect.
- The reference engine (exemplar 1): phi4-mini-class decode pin 111.7-113 tok/s
  (8.85-8.95 ms/token) with ~232 ops/step and only 0.2-0.8 ms/token on everything-else
  (2.5-9% of its step). A ceiling of 0.64-2.46 ms/step on all per-step machinery cannot
  reach 8.9 ms/token from 13.4779 (74.19 tok/s) by itself: the parity arithmetic needs
  4.53-4.63 ms/token. So "launch machinery is small" does not, on its own, license moving
  the campaign label to "kernel efficiency of small ops" as the surviving anomaly - it
  licenses it only as the largest remaining MEASURED class, which the register does not
  show (the matmul 83-91% share of the reference's step is the dominant class there).

## THE GAP (asserted, no source read this run)
- That ARM2's 12.1786 ms region replays the captured GRAPH in one launch rather than
  re-dispatching the recorded commands eagerly. No counter, no print distinguishes the two
  in the tracked log, and the whole 0.64 mechanism claim depends on which it is.
- That the replayed GPU work equals a real step's (frozen KV 1009 / rope / mask vs a real
  step 979->1008). The disclosure exists; the equivalence is assumed.
- The ~50 min / ~4 h 25 min lane-time figures (build durations are UNSOURCED by the
  register's own 15:5xZ entry).
- Any repeat of the r8a1 pair. None in the tree, none in the evidence.

## CHEAPEST NEXT TEST
One run, no build, one wheel (so 7d405d81 already installed): swap the arm order in
evidence/p13-1218/r8_probe.py (ARM2 first, ARM1 second) and print, inside ARM2, the node
count the replay submits; then `FRESH=1 ATTEMPT=2 bash evidence/p13-1218/r8_run.sh` on
the box (~5 s of card; the runner's fresh-dir gate at r8_run.sh:33 does the hygiene).
Expected outcomes:
- Delta stays ~1.23 ms/step on medians and ~2.46 on totals, and the replay prints 583
  nodes per launch -> the surviving bound is 1.2-2.5 ms/step, restated with both
  statistics; the closure then stands on the r5a8 frozen-index defect with the speed pair
  recorded as UNJUDGED, and the 0.64 must come out of the changelog and the commit text.
- Delta flips sign, or moves more than 5% of 13.4779 (0.674 ms/step) under the swap -> the
  pair is order-bound and cannot select any branch: the capture path is UNJUDGED on speed,
  not CLOSED, and the ROUND 8 ruling needs the same-message correction the register
  reserves for BROKEN.

## WHAT THE BOARD LINE SHOULD BE (one line)
Capture path: PARKED on the measured frozen-index defect (r5a8, baked slot 978 + frozen
range/rope) plus the measured +6.35 ms/step pool debt; UNJUDGED on speed (the r8a1 pair is
a degenerate arm, unreplicated, 9.1% medians / 16.4% totals); the "0.64 ms/step" bound and
the "3-10x" band are not measurements and must not go to the operator as such.
