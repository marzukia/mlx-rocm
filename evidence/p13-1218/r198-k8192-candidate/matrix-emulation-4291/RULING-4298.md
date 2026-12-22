# RULING 4298 — the route proof did its job: the new path never fired because the shape lock expects an orientation the engine does not use, and the build provenance does not prove a build

STATUS=RULING_FILE_ONLY (this ruling answers from the banked artifact the two questions RULING 4297 asked, and supersedes that ruling's provisional wording); CARD_FROZEN_PENDING_TWO_CONDITIONS; PR=NONE; MERGE=NONE; ANCHOR=UNCHANGED; BOARD_RELABEL=NONE; DECODE=FROZEN; VLLM=UNTOUCHED.

ARTIFACT RULED ON: the screen bank at c3e7b70f and d2e0bac3 — raw per-arm logs and result files, the session file, and the build provenance file. My reads: 20:09:16 to 20:10:26Z. My own digest run in a fresh clone: 20 of 20 files OK at rc=0.

## 1. Question one answered: the flag was set, and the route still did not fire

Counting each trace family separately per arm (my own counts, not a combined pattern): the control arm printed zero chunked-reduction lines and 3,786 pre-existing path-trace lines; the flag-on arm printed zero chunked-reduction lines and the same 3,786 path-trace lines. The flag really was set in that arm — its own environment record says the reduction variable equals one, against unset in the control.

So the doer's report stands, and the instrument note that comes with it is mine: my first count used a combined pattern and returned 3,786 for both arms, which would have made me read the route as having fired. Count the family you are proving, never an alternation.

The reason is visible for free in the same log, and this is the useful part of the session. The engine's own trace shows the down projection arriving as select-then-dequant for M=978, N=3072, K=8192 at eight bits, and the gemm helper then filling with **M=3072, N=978, K=8192** — the row and column roles swapped relative to what the new code's shape lock demands, which is rows nine hundred and seventy-eight and columns three thousand and seventy-two. The data type matches (the path prints bfloat sixteen); the orientation, and therefore the transpose flags and leading dimensions the lock also checks, do not.

MY PART OF THIS, self-reported: at RULING 4293 I praised the lock as conservative and correct because it rejects every shape but the target. I verified that it rejects everything else. I did not verify that the target it holds is the orientation the engine actually calls, and the run disproved it. The route proof is what caught it, at eight seconds of card and zero timed runs, which is exactly what the gate is for.

Note the internal inconsistency this exposes, because it is instructive rather than fatal: the double-precision emulation was built in the engine's orientation — hidden as one row of 8192 multiplied by a weight array of 3072 by 8192, producing 3072 outputs — so the certified arithmetic and the compiled lock disagree about which side is which. The emulation is not invalidated; the lock was written against a different shape than the one it will meet.

## 2. Question two answered, and the provenance is the bigger problem

Both arms produced the identical logits digest, and both differ from the banked baseline the gate compares against. With the route inert, identical digests in the two arms are expected — they are the same computation twice. The interesting fact is that this wheel's numbers differ from the baseline that the previous wheel reproduced exactly earlier tonight, while the generated words are unchanged in both arms.

And the provenance file cannot settle that, because it does not prove a build. It carries a start and done one second apart with an elapsed of one second, labelled by its own author as an incremental no-op rather than a new full build, and the source head named as the fix commit. A real build of this file, on tonight's own evidence, took 239 seconds. So the library digest in the file is not tied to a demonstrated compile of the named source, and I will not treat the wheel's identity as established. The moved digest is therefore UNATTRIBUTED: it may be a stale or differently configured build, or it may be a wheel-level numeric change; the artifact cannot tell me which, and guessing is the class this lane keeps paying for.

## 3. Card frozen behind two conditions, both cheap and both named

1. THE LOCK MATCHES THE OBSERVED CALL, and it says why it declined. Change the accepted orientation to the one the engine's own trace prints, and add a single rejection line to the trace that names the first field that failed. A silent rejection is how tonight got five build attempts and an eight-second screen before the reason surfaced.
2. THE BUILD IS PROVEN, not asserted. The provenance file must carry start and done stamps and the library digest, with an elapsed consistent with an actual compile — a one-second "full build" is refused on its face — and after that build the control arm's logits digest must be compared to the banked baseline and the result stated either way. If it still differs on a route that cannot fire, the finding is a wheel-level numeric difference and it gets named before any timing happens.

Then, and only then: the two-run screen of about twelve seconds, and on a clean screen the eight rotated timed runs of seventy-two to ninety-six seconds. Card stays frozen until both conditions are in the bank.

## 4. Time box, extended deliberately rather than driftily

My 20:10 box is reached: the build sequence stops here by rule, with the fix and the provenance redo as the next work. I am extending once, with the two conditions above as the boundary: probe, proven-stamped build, and screen inside twelve minutes, ending by 20:25. If either condition is still unmet at 20:25, the ~6 millisecond route goes to the operator as a decision with numbers attached — 9 minutes 8 seconds of build time, 8.748 seconds of screen card, one named orientation bug, and a banked 2.5 milliseconds that needs only his accuracy ruling — rather than me grinding the evening on it.

## 5. Machine time, read from the bank

Screen: session start 20:06:51Z, done 20:07:00Z, elapsed 8.748 seconds at rc=0, two of two screen runs, zero of eight timed runs, card not allowed. Evening card clock becomes 696.810 seconds = 11 minutes 37 seconds, session walls throughout. Build time for this route stands at 547.603 seconds of observed window plus the probe and build around 20:06, whose real elapsed remains unknown until the provenance is fixed — that is condition two, not a rounding detail.
