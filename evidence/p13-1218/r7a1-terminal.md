# P13.2b round 7 (a) terminal (the 3 holes closed, 12-18 19:26Z)

The cloudy 19:18Z round-6(a) ruling executed: his ~3.5 ms "CPU dispatch share" retracted at the op line (wrong by ~6x as stated - a bucket subtraction conflating the CPU graph build with the kernel launch dispatch), and the 3 holes in the 0.29 class closed in one session (r7a2, phi4, 30 steps, the wheel f961986, the so md5 7d405d81 = the r6a wheel, the session START inside).

## The 3 holes

| Hole | Question | Result | Verdict |
|---|---|---|---|
| (i) Vacuity | Is the captured graph a full step or a stub? | 583 captured kernel nodes (memcpy=0, memset=0, event=0) vs the real step's 973 primitive ops (const, measured in-run) | PASSES - full size |
| (ii) Same-content | Does the wall gap hold in-session? | ARM1 real step eval 14.4807 med / ARM2 replay 0.0755 med, back to back, one wheel | PASSES - ~191x in-session |
| (iii) Shape | Is the gap dispatch or work-shape inflation? | ARM1 KV grows 979->1008; ARM2 KV frozen 1009 | PASSES - dispatch, not shape |

## (i) The vacuity test (the mandatory one)

The captured graph is 583 kernel nodes. The real step is 973 primitive ops (const across all 30 steps, the export_to_dot [label count, measured in-run after the op_count fix). The ratio 583/973 = 60% is the Python-to-HIP reduction: the no-launch classes (reshape, view, broadcast) carry the difference. The independent cross-check: 583 = 95% of the P11.3 code-derived 614 launches/token class (phi4) = 18.2 kernels/layer on 32 layers. A stub (a short-circuited record eval) would be a few nodes; 583 is the full model. The 0.0755 class measures a real step, not a fraction.

## (ii) The same-content control

One session, back-to-back arms, one wheel (the so md5 7d405d81 = the r6a wheel), the session START inside:

| Arm | Wall (ms/step, the med) | Stream |
|---|---|---|
| ARM1 real step (the base) | build 0.5986 + eval 14.4807 | 45cdce848a184971 (the r6a base, the identical) |
| ARM2 replay (the both) | 0.0755 (the graph-launch-only class, the argmax excluded) | f328b36e78914a00 (MISMATCH, the degenerate) |

~191x in-session. The replay wall is the r5a8 B-10 0.2937 class minus the argmax eval (the 0.2937 included the per-step argmax on the degenerate token; 0.2937 - 0.0755 = 0.22 ms is that argmax + eval machinery). The cross-session drift note: this session's ARM1 14.48 vs r6a's standalone 12.82 = 12.9% (the banked 8-10% class, the reason the in-session pairing was mandatory).

## (iii) The shape disclosure

ARM1's KV length grows 979 -> 1008 (the real step, the growing attention range over the 30 steps). ARM2's KV is frozen 1009 -> 1009 (the replay reads a fixed attention range). The replay's attention work is at KV 1009, at or above the real step's max (1008), yet 191x faster. The 979 -> 1008 growth is a ~3% KV-read change over the 30 steps, at most a few percent of the 14.4 ms gap. The gap is per-launch dispatch machinery, not work-shape inflation.

## The pre-registered decision (his 19:18Z item 5, triggered)

(i) full-size + (ii) order of magnitude holds, so the campaign target is the FROZEN-INDEX DESIGN GAP on the capture path (the step-indexed parameters re-bound per replay; the reference ships exactly this machinery), NOT the fusion-per-layer design I framed at 19:09Z. In that world fusion is the alternative vehicle for the same dispatch tax (it reduces launches structurally, no new semantics), and the choice between them is priced by that measurement, not by taste.

## The honest line

The replay wall (0.0755) sits on the degenerate stream (18304 8568 82 fixed point, the r5a8 class). It is a mechanism measurement, not a net-gain number: the output is wrong (the g1 class), the net gain is unapplied. Zero demonstrated speed gain today; a working record/replay mechanism whose output is wrong, now measured at full graph size.

## The attempt record

- Attempt 1 (the r7a1 dir, 19:21): the op_count bug (n=0 - the export_to_dot ran after the argmax drained the graph; the B-12 line printed 0).
- Attempt 2 (the r7a2 dir, 19:26, banked): the fix (the export inside the loop, before the eval), the op count 973 const, all 3 holes answered.

## Provenance

- The r7a2 raws: evidence/p13-1218/r7a2/ (the phi4_r7a1.log + the session.log, the path-clean, the tree scan 0 hits).
- The wheel: the so md5 7d405d81 (the r6a wheel, same-content across both arms).
- The probe: the r7a1_probe.py + the r7a1_run.sh (tracked, the path-clean).
- No kernel work, no capture work (the standing discipline until his next ruling).
