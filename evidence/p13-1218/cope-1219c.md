VERDICT: BROKEN

# cope-check 12-19c — round three, the gatekeeper's 05:54Z–06:05Z rulings (mlx-rocm, gdn-fused)

Headline of this card: the direction the gatekeeper now holds is the direction the record
supports, but the number he put to the operator as clearing the 80% milestone is taken
from a region the operator does not grade, it breaks the run's own pre-registered reading
rule, and the app-level readings of the same face in the same bank sit at 47.0–48.8%. The
story over-corrects toward the good news: it keeps the one pair that looks good and calls
the one pair that contradicts it worthless.

Audited SHA: `3e025d4d318772968e9cb5e8e5fb70ce77206e51`. Sources: `git ls-remote origin
gdn-fused` returned `3e025d4d318772968e9cb5e8e5fb70ce77206e51`; `git fetch origin gdn-fused`
then `git rev-parse origin/gdn-fused` = the same; commit date
`2026-12-19T15:40:39+11:00` = 04:40:39Z (`git log -1 --format=%ad`). The local lane ref in
the data plane was stale (`gdn-fused` = 84ad05a, `box/gdn-fused` = ab99a9a); nothing moved
past 3e025d4 during this audit. This card is filed on `cope/1219c` from 3e025d4.

Method: raw logs read directly (`evidence/p13-1218/*/{session.log,*.log}`), the engine
sources in the tree, the wrapper, the harness, the pinned config, the evidence digest lists,
and the GitHub REST API. My own runs: `pre-commit run --all-files` in a detached worktree at
3e025d4 (CPU only), `md5sum -c` at two tips, `git grep` over tracked blobs at two tips,
`gh api` (auth user `cloudyfromff7`). No GPU probe, no build, no box work, no commit to
gdn-fused. Item labels C1–C10 are the order's, not mine.

---

## C1 — the headline: "unchanged 50%, fixed 87%, above the 80% target, for the first time"

Sources read: `evidence/p13-1218/lpx18a1/session.log:11–40` (the 20 rep lines) and the pair
lines between them, `:6` (the pre-registered reads, printed before the run; the same line
is `lpx18a1/lpx18a_phi4-mini.log:2`), `:41` (SUMMARY);
`evidence/p13-1218/lpx18a.py:117–130` (the timed region: `logits = model(ids)`,
`mx.eval(logits)`, then the first-token argmax); `harness/f32_logits.py:126–131` (the flag
slices `hidden` to the last row before the matmul); `harness/run.py:252–257` (`identity_run`
= a `generate_step` run — the application path); `evidence/p13-1218/lpx_battery.py:66–76`
(the graded prefill leg times `identity_run`, 8 warmups + 3 reps); the committed board at
`GATE-CHANGELOG.md:23` and `:40`; `docs/phi4-target-paper-1217.md:9`;
`harness/pins/llama-anchors-9070xt-1209.json` via the board lines (anchor 9609.1 tok/s).

Arithmetic, recomputed from the tracked rep lines (my own python):
- REF pairs 1–9 mean 204.6667 ms → 978 / 0.2046667 = 4778.5 tok/s → 49.73% of 9609.1. CONFIRMED.
- FIX pairs 1–9 mean 116.9556 ms → 8362.1 tok/s → 87.02%. CONFIRMED.
- Inputs reproduce: the printed reps give those two means exactly; the pair deltas mean
  −87.7111 ms, median −87.8, sd 0.896, sem 0.299 (matches the banked −87.71 / −87.8 / 0.30).

The arithmetic is not the problem. Three things about the presentation are:

1. The region. That pair timed `model(ids)` plus `mx.eval(logits)` over the whole
   `(1, 978, 200064)` output (`lpx18a.py:119–120`). The operator's 80% milestone is the
   prompt-processing reading of the application (`GATE-CHANGELOG.md:296`), which in this
   lane's own tooling is `identity_run`/`generate_step` (`harness/run.py:257`, timed at
   `lpx_battery.py:66–76`, the timed call at `:73`). The 87.02% is a model-step number with the full output
   evaluated; the graded region is the generator.
2. The run's own rule. `lpx18a1/session.log:6` printed, before the run: "NO speed sentence
   beyond the paired deltas and no percentage against the anchor." The headline is a
   percentage against the anchor. The artifact that produced the number forbade the use it
   was put to, in the same file, above the numbers.
3. The bank contradicts the 87% as a reading of the face. Same face, same option, the
   switch state and the returned shape printed per rep, measured in the application region:
   `lpx17a1/session.log:25` FIX 205.3 / 208.6 / 233.1 (median 208.6 → 48.79% of the anchor,
   shape `(1, 1, 200064)` proven at `lpx17a1/session.log:23`) and
   `lpxprinta1/session.log:71` FIX 207.9 / 228.8 / 216.7 (median 216.7 → 46.97%, printed
   `(1, 1, 200064)` at `lpxprinta1/session.log:31` and
   `lpxprinta1/lpxprint_phi4-mini_FIX.log:149`). The only app-level
   reading above 60% for the fixed path is `lpxa1/session.log:28` (160.1 ms → 63.57%), a
   session that printed neither the flag value nor the shape. So the fixed-path readings of
   this face run 46.97% / 48.79% / 63.57% / 87.02%, and the 87.02% is both the highest of
   the four and the only one from outside the graded region.
4. "For the first time on this model". `GATE-CHANGELOG.md:23` states, for the 12-18 board:
   "Prefill at/above 100%: llama31, gemma, nemotron" (110.2%, 120.7%, 103.9%), and `:40`
   repeats the two-round means (gemma 120.78, llama31 110.00, nemotron 103.96, phi4 59.30).
   Three faces have been above the 80% prefill milestone — above 100% — since 12-18. If the
   sentence means "the first time anything in this lane clears 80% on prefill", the
   committed board contradicts it. If it means "the first time phi4 prefill clears 80%", it
   is true only of the number in item 1, and the phi4 committed entries for that same leg
   read 59.3% (`GATE-CHANGELOG.md:23`, `:40`) and 47.0% (`docs/phi4-target-paper-1217.md:9`).

FINDING C1: BROKEN as published (the arithmetic HELD). The pair is real, well-designed, and
the strongest evidence in the bank that the option removes ~88 ms of wall from the model's
own step. It is not admissible as the graded reading, and the presentation used it as
clearing the milestone — the same moved-denominator class the lane was ruled on twice
before (`cope-1219z.md` A10, `cope-1219b.md` B10), with the added defect that the run
itself printed the prohibition.

---

## C2 — "the application MUST pay the wasted work" (the source-based inference)

Sources read: `mlx/compile.cpp:78–80` (`is_fusable` = unary | binary | ternary | broadcast;
Matmul and Slice are not in it); `mlx/backend/rocm/matmul.cpp:1083`
(`out.set_data(malloc_async(out.nbytes(), encoder))`) and `:1085–1087` (M/N/K read after
it); `mlx/transforms.cpp:80` (`eval_impl`) with the input-before-node walk at `:112–124`;
`harness/f32_logits.py:126–131`. Counter-artifacts: `lpxprinta1/session.log:71`,
`lpx17a1/session.log:23,25`, `lpxa1/session.log:24–32` and `:67` (llama31 +9.4 ms),
`lpxprinta1/session.log:213,355` (llama31 REF 280.5 vs FIX 290.4 = 9.9 ms worse; the shapes
`(1, 1022, 128256)` / `(1, 1, 128256)` at `:173` and `:315`),
`r15a1/session.log:9,16,23` (the same projection standalone: 102.6246 ms at the prefill
shape, 3.9370 ms at 1 row, 0.0004 ms as a dummy), `r14a8/session.log:49,58` (in-model
REF 208.8275 ms, LMHEAD_M 90.5547 ms).

What the sources do prove:
- the consumer's slice cannot be folded into the projection by the engine (`compile.cpp:78–80`);
- when `Matmul::eval_gpu` runs, it allocates and computes the whole output shape
  (`matmul.cpp:1083`, then `:1085–1087`) — there is no demand-driven partial GEMM;
- asking for a slice of the logits forces the producer node first (`transforms.cpp:80`).

What that is worth: it is a statement about the **graph**, not about the **wall**. The
allocation line is inside `eval_gpu`, so it fires only if that node is evaluated; and even
when it fires, "the node is evaluated" does not by itself price how much of the timed
region's wall belongs to it. The step from "the work is scheduled and cannot be skipped"
to "the graded path therefore loses 88 ms" is the inference, not the source.

The bank then contradicts the size of it. In the four places where the application region
was measured with the option on and its effect on the returned shape printed or inferred:
phi4 FIX 208.6 ms (`lpx17a1/session.log:25`) and 216.7 ms (`lpxprinta1/session.log:71`) —
both above that session family's REF, not 88 ms below it; phi4 +3.3 ms
(`lpxa1/session.log:32`); llama31 −9.9 ms (worse, `lpxprinta1/session.log:213,355`) against
+9.4 ms better in `lpxa1/session.log:67` — the sign flips between sessions. And
`lpxa1/session.log:24` records the same configuration's REF at 163.4 ms, which cannot
contain 116.96 ms of trunk (that session's own FIX figure, `lpx18a1/session.log:40`) plus
the 90.55 ms projection row (`r14a8/session.log:58`): the two session families disagree by
25–45%, and nothing in the bank reconciles them.

An honest gatekeeper would say: PROVEN — the slice cannot be fused, the projection is
computed whole when it is evaluated, and at the prefill shape that work is 90.55 ms
in-model / 102.62 ms standalone (`r14a8/session.log:58`, `r15a1/session.log:9`); INFERENCE
— that the application's timed prompt region carries that 88 ms as wall time;
CONTRADICTED — by every app-level wall in the bank, which shows no move near −88 ms and
twice shows the fixed path slower.

FINDING C2: BROKEN as stated (the "MUST pay" form was used to license C1). The engine
lines support "the work cannot be skipped when the logits are demanded"; they do not
support "the graded wall therefore contains 88 ms of it", and the app-level arms in the
same bank point the other way.
