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

---

## C3 — "one run, about a minute of card time"

Sources read (the measured analogues, from the session stamps themselves):
`lpx18a1/session.log:1` (L18A-START 03:51:19) → `:43` (L18A-DONE 03:51:27) = 8 s, 20 reps,
one process, model loaded once; `lpxprinta1/session.log:1` (03:31:20) → last line (03:31:48)
= 28 s for 4 one-process arms (7 s per arm); `lpxa1/session.log:1` (01:21:44) → `:98`
(01:22:50) = 66 s for 7 faces (6 pairs landed, `:34` mistral rc=1) — the phi4 face
(`:20` 01:21:52.773 → `:33` 01:22:00.191) = 7.4 s for both legs of both arms;
`lpx17a1/session.log:1,28` = 11 s; `lpx17b1` 9 arms in 63 s (the stamps in
`lpx17b1/session.log`, the record line `GATE-CHANGELOG.md:302`);
`r15a1/session.log:1,25` = 9 s, which the lane's own record prices at "~10 s of card"
(`GATE-CHANGELOG.md:299`), and `GATE-CHANGELOG.md:297` prices t4110's 3 arms (9 s of
session, 22:54:44 → 22:54:53) at "~20 s of card".
Process overhead measured: model load 1.97 s (`lpx17a1/session.log:6` 03:39:03.280 → `:11`
03:39:05.246); the whole battery-style prefill leg (8 warmups + 3 reps) 1.36 s
(`lpxa1/session.log:23` 01:21:54.326 → `:24` 01:21:55.688).

Recomputed cost of the design the last card specified (one process, `identity_run` region,
5 alternating REF/FIX pairs, per-rep proof prints): start + load ≈ 2–3 s, 8-warmup prefix +
10 timed calls ≈ 2–3 s, proof prints ≈ 0, banking ≈ 1 s → **8–12 s of card if it lands**.
The lane's own quoting convention puts that in the "~10 s of card" class, not the minute
class.

What the "one run" half leaves out: at the graded region the REF arm of exactly this face
died in 2 of 2 attempts — `lpxprinta1/session.log:5` (phi4 REF rc=1) and
`lpx17a1/session.log:5` (`L17A-ARM REF rc=1`) — both `malloc_async` HBM-full at the
warmup, and `lpx18a1/MANIFEST.md` names the cause (the `identity_run` warmup prefix with
the cache states accumulating). A run that has a 2/2 failure record at the arm you need is
not one run.

FINDING C3: WEAK. Both components are wrong and they cancel into a roughly right total: the
honest figure is **2–3 attempts × 8–12 s = 20–40 s of card**, with the design change named
(drop the 8-warmup prefix or cap reps per process, the escape `lpx18a1/MANIFEST.md`
already evidences). "One run, about a minute" overstates a landed run by 5–7x and
understates the attempt count by 2–3x.

---

## C4 — the new decision bands (≥20 ms win, ≤3 ms no effect, 3–20 partial)

Sources read: the round-18 within-arm scatter, recomputed from the rep lines
(`lpx18a1/session.log:11–40`): REF (pairs 1–9) mean 204.667, spread 1.2, sd 0.418; FIX mean
116.956, spread 1.8, sd 0.606; paired deltas sd 0.896, sem 0.299. His 0.42 / 0.61 and
1.2 / 1.8 CONFIRM. The application region's own scatter, recomputed from the tracked arms:
`lpxa1/session.log:24` phi4 REF 158.7/165.7/163.4 → spread 7.0; `:28` FIX 163.1/160.1/153.0
→ 10.1; `lpxprinta1/session.log:71` FIX 207.9/228.8/216.7 → 20.9; `lpx17a1/session.log:25`
FIX 205.3/208.6/233.1 → 27.8; and the other faces in the same battery are worse, not
better: `lpxa1/session.log:59` llama31 367.9/301.1/275.4 → 92.5, `:74` gemma 205.1/184.4/
183.7 → 21.4, `:44` nemotron 206.0/185.3/185.3 → 20.7, `:89` qwen35 → 14.0, `:9` llama32 →
15.8. The battery pair's own resolving power, recomputed: per-rep deltas +4.4 / −5.6 /
−10.4, mean −3.87, sd 7.55, sem 4.36, t = −0.89 on 2 df (`lpxa1/session.log:24,28`).

Where each band belongs for the region being measured:
- "No effect ≤ 3 ms" sits **below the smallest single-arm spread that region has ever
  printed (7.0 ms)**. A 3 ms reading there is not under noise, it is inside it. `cope-1219z.md`
  A10 ruled exactly this, with these same three numbers (7.00 / 10.10 / 20.90): "the 3 ms
  parity band is below the smallest spread that face has ever produced in one arm." The
  band was re-issued unchanged.
- "Win ≥ 20 ms" clears 7.0 and 10.1 but sits **below** 20.9 and 27.8 — single-arm spreads
  on the same face — and far below 92.5 (llama31, same instrument). At n=3 unpaired medians
  the win boundary for this region should be ≈30 ms, or the spread must be removed by design
  before any band is reused.
- The 1–3 ms bands are legitimate only in the design that produced them: one process,
  alternating pairs, `del logits`, model loaded once (`lpx18a1`), i.e. the model-step
  region — the region C1 is now being asked to give up.

FINDING C4: BROKEN as a ruler for the graded region. The scatter used to price the bands
comes from a different region than the one the bands will judge; the 3 ms floor repeats a
ruling already in the register, and the 20 ms win floor is inside that region's own
recorded single-arm spread.

---

## C5 — "only two record breaks remain"

My own runs at the audited tip (3e025d4), all CPU, all reproducible:
- `md5sum -c evidence/EVIDENCE-MANIFEST.md` (run inside `evidence/`): 225 entries → **203 OK,
  18 md5 mismatch, 4 entries whose file is absent** (22 lines report FAILED, of which 18 read
  "FAILED" and 4 read "FAILED open or read": `p3f-1218/p3f.out`, `p3g-1218/p3g.out`,
  `p3j-1218/p3j.out`, `p3k-1218/p3k.out`). His "203 OK / 22 FAILED" reproduces; the two
  classes are different (the 4 absences pre-date the waves — at dd24d59 the same command
  gives 221 OK / 0 mismatch / the same 4 absent).
- `pre-commit run --all-files` in a detached worktree at 3e025d4: 5 hooks Passed, rc=0, 0
  files modified. So the format state is clean at the tip and the C++ wave passes the
  pinned clang-format 21.1.8 — but the "formatter actions only" claim for that wave is still
  **unverified against a compiler** (no build ran, correctly), and its own commit message
  offers a `git diff -w` line count, not a compile.

Third classes he did not count (all from the record layer at the same tip):
1. **297 tracked evidence files carry no digest in any list** (top-level manifest ∪ the 70
   per-dir `MANIFEST.md`); 59 of them sit in `evidence/p13-1218`, and 51 of those 59 are the
   tools themselves (`.py`/`.sh`). The top-level manifest contains **0** entries for
   `p13-1218`.
2. **13 sessions print the md5 of the tool that ran; 13/13 differ from the tracked copy at
   the tip.** Mapping taken from each runner script, not guessed (`r10_run.sh`→`r10_probe.py`
   … `lpx18a_run.sh`→`lpx18a.py`). The two python waves reformatted those tools without
   re-stamping any of them, so the bank's tool-provenance anchors
   (`lpxa1/MANIFEST.md:1` names "the tool md5 ecb770ef" as path-independent and unchanged)
   now point at no tracked file.
3. **34 digest-list entries point at absent files**, 15 of them because the path field in
   the list itself carries a scrubbed home-prefix token (`p11-1218/raw/...` 13,
   `p12-1218/raw/...` 2) — the scrub rewrote the key, not just the content.
4. **The per-dir lists verify to 833 OK / 95 mismatch / 34 absent, with 33 of the 70 lists
   failing something**, while only 2 of those lists (`r12a1`, `r12a2`) label their own drift
   inside the file; `EVIDENCE-INDEX.md` marks 27 dirs "SCRUB-DRIFT" although its own header
   sentence says "the 5 SCRUB-DRIFT dirs", and 63 of the 70 lists carry no regime wording at
   all.
5. **`EVIDENCE-INDEX.md` has no line for 15 of the 54 evidence dirs**, including the lane's
   active dir (`p13-1218`, 339 tracked files) — the file that declares itself "the per-dir
   coverage index" omits the biggest live bank.

FINDING C5: BROKEN on "only two". The two he named are real and my counts reproduce them,
but the record layer at the same tip shows at least five further classes (1212 tracked
evidence files, 949 with any digest, 34 dangling entries, 70 partially failing dir lists,
and an index missing 15 dirs).

---

## C6 — "no card time burned since 03:52:43Z"

Sources read: the newest run stamps in the lane's banks — `lpx18a1/session.log:43`
`L18A-DONE 03:51:27 rc=0`; a whole-tree scan of `evidence/p13-1218` at 3e025d4 for
`hh:mm:ss` stamps returns nothing above 03:51:27 on 12-19 (the only later-looking values,
06:35:58 / 06:38:53, are +11:00 commit times quoted inside `cope-1218z.md:23–24`). The six
commits after the pause (`66c578e` 04:29:19Z, `fb06f0a` 04:32:51Z, `dd24d59` 04:33:01Z,
`aaf0dba` 04:36:19Z, `7ada89c` 04:39:50Z, `3e025d4` 04:40:39Z) add **no run output**: the
only added file in that range (`epref8k_driver.py`, `fb06f0a`) was removed by the next
commit (`dd24d59`). Their own messages price themselves "no card time". Process check:
`ps` on this host shows no mlx/GPU work, but the card work runs on the box, which this audit
was not allowed to inspect — so a run that produced no banked log would be invisible here.

FINDING C6: HELD within what the artifacts can show: nothing in the bank records any
measurement after 03:51:27Z, and the post-pause commits carry no new timing data. Caveat to
state with it: it is an absence-of-evidence claim from the repo side only, and the lane was
**not idle** in the wider sense — six commits of CPU record/format work ran after the stop
order under the gatekeeper's own rulings.

---

## C7 — did he swallow the second audit whole?

(a) B3's factual ruling. Read the raw battery log myself: `lpxa1/session.log:22,23,26,27,30`
— each arm's control print carries only `venv=… mlx=0.32.3.dev20261218+f9619866
mlx-lm=0.32.2`; no flag value, no returned shape, and the wrapper's debug print did not
exist at run time (it was wired in `e368c6d`, committed 03:30:05Z; the battery ran
01:21:44–01:22:50Z). The flag-file md5 stamp also does not exist in that session
(`LPX-TOOL-MD5` + `LPX-WHEEL-SO-MD5` only, `lpxa1/session.log:2–3`); the flag-file stamp
appears only from round 16 (`lpxprinta1/session.log:3`). So "the battery pair printed no
flag value" **HOLDS**. What does not hold is the stronger record claim built on it later:
`GATE-CHANGELOG.md:300` states as fact that "the flag was ACTIVE in lpxa1 too (the same file
and wiring)". The support is inference — `git show f577236:harness/f32_logits.py:119`
already reads the flag at call time and `lpx_battery.py:143,151` pops/sets the variable per
arm — plausible, but unstamped for that session, and stated in the record without the
"inference" label.

(b) "Worthless" is his word, not the card's. `cope-1219b.md` B3 concluded the pair is
"unresolved at n=3 even if the flag is granted" and "nothing in the bank establishes a
graded gain". That is an unresolved pair, not a worthless one: it is the only app-level
paired datum on the face, and its sign and size (+3.3 ms against 7.0/10.1 ms arm spreads,
t = −0.89) point **against** an 88 ms app-level gain, as does the one app-level pair whose
flag state was printed (llama31, 9.9 ms worse, `lpxprinta1/session.log:213,355`).
Demoting it to "worthless" deletes the only bank datum that contradicts the C1 headline, and
that is the over-correction this round was asked to test.

(c) The fusion argument proves less than the use made of it. As re-derived in C2, the engine
lines establish "no fusion, full-size allocation at eval, slice forces the producer node";
they do not price wall time. `cope-1219b.md` B2 said so and capped the pair explicitly
("usable as an upper-bound signal, not usable as the graded gain"). The gatekeeper adopted
the reversal (the demand/dodge hypothesis is refuted — correct) and then used the same pair
as the graded reading, which is the step B2 refused.

FINDING C7: WEAK. The two reversals he adopted are sound as the card wrote them; both were
then pushed one step past what the card's own wording supports — the audit's
"unresolved" became "worthless", and its "not the graded gain" became the graded 87%.
