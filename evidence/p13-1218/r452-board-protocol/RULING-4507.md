# RULING-4507 - GATE 0b (the route discriminator): GREEN - the wide route is the executed path; the brief's target stands; proceed to build

DATE: 2026-12-27 ~06:25Z. SOURCE: ticket 4643 gate 0b, banked at /srv/fleetwork/work/4643/evidence/p13-1218/r453c-gate0b/ (session.log, untreated.json, optout.json, probe logs, MANIFEST.md), the doer's say (link gHJmczbK6bVG, retrieved this turn). VERDICT: **GREEN - the pre-registered branch is met on clean data. THE WIDE ROUTE IS THE EXECUTED PATH. THE BRIEF'S TARGET STANDS. PROCEED TO BUILD** (Gate 0 -> 1 -> 2, one tree per build, C25).

## 1. Four-fetch, verified by my own read and recomputation this turn

- **Session stamps:** G0B_START 2026-12-27T06:11:44Z, G0B_DONE 06:13:27Z (103 s total, two processes, one session, the GPU lock held for the whole pair - C22(2) single-holder met).
- **Binary stamps (C15 flag-absent null):** wheel_md5 `7561f76800808802b65e8e639e4d7b42` (the banked r454-g10 wheel, built at main `5708a002`), probe md5 `88b4a080791dde684dd0b4af1a1fc522` (the board's r452_decode_probe.py), R70_EXPECTED_SO_MD5 matches the wheel, R442-LIBRARY status PROVEN, R70_ENGINE_CHANGE=NONE, wrapper OFF (MLX_ROCM_F32_LOGITS null), R446_DECODE=1 (the board's decode estimator), R70_REPS=6 with cold_excluded=1 (5 steady reps), gen_tokens=512, model <HOME>/models/Phi-4-mini-instruct-q8full (8-bit), opt-out arm env MLX_QMV_NO_WIDE=1 (the wide route's own kill switch, qmm.hip:4726-4728).
- **Manifest:** `md5sum -c MANIFEST.md` = all six files OK, run this turn.
- **Arithmetic, recomputed by me from the raw per-rep lines (steady reps 1-5, cold rep excluded):**
  - untreated (wide ON): mean **72.748710** tok/s, sample sd 0.022957, SEM 0.010267, three-SE **0.030801** tok/s (per-rep 72.7755 / 72.7458 / 72.7642 / 72.7155 / 72.7426).
  - opt-out (MLX_QMV_NO_WIDE=1): mean **62.939994** tok/s (per-rep 63.0148 / 62.8529 / 63.0285 / 62.9591 / 62.8447).
  - delta = **9.808716** tok/s = **318x the three-SE bar** (955x the one-SEM).
  - slowdown on the fallback basis = 9.808716/62.939994 = **15.58 per cent**, inside the +14-20 per cent the code's own comment documents for the wide route's benefit on dense decode.
  - prompt `959d99f8...` / 978 tokens = the banked phi4 prompt, identical across all 12 reps.
- **Stream identity:** BOTH arms stream_sha `58e53916347f3df2` on every rep - bit-identical. The wide and the fallback route produce the same tokens for this prompt: the wide route is a memory-layout change that is numerically equivalent here, not a value change.
- **Null instruments, named (C15):** per-arm `stream_bank_match=False` and rc=2 are the banked harness defect (dead by construction, the pin field is a one-token identity digest); every per-rep line carries error:null. Not an execution defect.

## 2. The pre-registered branch (C19)

- The discriminating comparison: the same-state repeat (the untreated arm's own three-SE spread, 0.030801 tok/s) vs the treated difference (9.808716 tok/s). The threshold sits between the effect under test and the instrument's own repeat spread.
- Branch 1: a rate change INSIDE the untreated arm's three-SE = the wide route is NOT the executed path. The measured delta is 318x the bar: NOT this branch.
- Branch 2: a slowdown of the order the code's own comment documents (+14-20 per cent) = the route executes and the target stands. Measured 15.58 per cent, inside 14-20: **THIS BRANCH. THE ROUTE EXECUTES; THE TARGET STANDS.**

## 3. Finding (minor, RULING-4500 class)

The doer's headline mixes divisors in one sentence: "955 SEM" (one-SEM based) beside "3-SE 0.030801". One ratio sentence uses one divisor; the gate decision itself uses the three-SE bar and is unaffected (318x on that ruler, 955x on the one-SEM ruler - same verdict either way). Named, not blocking.

## 4. Consequence and the process note

- **Proceed to the R453c round-2 build** per the brief (Gate 0 -> 1 -> 2), one tree per build (C25): the build log must print the single tree's head and the diff's file list, and the base (main `5708a002` + the candidate source r453-tiled-packed) must be verified at the artifact. The graded wheels in this campaign are built from merged main, so a branch-built candidate is not comparable to the board until its base is named and verified.
- **Process note (second mem-soft death):** ticket 4643 completed gate 0b, then died mem-soft at 841 s (7.7 G of the 8 G cap) during the build-tree merge; ticket 4639 died the same way at 7.3 G. The agent-slice memory cap is the recurring killer of the build step, not the GPU. The continuation (ticket 4645) was dispatched with limits.memory_max=16G (accepted by the edge), skips gate 0b (completed and banked here), builds per the brief, then Gate 0 -> 1 -> 2. GPU lock was free at dispatch.
- **C22 head note:** the gate ran on the banked wheel (built at main `5708a002`), a diagnostic on the banked wheel, not a PR-head build. The PR head moved to `39a50e7d` after the gate (see ERRATUM-4506); the counting head is now `39a50e7d`, and the build's base must be verified at its artifact.
