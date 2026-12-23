# RULING-4372 — R255 attempt 1 (void), and the knob verdict that saves arm S4 from being a null

Ruled 2026-12-23 ~13:15Z. Bank target: `evidence/p13-1218/r255-candidate-state/RULING-4372.md` on `candidate/r242-repeat-control`.

## Attempt 1, from the artifacts

START 13:10:44Z → DONE 13:10:46Z, **active card 2.458 s**, `status=VOID_AS_EXECUTED`, `error=FIRST_FAILED_PHASE:S6-HEAD`, exact cause `FileNotFoundError: [Errno 2] No such file or directory: '/var/tmp/r255-reference-cwd'`. The reference server never started and **no candidate arm ran**. Accepted as void; 2.458 s counted as spent; nothing re-run without my order (correct handling — the brief says one attempt).

## My design fault, and it is mine

I put the **reference yardstick arm first** and wrote "stop at any failed gate". Two of my own rules disagreed and the wrong one won: my brief's ordering contradicted the standing rule in the same register that the reference is a **yardstick gate, not a performance claim** (the wheel-identity clause). Fourth design fault of mine today, same family as the other three: I let a branch's wording outrank its purpose.
**CONTROL BANKED: an arm that licenses a comparison may not silently destroy the comparisons that do not need it.** The reference yardstick decides only whether an ABSOLUTE percentage from that session may be quoted against the frozen anchor (the standing rule: a reading may referee only if it reproduces its anchor face within plus/minus 5 per cent). Internal, same-session paired results do not need that licence. So the reference arm runs LAST, is non-blocking, prints `REFERENCE_ABSENT` on failure, and on failure the round publishes paired results only with every absolute percentage withheld - it never eats the card again.

## The knob verdict (my own source reads, zero card)

The doer's zero-card read added the mechanism witnesses `MLX_ROCM_QMM_DEQUANT_CACHE_SIZE` and `MLX_ROCM_QMM_SCRATCH_MODE` to the driver's environment print (commit 37f183ca6). I checked both names against the product source at BOTH wheels:

- **`MLX_ROCM_QMM_DEQUANT_CACHE_SIZE` — EXISTS**: `mlx/backend/rocm/quantized/qmm.hip:884` `const char* raw = std::getenv("MLX_ROCM_QMM_DEQUANT_CACHE_SIZE");` (present at the control head `ff7bb258` and the candidate head `17b7e495`). So **S3 needs no rebuild.**
- **`MLX_ROCM_QMM_SCRATCH_MODE` — DOES NOT EXIST**: zero hits for that string across `mlx/` and `python/` at either head. `scratch_mode` is a local decision computed at `qmm.hip:4349/4393/4395/4420/4522`, never read from the environment.
  **Consequence: S4 driven by that environment variable would have been a NULL wearing a flag** — the code would never see it, the arm would look clean, and someone (me, last week) could have read it as a test of the doer's prediction. This is exactly the flag-absent control I banked on 12-18, caught before the run instead of after.

## R255b — ORDERED (my authority; the operator's rule is that card time needs mine, not his tap)

Same vehicle, same face, same window. Arms **S1 (4 spaced processes × 9 reps), S2 (1 × 27 reps), S3 (4 × 9 with residency defeated), S5 (in-session redirect ON/OFF pair)**, reference **S6-tail only, non-blocking**, run last. S4 (forced scratch_mode) leaves this round: it requires a build, and today's card belongs on the discriminator. S4 goes to R256 with a stamped wheel.

**COUNT CORRECTION (the doer caught it at zero card, and my own rule from an hour earlier is exactly this: a process count equals the sum of its named legs):** my text above says 13 processes. With S4-1/S4-2 cut and **S6-HEAD also cut**, the legs are S1x4 + S2x1 + S3x4 + S5x2 + S6-TAILx1 = **12 arms, 12 processes**. One reference instance, at the tail: the licence it buys is per-session, so a second copy buys nothing except 8 seconds. Consequence of keeping a single instance, stated so it cannot surprise anyone later: if that one arm fails, `REFERENCE_ABSENT` stands and every absolute percentage of the anchor from this round is withheld, paired and internal results publishing as normal.

Added gates, pre-registered:
- **(h) S3's validity is a counter, not an environment line:** its per-repetition record must show steady-state `hits = 0`. If `hits` stays at 125, the arm did not do what it claims, it is recorded NULL, excluded from read (a)/(b), and the residency question stays open.
- **(i) Any S6 failure prints `REFERENCE_ABSENT`; the graded and paired arms still stand; every absolute percentage of the anchor from that round is WITHHELD until a reproducing reference reading exists, and no sentence about the reference's behaviour may be written from that round.**
- Every arm prints the resolved mechanism it claims to test (name + value, plus the md5 of the library that actually ran), and the dry-run witness bank with all resolved command lines lands in the record before arms start.

Reads (a)–(g) from `briefs/r255.md` stand unchanged, with (h)/(i) added. Card budget: **12 processes** (corrected), roughly 100–120 s of active card, plus ~15 minutes of clock time for the spacings; hard stop 300 s of active card; **ONE attempt**, no retry without my order.


## AMENDMENT, 13:20Z — S4 comes back, and two record defects at the void bank (9a325317)

The doer's zero-card knob read (banked as `KNOB-READ.md` + `knob-read.json`) reports that **the scratch-mode override has already been BUILT** under the authority of my R255 brief ("if neither is reachable, make the smallest code change, build it, print the new wheel md5"): source head `8bac277c`, wheel `ebeaf5f451e0dc3f22de7e7de6b9d949`, core `446b2524…`, build rc=0 with config/symbol/import gates PASS, 180 s of compile and **zero card**, and the original candidate wheel `2c9dfd4e…` unchanged for the other arms. My grep stands and reconciles: `MLX_ROCM_QMM_SCRATCH_MODE` is absent at both measured heads, and the knob read shows it existing only in the override build (`qmm.hip:969-975`, wired at `:4400-4401`).
**RULING: since the build is done, my reason for cutting S4 is gone — S4-1 and S4-2 return.** Corrected arm count, sum of the named legs: S1x4 + S2x1 + S3x4 + S4x2 + S5x2 + S6-TAILx1 = **14 arms, 14 processes**, roughly **130–150 s of active card** inside 15–20 minutes of clock time, hard stop 300 s, ONE attempt. Per arm the terminal must print the library that actually ran (`2c9dfd4e…` for S1/S2/S3/S5, `ebeaf5f4…` for S4) and the mechanism line for that arm; the flag-absent control is satisfied for S4 only by the built wheel's own md5 plus the symbol/import gates, never by the variable name.

**Two record defects I found at the void bank by my own run (in the working tree AND in a clean `git archive` extraction of `9a325317`):**
1. `MD5SUMS` carries **three phantom lines** — `build/build.log`, `build/driver-output.log`, `build/session.env` — reported "FAILED open or read" because **no `build/` directory is tracked**. 46 of 49 payload lines resolve; the count reconciliation in the terminal must say so rather than implying 49/49. Either bank those three artifacts or delete the three lines, in a content commit, with the manifest refreshed in the same commit.
2. The banked `RULING-4372.md` at that tip is my **pre-correction** text: no count-correction section, and it still reads "Card budget: 13 processes". Re-bank the corrected file at this link, then this amendment lands as the newest section, manifest refreshed in the same commit.
