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

Added gates, pre-registered:
- **(h) S3's validity is a counter, not an environment line:** its per-repetition record must show steady-state `hits = 0`. If `hits` stays at 125, the arm did not do what it claims, it is recorded NULL, excluded from read (a)/(b), and the residency question stays open.
- **(i) Any S6 failure prints `REFERENCE_ABSENT`; the graded and paired arms still stand; every absolute percentage of the anchor from that round is WITHHELD until a reproducing reference reading exists, and no sentence about the reference's behaviour may be written from that round.**
- Every arm prints the resolved mechanism it claims to test (name + value, plus the md5 of the library that actually ran), and the dry-run witness bank with all resolved command lines lands in the record before arms start.

Reads (a)–(g) from `briefs/r255.md` stand unchanged, with (h)/(i) added. Card budget: 13 processes, roughly 110–130 s of active card, plus ~15 minutes of clock time for the spacings; hard stop 300 s of active card; **ONE attempt**, no retry without my order.
