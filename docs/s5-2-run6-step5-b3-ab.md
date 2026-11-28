# S5-2 run 6, step 5 — the B3 wheel A/B verdict (B3 `e3ba4145` vs the venv-ar control)

Task 5 of RUN 6: a matched A/B of the B3 wheel (`venv-b3`, the `e3ba4145` wheel) against the venv-ar control (`cdb74a5794`), to settle whether the B3 wheel is usable. Each arm is the 16-token leg on the 4096-token prefill, MTP-OFF (the shared-head load-fault fallback, same as every leg), the `MLX_KQFILE_MMQ_M1=1` path, flock-held, box clean pre/post, no hostprobe. The WIP-SMOKE gate (the 16-token decode-start with the MD5 line present) is applied before any GPU investment in a leg.

## The legs

| leg | venv (lib) | arm | where it ends | md5 (first100) | rc |
|---|---|---|---|---|---|
| SMOKE-B3 / B3A-B3 | venv-b3 `e3ba4145…` | B3 (test) | after `BUILD-OK`, before PREFILL-OK → `free(): invalid pointer` (heap abort) | — (no MD5 reached) | **134** |
| B3A-RETEST | venv-b3 `e3ba4145…` | B3 (test, clean re-run) | at `mx.eval(lr)` (the prefill eval, line 215) → `IndexError: SmallVector out of range` | — (no MD5 reached) | **1** |
| B3B-AR | venv-ar `cdb74a5794…` | control | DONE-STATS (clean) | `3848086972…` (bit-identical) | **0** |

The B3 build (`venv-b3`) failed **twice**, in **two different memory-safety modes**, across two sessions: the master-session leg (`SMOKE-B3`/`B3A-B3`) aborted with `free(): invalid pointer` (a C heap double-free → SIGABRT, rc=134) immediately after `BUILD-OK` (build_wall 0.5 s), before the prefill; the clean re-test (`B3A-RETEST`) threw `IndexError: SmallVector out of range` (a C++ SmallVector bounds error raised as a Python exception, rc=1) at the prefill eval (`mx.eval(lr)`, line 215). Neither reached PREFILL-OK or the MD5 line, so the WIP-SMOKE gate **FAILs** for the B3 arm. The control (`venv-ar`, `cdb74a5794…`) completes the 16-token leg clean (rc=0, MD5 `3848086972…` bit-identical to every other clean leg, DONE-STATS present).

## The verdict

**The B3 wheel (`e3ba4145`) is broken.** It fails the WIP-SMOKE gate reproducibly (2/2 legs), and the two failure modes — a C heap double-free (`free(): invalid pointer` → SIGABRT) and a C++ SmallVector out-of-range (`IndexError`) — are both **memory-safety defects in the prefill** (`mx.eval` of the logit), manifesting non-deterministically (a heap abort in one session, a bounds error in the clean re-run). The control passes. The A/B verdict is unambiguous: **the B3 wheel is not usable; do not ship `e3ba4145`.** The non-determinism of the two failure modes (same wheel, same leg, two sessions → two different memory-safety crashes at the prefill) is the signature of a latent memory-safety bug (a corrupted heap pointer / an out-of-bounds SmallVector access) whose manifestation depends on the run's memory layout, rather than a clean deterministic bug.

## Caveats on the record

(i) The two B3 legs are two *sessions* (the master session and a clean re-test), not a same-session A/B, so the two failure modes are not a same-session before/after — they are two independent reproductions of the same broken wheel. (ii) The crash is at the *prefill* (`mx.eval(lr)`), i.e. before any decode, so the failure is in the logit/eval path of the B3 build, not in the artifact tail (the run-5b/rc=139 class is a *different* failure — the release path on this box, step 4). (iii) The model is the 27B vehicle (the `Qwen3.8-27B-Q2_K-plain.gguf`); the "9B" in the brief is the vehicle shorthand — the legs here and throughout run the 27B Q2_K weights. Run hygiene: all legs flock-held, box clean pre/post (kfd free), the SharedSignalPool teardown warning is the named RUN-7 leak class (non-fatal).
