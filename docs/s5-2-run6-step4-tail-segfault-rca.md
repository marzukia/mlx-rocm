# S5-2 run 6, step 4 — the tail-segfault RCA (build-vs-box-state attribution, the open item from run 5b)

Task 4 of RUN 6: attribute the post-decode artifact-tail crash (rc=139, the "27B shadow residual class" P2 terminal finding surfacing on the 9B vehicle in the run-5b fix build) to the **build** (the venv-r5b 2.7-min fix build specifically) or to the **box-state** (the release path on this box-userland). The test isolates the one variable — the release path on/off — across two different builds of the same source path, with the control as the baseline.

## The legs (flock-held, box clean pre/post, no hostprobe)

| leg | lib (md5) | release path | tokens | md5 (first100) | where it ends | rc |
|---|---|---|---|---|---|---|
| SMOKE-AR / B3B (control) | venv-ar `cdb74a5794…` | **OFF** (env unset) | 16 | `3848086972…` | DONE-STATS (clean) | **0** |
| RCA-A (fix build) | venv-r5b `461473a3…` | **ON** (default) | 16 | `3848086972…` (bit-identical) | after MD5, before DONE-STATS (the artifact-tail `np.save`) | **139** |
| RCA-B (control lib) | venv-ar `cdb74a5794…` | **ON** (env=1) | 16 | `3848086972…` (bit-identical) | after MD5, before DONE-STATS (the artifact-tail `np.save`) | **139** |

RCA-A is the run-5b fix build (the `g_release_shadow` default flip) run with its default. RCA-B is the **control** lib (the standing venv-ar `cdb74a5794…`, the same source path, the older 11-27 build) run with `MLX_ROCM_RELEASE_SHADOW=1` to force the same release path on. Both are the 16-token leg on the 4096-token prefill, MTP-OFF (the shared-head load-fault fallback, same as every leg), the `MLX_KQFILE_MMQ_M1=1` path.

## The finding — and the verdict

The release path (ON) **completes the full token leg with a bit-identical md5** (`3848086972…`, the token semantics are untouched by the release path — consistent with the run-5b bit-identical record) **and then segfaults (rc=139) in the post-decode artifact tail** (the `np.save` region, after the MD5 line, before DONE-STATS; no artifacts written). It does so **on both builds**: the run-5b fix build (default-on, RCA-A) and the older control build (env=1, RCA-B). The control with the release path **OFF** (env unset, SMOKE-AR/B3B) **completes clean** (rc=0, DONE-STATS present).

**Verdict: BOX-STATE, not build-specific.** The crash is carried by the **release path itself on this box-userland**, not by the venv-r5b build in particular: the identical release path (ON) crashes on the older control build (RCA-B) exactly as it does on the fix build (RCA-A), and the same control build completes when the path is OFF. The "fix" — making the release path the default — therefore **does not prevent** the artifact-tail crash; it only changes when the path is taken. The open **build-vs-box-state attribution from run 5b resolves to the release path / box-state**.

Two caveats on the record: (i) the two libs are built at different times (the 11-28 2.7-min fix build vs the 11-27 control build), so "the same source path" is the release *code path* gated by `g_release_shadow`, not a byte-identical lib — but the load-bearing evidence is that the **older control build, with the path forced on, reproduces the exact same rc=139 at the same point**, which rules out the fix build's compilation as the cause. (ii) The crash is a clean SIGSEGV (no Python traceback — it is in the C artifact-tail `np.save`, past the Python-side MD5), so the exact faulting line is not resolved on this data; the attribution is to the release path (ON) on this box-userland, at the artifact tail.

Run hygiene: all three legs are 16-token (the cheapest leg that reaches the artifact tail), flock-held, box clean pre/post (kfd free). The SharedSignalPool teardown warning is the named RUN-7 leak class (non-fatal).
