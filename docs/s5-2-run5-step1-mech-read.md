# S5-2 run 5, step 1 — the code-first mechanism read (gate 1), the crash disambiguation, and the bisection state

Scope: gate 1 of the fix-leg ruling — name the exact fix from the source (the existing delivery path ONLY, no new kernel family). The read ran 13:38Z–15:35Z on the box tree, interleaved with the WIP-crash disambiguation (14:11Z–16:50Z) and the bisection (16:50Z–17:33Z). The leg was wall-killed (17:35:25Z) before the exact fix was finalized; the read SUBSTANTIALLY COMPLETES with the named candidates on the record below, and the census (step 2) carries the measurement side.

## The per-op delivery path (the read, 13:38Z–15:23Z)

- The decode step performs **408 reads/step** through the `raw_ptr()` VRAM path (sizes 8/16/32 KB; each read = a fresh `hipHostMalloc` + a blocking D2H + an H2D flush, in BOTH arms). This is the per-op staging the run-4 gate (b) named as "carried inside the device-sync wait" — the read localizes it to the `raw_ptr()` path (the probe-perturbation finding, on the record: the census reader must not touch the delivery path it observes — the interposer is pure-logging for this reason).
- The delivery path in the WIP tree (the `venv-ar`-equivalent state) carries **T3434 release-on-completion + the per-chunk KFD completion-event retirement** — the existing-path mechanism candidates named in the ruling (device-resident weight path / batched sync / async delivery without the per-op completion dependency) all map onto this path: the per-op completion dependency is the managed-mapping completion that the device-sync waits on.
- The census discriminates the remaining open question (the dq discriminator): at the slow in-step syncs, is the pending work on the DEFAULT stream or on a leaked per-chunk copy stream — step 2 answers it from the census data (a single tracked stream, not the default, not the async-copy streams).

## The WIP-crash disambiguation (14:11Z–16:50Z, the wall consumer)

The probe builds repeatedly crashed at decode start (near-null deref `0x110`/`0x1` at the same code offset; dmesg + disassembly: a heap corruption in `eval_impl` at the shared_ptr of a corrupted event; a host-visible sentinel buffer with `data=0x20` triggering an H2D write to an invalid device address). The disambiguation chain, on the record:

1. The probe wheel (built from the WIP tree + the probe) crashed → was it the probe? (14:11Z)
2. Same lib WITHOUT the probe also crashed at prefill → the tree state is the suspect (14:20Z)
3. The clean control (`venv-ar` `cdb74a5794…`) with the same run: first try crashed (14:20Z, transient box state), retry PASSED (p50 in the 2656.6 ms class, md5 gate) → **the box is EXONERATED, the WIP state is the breaker** (14:38Z, 16:07Z)
4. The crash is REPRODUCIBLE in the WIP-built wheels; the mechanism = the sentinel-buffer H2D-to-invalid-device-address (16:08Z)
5. The WIP state is DEFINITIVELY the breaker (the no-probe WIP build crashes) (16:22Z)

## The bisection state at the kill (16:32Z–17:33Z)

- Bisect 1: `kquant_file_gemm` → HEAD (16:32Z) — the vehicle still required the kquant WIP (the Q2_K path), so this alone did not restore a clean vehicle (16:34Z).
- Bisect 2: `mmq`×5 → HEAD (16:42Z).
- **B3 minimal vehicle at the kill: qmm=HEAD, kquant WIP without the `mmq` hook, mmq=HEAD** (16:50Z) — the B3 test was in flight when the wall fired; its result is on the box (not banked — the B3 leg log is a named residue of the kill).
- The `mmq_q2k_file` hook: the WIP `mmq.hip` called it but it was DEFINED in the `qmm.hip` WIP section (a symbol collision found mid-bisect, 15:21Z–15:35Z); the qmm WIP hunks are pre-`venv-ar` era (15:35Z).

## Gate 1 status at the kill

The read names the per-op delivery path (the `raw_ptr()` 408-reads/step staging) and the existing-path completion mechanism (the T3434 release-on-completion + per-chunk KFD event retirement), and the census (step 2) localizes the slow-sync wait to a single tracked stream. The EXACT fix (which of the named candidates, where in the tree) was being finalized against the allocator's shadow semantics at the kill (17:32Z–17:35Z) — the named residue of this leg, and the first item of RUN-5b per the landing ruling.
