# S5-2 run 5, step 0 — state recovery (per the landing ruling's binding note (b))

t3629 (13:34:29Z → 17:35:25Z, wall 14385 s, the runtime-max backstop, $1.85, 336 turns) was killed mid tooling with ZERO per-step commits on `s5-2-run5-sync-fix` — the state lived in the box tree + the transcript, not the mirror (the wall incident, on the record). This step-0 commit restores the state to the mirror so the per-step-commit pattern resumes from here: the mechanism-census surface (as-run, byte-identical to the box), the WIP diff of record, and the box-state ledger at the kill.

## Box-state ledger (verified at the kill + at landing 18:0xZ)

- Tree `/home/guest/build-p2seq` @ `b9cb137` left in the **B3-bisect state**: modified = `mlx/backend/rocm/allocator.cpp`, `mlx/backend/rocm/allocator.h`, `mlx/backend/rocm/quantized/kquant_file_gemm.hip`, `mlx/io/gguf_quants.cpp`; `mmq`/`qmm` reverted to HEAD (bisect step 2); `allocator.cpp.orig` + `build-p2seq.nohup` present (untracked). The pre-run state (the run-4 SoT: C1 applied, C2 reverted) is NOT the kill state — the bisection consumed it; the WIP diff of record (below) is the recovery basis for a clean tree.
- venvs: `venv-ar` (`cdb74a5794…`, the control SoT) UNTOUCHED and validated (it ran the census legs); `venv-r5probe` exists (the probe-wheel build, crash class — do not reuse without the smoke gate); `wheelout-r5probe` = the build dir.
- Census data of record: the box dir holds the per-call host logs (stock 7.3 MB, shadow 8.5 MB) + the stats; banked copy on hydrogen at `/home/jimmy/s52r5-data` (16 MB, landing-verified).
- GPU state at landing: lock FREE, VRAM 0%, no orphan procs — the detached shadow census (started 17:33Z, flock-held, timeout 1500 s) SURVIVED the kill and completed at ~17:38Z (md5 gate PASS, wall reproduced) before self-releasing; this is the detached-final-session pattern paying out a third time (after the run-1 final session).

## WIP diff of record (`scripts/s52r5-wip-diff.patch`, 104 KB, saved 14:20Z by the run)

The box tree carried UNCOMMITTED WIP (11 files) that the run discovered mid-flight: it is the exact delta between the clean `b9cb137` tree and the state the `venv-ar` control wheel was built from (the `venv-ar` build consumed the WIP kquant + the gguf Q2_K bsize relaxation + the pre-venv-ar qmm/mmq era code). The WIP state is the probe-build breaker (the decode-start crash class, step 1) and the vehicle-requirement (the B3 bisect showed the vehicle needs the kquant WIP). Recovery recipe: `git apply` the WIP diff onto a clean `b9cb137` tree to restore the `venv-ar`-equivalent source state; the Nov-28 delta suspects (the `mmq_q2k_file` hook era, the kquant Nov-28 hunk) are named in step 1.

## The mechanism-census surface (as-run, persona-scrubbed)

- `scripts/s52r5-hostprobe.c` — the extended `LD_PRELOAD` pure-logging interposer: the run-4 7-entry surface + per-stream state at every `hipDeviceSynchronize` (`dqs` lines: default-stream state + pending-tracked-stream count), the dlopen-fallback symbol resolve (the run-4 fix, RTLD_NEXT unbound during runtime init), the hip-enum kind table (HostToHost=0/HostToDevice=1/DeviceToHost=2/DeviceToDevice=3/Default=4), the `hipStreamCreateWithPriority` interpose (census-4 fix), the blocking-copy nesting guard. Neutrality verified in-session (CAL-A/CAL-B bit-identical, the run-4 pattern).
- `scripts/s52r5-attr.py` — the attribution over the interposer log (slow-sync pending-state census, async-copy adjacency, top pending streams).
- `scripts/s52r5-mech.sh` / `scripts/s52r5-mech-shadow.sh` — the one-session leg scripts (flock-held, timeout 1500 s, stock vs `MLX_ROCM_RELEASE_SHADOW=1`), as-run.

The census data (per-call host logs) is NOT committed (16 MB) — it is banked at `/home/jimmy/s52r5-data`; the analysis of record is step 2.
