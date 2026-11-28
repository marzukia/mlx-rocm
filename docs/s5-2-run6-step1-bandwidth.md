# S5-2 run 6, step 1 — the local bandwidth floor (this box, this userland)

Task 1 of RUN 6: a pure-copy bandwidth microbenchmark on THIS box / this userland, per the t2199 M=1-class method (D2D read+write, plus H2D / D2H where the class applies). The point of the task is to establish the local floor as the % basis for the base-GEMM efficiency (step 3): the 631.8 GB/s on the lane record is the neon-LANE floor from a DIFFERENT box-userland and must not appear as a % basis in this leg.

## Method

`scripts/s52r6-bwbench.py`: a 512 MB buffer (saturates HBM and the PCIe link; well under the 14.53 GB cap), 15 timed iterations after a 3-iteration warmup, on the pinned dGPU (`HIP_VISIBLE_DEVICES=0`, gfx1201 = the 16 GB card, not the APU). Conventions (recorded): D2D copy BW = 2N/time (a copy reads N and writes N = 2N of memory traffic; `a * 2.0` is the same memory traffic as a pure copy with a trivial per-element compute, since `mlx.core.array` has no `.copy()` method on this build); READ BW = N/time (a `mx.sum` over the buffer reads N, writes a small accumulator); H2D / D2H BW = N/time (one-way across the PCIe link).

## The local floor (this box / this userland, dGPU = RX 9070 XT / gfx1201)

| direction | GB/s | class |
|---|---|---|
| D2D copy | **573.65** | read+write (2N); the HBM floor |
| READ (sum) | **579.40** | read-only (N); the weight-streaming proxy |
| H2D | 22.21 | one-way across the PCIe link |
| D2H | 17.39 | one-way across the PCIe link |

The D2D copy floor (573.65 GB/s) is in the same class as the neon-LANE 631.8 GB/s but is the value measured on THIS box / this userland, so it is the correct basis for this leg's percentages. The READ floor (579.40 GB/s) is the weight-streaming proxy used for the base-GEMM efficiency (step 3): a GEMM at M=1 is read-dominated (it streams the quantized weight matrix and writes a single output row), so the READ BW is the relevant floor. The H2D / D2H (22 / 17 GB/s) are the PCIe-link class, an order of magnitude below HBM as expected for a PCIe 4.0 x16 link. The floor was measured at the sustained-compute clock (a ~30 s D2D load holds the dGPU at the level-1 sclk, ~2.6 GHz, per the pre-leg probe, step 2), so it is the boost-class floor; the base-GEMM efficiency % is framed at the measured in-run decode clock state (step 2), not at this floor.

Run hygiene: the leg exits RC=0; the `SharedSignalPool ... 2520 Signals leaked` teardown warning is the named RUN-7 leak class (non-fatal, on the record); the box is clean post-leg (kfd free, VRAM 0). The in-session re-measurement (the master session, task 1) is expected to agree with this standalone value and is recorded there.
