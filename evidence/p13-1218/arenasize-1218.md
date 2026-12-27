# Arena sizing arithmetic (cloudy 17:18Z item 6, printed before any fix build, 12-18)

No GPU. Every input is measured (the a4 session, the r3a1 session, rocm-smi). No estimate except where labelled. The question: how big may the DecodeArena be, and in which arming shape, before the fix build re-creates the a3/a4 overflow ("a fix that re-creates the overflow is not a fix").

## Provenance

- Card: RX 9070 XT (gfx1201), rocm-smi total HBM 17,095,983,104 B = 17.09 GB (15.92 GiB).
- a4 session (16:17:32, wheel 0.32.3.dev20261218+0d314f05, so md5 5f89856f, p13 venv): the base arms (phi4, l31) + the 4 GB arena cap arms. The alloc-stats + dcache counters per face below are from this session.
- r3a1 session (the A arm, wheel 0.32.3.dev20261218+33ece732, so md5 95d4361d): the per-step working set D = 3.82 MB/step (the B-HW high_water 4,007,936 B, constant across 10 steps, zero overflow on the 512 MB window).
- The a4 cap arm corroborates the added-reservation model: active_cache_peak 15.13 GB (the 14.53 GB cap + ~0.6 GB partial arena), then the 2.46 GB prefill intermediate (2,458,386,432 B) fails, "HBM full after cache reclaim", HSA MemoryRegion::BlockAllocator::alloc failed.

## The budget (measured, a4 session)

| Item | phi4-mini (q8full) | llama31-8b (4bit) | Source |
|---|---|---|---|
| Card HBM total | 17.09 GB | 17.09 GB | rocm-smi |
| Base working set at the 85% cap | 14.53 GB (14,526,734,648) | 14.53 GB (14,529,259,344) | a4 base arms, active_cache_peak |
| Weights | 3.9 GB | ~5.0 GB | model dir on disk / residual |
| Dequant cache (the 85% HBM-fraction cap) | 6.44 GB (6,442,450,944) | 8.71 GB (8,707,375,104) | a4 dcache counters |
| KV + intermediates + other (residual) | 4.19 GB | 0.82 GB | 14.53 - weights - dcache |
| Prefill peak (the transient intermediate) | 2.46 GB (2,458,386,432) | 4.29 GB (4,293,379,584) | a4 cap arm failed alloc / FLOOR-FROZEN |
| Per-step decode working set | 3.82 MB (4,007,936, constant) | same class (unmeasured on this wheel, stated) | r3a1 B-HW |
| Headroom above the cap | 2.56 GB | 2.56 GB | 17.09 - 14.53 |

The dcache cap is the dominant term of the cap working set (6.44 GB / 8.71 GB). The base arms already run at the 85% cap (14.53 GB, malloc_failures=0, cache_reclaimed 2.55 GB on phi4). The arena is an added reservation (the a4 cap arm: 14.53 + ~0.6 partial arena = 15.13 GB peak). The only headroom for an arena is the 2.56 GB above the cap.

## Shape 1: arena armed before prefill (the a3/a4 shape)

The floor freezes at the prefill peak. The window = A - peak. The HBM limit: 14.53 + A <= 17.09, so A <= 2.56 GB.

- l31: the 4.29 GB peak > the 2.56 GB max. The window is 0 for any feasible A. The measured a4 l31 shape confirms: FLOOR-FROZEN high_water 4,293,379,584 (the arena filled to ~100% of the 4 GB window), then the 2048-byte decode class overflows to the normal pool and throws "HBM full after cache reclaim". INFEASIBLE.
- phi4: the 2.46 GB peak leaves A = 2.56 GB -> window 0.10 GB vs the 3.82 MB need (96 MB of slack). It fits numerically, but the window is one prefill-peak measurement from zero, and the a4 cap arm shows the 4 GB arena already overflows the card (18.53 GB). MARGINAL AT BEST.
- The a3 shape (64 MB arena) is the same class: the floor freezes at capacity, the window is 0, every per-step alloc overflows to the HBM-full normal pool, the 128-byte class throws.

Conclusion: the a3/a4 defect shapes are an arming/sizing defect (the pre-load arming lets the prefill peak consume the window), not an HBM defect of the arena concept.

## Shape 2: arena armed after prefill (the a5/C shape, the floor = 0 at the decode start)

The prefill peak (2.46 / 4.29 GB) is transient and freed before the arena arms. The need is the per-step working set: 3.82 MB (measured, constant across 10 steps).

| Arena window | Total HBM | % of card | Margin | Status |
|---|---|---|---|---|
| 512 MB (the C shape) | 15.04 GB | 87.4% | 2.05 GB | MEASURED SAFE (the C arm mallocs succeed; the failure is the spin, not an allocation) |
| 1 GB | 15.53 GB | 90.9% | 1.56 GB | fits |
| 2 GB | 16.53 GB | 96.7% | 0.56 GB | fits |
| 2.56 GB | 17.09 GB | 100% | 0 | hard limit |

The 512 MB window carries 133x the measured per-step need (3.82 MB).

## Verdict (the gate for the fix build)

1. The base arms run at the 85% cap (14.53 GB, both faces). The arena is an added reservation. The headroom above the cap is 2.56 GB.
2. Pre-prefill arming is infeasible on l31 (window 0) and marginal on phi4 (window 0.10 GB). Do not build the fix around it.
3. Post-prefill arming (the C shape, the floor 0 at the decode start) is HBM-safe for any window <= 2.56 GB. The 512 MB window is measured safe; 1-2 GB fit with 0.56-1.56 GB of margin (headroom for larger faces or longer contexts).
4. The (d) fix (the event wait under capture: the skip / the capture-aware branch / the end-record completion, his pick) does not change the sizing. It fixes the spin class, not the allocation class. "A fix that re-creates the overflow is not a fix": the overflow is only re-created by the pre-load arming. The fix build keeps the post-prefill arming.
5. Fix-build arena spec: armed after prefill, the 512 MB window (the measured class), configurable to 2 GB.
6. Caveat: the sizing holds for the current dcache policy (the 85% HBM-fraction cap). A dcache cap change moves the headroom; re-run this arithmetic before any such change.
