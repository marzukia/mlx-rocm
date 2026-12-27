# R59 free qmm.hip code read

Scope: source read only. No build, candidate retest, PR, answer-key change, or engine change in this step.

## Four commits since the board-wheel source

The board-wheel source is `6312ad6` with library MD5 `7f741814096164ab1883328c11882965`. The four later commits under `mlx/backend/rocm` all touch `mlx/backend/rocm/quantized/qmm.hip`:

- `874711f` adds `if (Mrun == 420) return false;` in `qmm_prefill_use_wmma` and adds `|| Mrun == 420` to the dequant/rocBLAS condition. This is the exact-420 dequant route. It does not name 977.
- `31b6741` changes those two 420 guards to 419 because `generate_step` prefills N-1 rows. The 420-token prompt therefore reaches QMM as `Mrun=419`. This is the corrected prefill-row guard. It does not name 977.
- `d757a28` inserts `if (Mrun == 977) return true;` at the start of `qmm_prefill_use_wmma`, currently `mlx/backend/rocm/quantized/qmm.hip:3849-3850`. A 978-token prompt reaches QMM as `Mrun=977`; this early return selects WMMA before the dequant/rocBLAS route and is the guard that keeps that prefill out of the dequant-cache route.
- `94b0193` changes the 419 early return from `false` to `true`, selecting WMMA for the one-wheel 419 experiment. The dequant condition also retains `|| Mrun == 419` at current `qmm.hip:4131`. This commit changes the 419 experiment, not the 977 guard.

The current 977 early return is therefore the first route decision to inspect. The nearest-M map is downstream of it and cannot override it. The 419 dequant-condition exception is downstream of the WMMA branch and likewise cannot make the 977 shape enter the cache.

## Why the missing stats line is not merely a verbose gate

`dequant_cache_stats_dump()` prints `[qmm-dcache-stats]` at `qmm.hip:930-941`. Its `std::atexit(dequant_cache_stats_dump)` registration is inside `dequant_cache_max_bytes()` at `qmm.hip:1003-1043`. That function is called by the dequant/rocBLAS path at `qmm.hip:4214-4215`. The WMMA early return bypasses that path before cache initialization.

`MLX_ROCM_QMM_PATH_TRACE` gates the separate `[qmm-path]` messages at `qmm.hip:3879`, `:3884`, `:4063`, `:4147`, and `:4430`; it does not gate the exit stats dump. The cache lookup and insertion counters are at `qmm.hip:4214-4339`. Thus an absent stats line can accompany a bypassed dequant route, but the counters and cache byte counts, not the log line alone, decide whether the cache engaged.

The R58 raw arms have zero per-rep hits and inserts and `cache_after_bytes=1231059512`, while the graded bank has `hits=125`, `inserts=125`, and `cache_bytes_peak=6272581632`. Cloudy’s ruling identifies both R58 arms as outside the graded state. This read does not re-label those walls as a GQA speed result.

## Discriminating prediction

Reverting only the `Mrun == 977` early WMMA guard should restore the dequant/rocBLAS route for the 978-token prompt. The first rep should print `[qmm-dcache-stats]` with `inserts=125`, `insert_bytes=6272581632`, and `cache_bytes_peak=6272581632`; steady reps should print `hits=125` with `inserts=0`. The path counters should leave `qmm:WMMA` for the dequant/pipe family, and the steady median should move toward `155.2205 ms` within the `5.45 ms` band. If the stats line were only an env/verbose artifact, those counter and cache-byte changes would not follow the guard revert.

Cloudy’s R59 control gate remains the arbiter: board-source library MD5 `7f741814096164ab1883328c11882965`, five phi4 reps, steady median inside `155.2205 +/- 5.45 ms`, per-rep `hits=125`, and dcache stats present.
