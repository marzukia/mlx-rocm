# R258c revised zero-card counter read

Status: COMPLETE. No card or build was run for this read.

Definitions from candidate source qmm.hip: cache_bytes_peak is the high-water sum of resident entry bytes, updated at 4448-4449 and 4489-4490. max_bytes_effective is the initial cap selected at first use and assigned at 1043. effective_cap is the mutable grown cap defined at 986-988 and changed by dequant_cache_cap_grow at 1000-1010. peak_after_bytes is the probe's allocator high-water sample from mx.get_peak_memory at r115_probe.py:473; it is not cache_bytes_peak.

Counter semantics: hits, inserts, and lru_evictions are cumulative process counters in the struct at qmm.hip:908-928 and are dumped at process exit at 937-950. The probe computes per-repetition hits and inserts as after-minus-before deltas at r115_probe.py:457-462 and computes evictions the same way. The whole-process dump and the steady-window deltas must be quoted beside each other, never one alone.

Whole-process witness from R257-BASELINE: hits=1250, inserts=253, lru_evictions=253, cache_bytes_peak=8638169088, max_bytes_effective=3107979264, effective_cap=8589934592, resident_entries=0 at exit. This is cumulative process history, not a steady-window delta.

Discriminating prediction for R258b: with MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES=6272581632, effective_cap must remain 6272581632 in every repetition because the environment override returns at qmm.hip:1001-1002. If peak_after_bytes still rises by approximately 1.3 GB between repetitions 2 and 3 while effective_cap is unchanged, the footprint rise is caused by insertion and eviction dynamics rather than cap growth. If effective_cap grows beyond 6272581632, the override failed and the arm is NULL with the counters named.
