# R72 proof attempt 1 terminal

STATUS: INSTRUMENT_FAIL_PROBE_COUNTER_MAP. Session 2026-12-20T05:51:06Z to 05:51:13Z, elapsed 7 s. No model gate verdict and no wall was scored.

- Phi4 board arm: rc=0, elapsed 6 s.
- Phi4 candidate arm: rc=1, elapsed 1 s; the probe failed before writing a payload.
- Gate stop: rc=1, elapsed 1 s. The error was `AttributeError: type object 'CounterLayout' has no attribute 'evictions'` in the fallback counter map.
- Correction: the fallback now maps `evictions` to `lru_evictions`, `cache_peak` to `cache_bytes_peak`, and `cap` to `max_bytes_effective`. Attempt 2 uses the corrected probe.

No PR, answer-key change, precision move, anchor change, vLLM touch, or G3 run.
