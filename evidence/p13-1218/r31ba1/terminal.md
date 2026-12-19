# ROUND 31b terminal

Provenance: wheel_so_md5=7f741814096164ab1883328c11882965; pin=default; full_prompt_sha256=959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da; arms=7; reps=42; rounds=3.
READ: UNNAMED; slow threshold=250.0 ms; arm tolerance=20 tokens.
ARM N=380 n=6 median_ms=241.473643 spread_ms=9.115377 evictions=[0, 0, 0, 0, 0, 0] state_diverged=False.
ARM N=400 n=6 median_ms=264.164509 spread_ms=4.342770 evictions=[0, 0, 0, 0, 0, 0] state_diverged=False.
ARM N=420 n=6 median_ms=265.615270 spread_ms=1.075223 evictions=[0, 0, 0, 0, 0, 0] state_diverged=False.
ARM N=440 n=6 median_ms=266.468836 spread_ms=0.628651 evictions=[0, 0, 0, 0, 0, 0] state_diverged=False.
ARM N=460 n=6 median_ms=282.414048 spread_ms=0.560390 evictions=[0, 0, 0, 0, 0, 0] state_diverged=False.
ARM N=470 n=6 median_ms=283.138884 spread_ms=0.543860 evictions=[0, 0, 0, 0, 0, 0] state_diverged=False.
ARM N=480 n=6 median_ms=283.585170 spread_ms=0.221690 evictions=[0, 0, 0, 0, 0, 0] state_diverged=False.
TRANSITIONS [{"from_N":380,"to_N":400,"from_ms":241.47364310920238,"to_ms":264.1645089024678},{"from_N":490,"to_N":610,"from_ms":284.08355254214257,"to_ms":108.10503852553666}]
No anchor percentage is computed here; Cloudy computes percentages against the frozen pins.

BANK CORRECTION (file-only, 2026-12-19): the tracked manifest heading is corrected to ROUND 31b. The same-session anchor gate passes: steady discarded N=978 warmup rep 2 is 152.546769 ms versus the frozen 155.2205 ms reference, delta -2.673731 ms, within the 5.45 ms gate. The output-pin gate matches, all 42 measured reps are present, and no arm state diverged. The measured read remains UNNAMED.
