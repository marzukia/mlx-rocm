# R270 resident-process control terminal

R269-HOST host=<HOST>
R269-DEVICE index=0 name=AMD Radeon RX 9070 XT device_id=0x7550 guid=36626 gfx=gfx1201
R269-DEVICE-CHECKSUM algorithm=md5 canonical=AMD Radeon RX 9070 XT|0x7550|36626|gfx1201 checksum=e1c98196a8bdbab5949d024884e61b58
CONFIGURATION brief_md5=09b37201f9ff3b66d1a1b9be1ea8ac07; wheel_so_md5=2c9dfd4e5611b5defd39e3d745d4c95d; releases=1,0,0,1,1,0; cold_excluded=1.
SESSION active_card_elapsed_s=42 run_rc=0.
HARNESS=R269 identity_run graded window; WINDOW=ten repetitions with cold excluded; percentages=not_computed.

PROCESS pid=p1 arm=OLD release=1 wheel_so_md5=2c9dfd4e5611b5defd39e3d745d4c95d prompt_tokens=978 median_ms=141.284149 spread_ms=22.073365 output_digest=adc48af7fc0a03dc61fd2322b23ee53bd6b0a3f47bb8be235a6fc271d7e83c15 complete_process=true valid=true rc=0.
PROCESS pid=p2 arm=FIXED release=0 wheel_so_md5=2c9dfd4e5611b5defd39e3d745d4c95d prompt_tokens=978 median_ms=131.478285 spread_ms=3.592752 output_digest=adc48af7fc0a03dc61fd2322b23ee53bd6b0a3f47bb8be235a6fc271d7e83c15 complete_process=true valid=true rc=0.
PROCESS pid=p3 arm=FIXED release=0 wheel_so_md5=2c9dfd4e5611b5defd39e3d745d4c95d prompt_tokens=978 median_ms=132.221201 spread_ms=4.238915 output_digest=adc48af7fc0a03dc61fd2322b23ee53bd6b0a3f47bb8be235a6fc271d7e83c15 complete_process=true valid=true rc=0.
PROCESS pid=p4 arm=OLD release=1 wheel_so_md5=2c9dfd4e5611b5defd39e3d745d4c95d prompt_tokens=978 median_ms=136.451189 spread_ms=13.985494 output_digest=adc48af7fc0a03dc61fd2322b23ee53bd6b0a3f47bb8be235a6fc271d7e83c15 complete_process=true valid=true rc=0.
PROCESS pid=p5 arm=OLD release=1 wheel_so_md5=2c9dfd4e5611b5defd39e3d745d4c95d prompt_tokens=978 median_ms=137.198164 spread_ms=12.347183 output_digest=adc48af7fc0a03dc61fd2322b23ee53bd6b0a3f47bb8be235a6fc271d7e83c15 complete_process=true valid=true rc=0.
PROCESS pid=p6 arm=FIXED release=0 wheel_so_md5=2c9dfd4e5611b5defd39e3d745d4c95d prompt_tokens=978 median_ms=131.687882 spread_ms=2.921030 output_digest=adc48af7fc0a03dc61fd2322b23ee53bd6b0a3f47bb8be235a6fc271d7e83c15 complete_process=true valid=true rc=0.
R270-READ clean_old_median_ms=139.287200 old_median_ms=137.198164 old_delta_ms=-2.089036 old_pooled_median_ms=137.782590 clean_fixed_median_ms=132.597200 fixed_median_ms=131.687882 fixed_delta_ms=-0.909318 fixed_pooled_median_ms=131.830713 reproduction_band_ms=4.030000 read=SESSION_DRIFT status=SESSION_DRIFT.
R270-RESIDENT {"pid":2931917,"requested_bytes":209178624,"script":"/var/tmp/r270-live-068422ca/scripts/r270_resident.py","start_iso":"2026-12-23T22:38:08Z","stop_iso":"2026-12-23T22:38:50Z","venv":"<HOME>/.venvs/mlx-rocm-p13/bin/python"}.
R270-HOLDER resident_present=true after_teardown_clear=true snapshots=[{"holders":[{"cmdline":"<HOME>/.venvs/mlx-rocm-p13/bin/python /var/tmp/r270-live-068422ca/scripts/r270_resident.py ","owner":"<OPERATOR>","pid":2931917}],"phase":"phase=before","vram_free_bytes":16585240576,"vram_total_bytes":17095983104,"vram_used_bytes":510742528},{"holders":[{"cmdline":"<HOME>/.venvs/mlx-rocm-p13/bin/python /var/tmp/r270-live-068422ca/scripts/r270_resident.py ","owner":"<OPERATOR>","pid":2931917}],"phase":"phase=after","vram_free_bytes":16676151296,"vram_total_bytes":17095983104,"vram_used_bytes":419831808},{"holders":[],"phase":"phase=after_teardown","vram_free_bytes":17034584064,"vram_total_bytes":17095983104,"vram_used_bytes":61399040}].
IDENTITY status=PASS digests=["adc48af7fc0a03dc61fd2322b23ee53bd6b0a3f47bb8be235a6fc271d7e83c15"].
TERMINAL run_rc=0; milliseconds_primary=true; percentages=not_computed; build_comparison=not_computed.
