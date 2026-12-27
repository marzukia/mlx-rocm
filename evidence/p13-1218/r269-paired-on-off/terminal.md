# R269 graded-window release-pair terminal

R269-HOST host=<HOST>
R269-DEVICE index=0 name=AMD Radeon RX 9070 XT device_id=0x7550 guid=36626 gfx=gfx1201
R269-DEVICE-CHECKSUM algorithm=md5 canonical=AMD Radeon RX 9070 XT|0x7550|36626|gfx1201 checksum=e1c98196a8bdbab5949d024884e61b58
CONFIGURATION brief_md5=bcf921200f349361d7a95ba3a9cecafe; wheel_so_md5=2c9dfd4e5611b5defd39e3d745d4c95d; releases=1,0,0,1,1,0; cold_excluded=1.
SESSION active_card_elapsed_s=7 run_rc=1.
HARNESS=identity_run graded window; WINDOW=ten repetitions with cold excluded; percentages=not_computed.

PROCESS pid=p1 wheel_so_md5=2c9dfd4e5611b5defd39e3d745d4c95d generate_py_md5=b6d0fc6763a7cabedff830e8ea7ab1e7 cache_py_md5=b42ec192015b9ec61f8645eed49922f7 release=1 region=<LANE>/harness/run.py:252 knob=<HOME>/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx_lm/generate.py:450 prompt_tokens=978 median_ms=141.786319 spread_ms=75.796161 output_digest= valid=false rc=2.
PROCESS pid=p2 wheel_so_md5=missing generate_py_md5=missing cache_py_md5=missing release=missing region=missing:missing knob=missing:missing prompt_tokens=missing median_ms=missing spread_ms=missing output_digest=missing valid=false rc=missing.
PROCESS pid=p3 wheel_so_md5=missing generate_py_md5=missing cache_py_md5=missing release=missing region=missing:missing knob=missing:missing prompt_tokens=missing median_ms=missing spread_ms=missing output_digest=missing valid=false rc=missing.
PROCESS pid=p4 wheel_so_md5=missing generate_py_md5=missing cache_py_md5=missing release=missing region=missing:missing knob=missing:missing prompt_tokens=missing median_ms=missing spread_ms=missing output_digest=missing valid=false rc=missing.
PROCESS pid=p5 wheel_so_md5=missing generate_py_md5=missing cache_py_md5=missing release=missing region=missing:missing knob=missing:missing prompt_tokens=missing median_ms=missing spread_ms=missing output_digest=missing valid=false rc=missing.
PROCESS pid=p6 wheel_so_md5=missing generate_py_md5=missing cache_py_md5=missing release=missing region=missing:missing knob=missing:missing prompt_tokens=missing median_ms=missing spread_ms=missing output_digest=missing valid=false rc=missing.
HOLDER_CONTAMINATION status=CLEAR first_suspect=[{"cmdline":"<HOME>/.venvs/mlx-rocm-p13/bin/python - ","owner":"<OPERATOR>","pid":2565177}] snapshots=[{"holders":[{"cmdline":"<HOME>/.venvs/mlx-rocm-p13/bin/python - ","owner":"<OPERATOR>","pid":2565177}],"phase":"phase=before","vram_free_bytes":16886804480,"vram_total_bytes":17095983104,"vram_used_bytes":209178624},{"holders":[{"cmdline":"<HOME>/.venvs/mlx-rocm-p13/bin/python - ","owner":"<OPERATOR>","pid":2565177}],"phase":"phase=after","vram_free_bytes":16886804480,"vram_total_bytes":17095983104,"vram_used_bytes":209178624}].
RELEASE_CONTRAST on_median_ms=141.786319 off_median_ms=missing contrast_ms=missing on_sem_ms=9.738015 off_sem_ms=missing combined_sem_ms=missing three_sem_ms=missing sign_agrees=false status=INSTRUMENT_FINDING.
IDENTITY status=FAIL digests=["","missing"].
TERMINAL run_rc=1; milliseconds_primary=true; percentages=not_computed; build_comparison=not_computed.
