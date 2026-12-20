# R83 off-arm/default-control terminal

STATUS: R83_PARTIAL.
SESSION: {'start_iso': '2026-12-20T08:26:40Z', 'start_epoch': '1797755200', 'done_iso': '2026-12-20T08:27:02Z', 'done_epoch': '1797755222', 'elapsed_s': '22', 'os_elapsed_s': '22', 'shell_elapsed_s': '22', 'machine_time_s': '22', 'conflict': '0', 'analyze_rc': '0'}
SHAPE: {'status': 'SHAPE_NON_GRADED', 'band_ms': [152.4, 157.8], 'control_median_ms': 163.58979186043143}
DIGEST_MOVED=True
ARM default full_wall_median_ms=163.58979186043143 full_wall_spread_ms=156.5538609866053 matrix_median_ms=87.698482 matrix_rate_tflops_per_s=69.87934243222135 steady_n=9 identity={'tokens': [976, 88835, 540, 52186, 382, 261, 9800, 3675], 'full_stream': 'adc48af7fc0a03dc', 'logits': '4ffaaad456bacc7412b603ab74b53b566fb1c9577661f53b483bbb919a3b53c7'} route={'WMMA': 0, 'DEQUANT': 4509, 'PREFILL-SELECT': 1503} call_time={'import_check': 'OK', 'mlx_file': '$HOME/r72-attempt2/candidate-python/mlx/core.cpython-314-x86_64-linux-gnu.so', 'qmm_path_trace': '1', 'so_md5': '6552c32444b5a7a4edced958511af1e9', 'venv': '$HOME/r62-attempt1/venv/bin/python', 'wheel_version': '0.32.3.dev20261220+8f686719', 'wmma_flag_value': '<absent>'}
ARM off full_wall_median_ms=162.5838470645249 full_wall_spread_ms=15.802239067852497 matrix_median_ms=90.057002 matrix_rate_tflops_per_s=68.04925900669001 steady_n=9 identity={'tokens': [976, 88835, 540, 52186, 382, 261, 9800, 3675], 'full_stream': 'adc48af7fc0a03dc', 'logits': '4ffaaad456bacc7412b603ab74b53b566fb1c9577661f53b483bbb919a3b53c7'} route={'WMMA': 0, 'DEQUANT': 3006, 'PREFILL-SELECT': 0} call_time={'import_check': 'OK', 'mlx_file': '$HOME/r72-attempt2/candidate-python/mlx/core.cpython-314-x86_64-linux-gnu.so', 'qmm_path_trace': '1', 'so_md5': '6552c32444b5a7a4edced958511af1e9', 'venv': '$HOME/r62-attempt1/venv/bin/python', 'wheel_version': '0.32.3.dev20261220+8f686719', 'wmma_flag_value': '0'}

READ_A=off matrix wall <=79.5884708371948 ms AND rate in 77-87 AND digests identical -> selection confirmed as a live route
READ_B=off-arm slower with digests identical -> UNJUDGED for mechanism; packed rows decoded inside the tile becomes the build candidate
READ_C=digests move -> different job, NO rate sentence, knob route is dead as a discriminator
WALL_SCORED=False
PERCENTAGE=NONE
No build, PR, merge, answer-key, precision, anchor, or vLLM claim.
Contrary source: the 2026-12-19 route-flip knob experience cost 5x and moved scores; the digest leg is mandatory.
