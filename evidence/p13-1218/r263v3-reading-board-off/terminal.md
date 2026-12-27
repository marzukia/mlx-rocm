# R263v3 READING-BOARD-OFF terminal

CONFIGURATION installed generate.py remains untracked md5=b6d0fc6763a7cabedff830e8ea7ab1e7; models/cache.py remains untracked md5=b42ec192015b9ec61f8645eed49922f7; patch_remains_installed=true; overlay_tracked_md5=9c9be22ba41431f17a7998710ce22067; release=0; gen_tokens=0.
INSTRUMENT reading_board=9b371a8ca64586f119482ec79b8ee90f; r263v3_probe=dd9dcfb33da2542c94ed3aa0ff0ef565; driver=4655d9d469e10e1c3fe2a419cf47af35; reading_board_run=388d9e7c01679c26268bb454c6d19fd4; r263v3_run=88161669cc5e977368b2a8178b5554b0; finalize=c2bd9f850f2b2c4189cf3b4cc7631c7f; overlay=9c9be22ba41431f17a7998710ce22067.
GO Cloudy re-issued against this digest set; no third attempt until Cloudy rules.

ATTEMPT attempt1 START=19:11:53Z DONE=19:12:16Z active_card_elapsed_s=23 run_rc=1.
FACE attempt1 face=gemma-4-e4b status=ERROR plateau_ms=missing cache_peak_bytes=missing evictions=[] rc=1.
IDENTITY attempt1 face=gemma-4-e4b status=ERROR stream_sha=missing stream_stable=false prompt_tokens=missing generate_py_md5=missing wheel_so_md5=missing.
FACE attempt1 face=llama31-8b status=ERROR plateau_ms=missing cache_peak_bytes=missing evictions=[] rc=1.
IDENTITY attempt1 face=llama31-8b status=ERROR stream_sha=missing stream_stable=false prompt_tokens=missing generate_py_md5=missing wheel_so_md5=missing.
FACE attempt1 face=llama32-3b status=ERROR plateau_ms=missing cache_peak_bytes=missing evictions=[] rc=1.
IDENTITY attempt1 face=llama32-3b status=ERROR stream_sha=missing stream_stable=false prompt_tokens=missing generate_py_md5=missing wheel_so_md5=missing.
FACE attempt1 face=mistral-7b status=ERROR plateau_ms=missing cache_peak_bytes=missing evictions=[] rc=1.
IDENTITY attempt1 face=mistral-7b status=ERROR stream_sha=missing stream_stable=false prompt_tokens=missing generate_py_md5=missing wheel_so_md5=missing.
FACE attempt1 face=nemotron-e4b status=ERROR plateau_ms=missing cache_peak_bytes=missing evictions=[] rc=1.
IDENTITY attempt1 face=nemotron-e4b status=ERROR stream_sha=missing stream_stable=false prompt_tokens=missing generate_py_md5=missing wheel_so_md5=missing.
FACE attempt1 face=phi4-mini status=ERROR plateau_ms=missing cache_peak_bytes=missing evictions=[] rc=1.
IDENTITY attempt1 face=phi4-mini status=ERROR stream_sha=missing stream_stable=false prompt_tokens=missing generate_py_md5=missing wheel_so_md5=missing.
FACE attempt1 face=qwen35-4b status=ERROR plateau_ms=missing cache_peak_bytes=missing evictions=[] rc=1.
IDENTITY attempt1 face=qwen35-4b status=ERROR stream_sha=missing stream_stable=false prompt_tokens=missing generate_py_md5=missing wheel_so_md5=missing.

ATTEMPT attempt2 START=19:13:01Z DONE=19:13:41Z active_card_elapsed_s=40 run_rc=1.
FACE attempt2 face=gemma-4-e4b status=PASS plateau_ms=163.730746 cache_peak_bytes=0 evictions=[0,0,0,0,0,0,0,0,0,0] rc=0.
IDENTITY attempt2 face=gemma-4-e4b status=STABLE stream_sha=e3b0c44298fc1c14 stream_stable=true prompt_tokens=982 generate_py_md5=b6d0fc6763a7cabedff830e8ea7ab1e7 wheel_so_md5=7f741814096164ab1883328c11882965.
FACE attempt2 face=llama31-8b status=DIFFERENT_STATE plateau_ms=259.631427 cache_peak_bytes=8707375104 evictions=[219,219,219,219,219,219,219,219,219,219] rc=2.
IDENTITY attempt2 face=llama31-8b status=STABLE stream_sha=e3b0c44298fc1c14 stream_stable=true prompt_tokens=1022 generate_py_md5=b6d0fc6763a7cabedff830e8ea7ab1e7 wheel_so_md5=7f741814096164ab1883328c11882965.
FACE attempt2 face=llama32-3b status=PASS plateau_ms=115.855357 cache_peak_bytes=5448400896 evictions=[0,0,0,0,0,0,0,0,0,0] rc=0.
IDENTITY attempt2 face=llama32-3b status=STABLE stream_sha=e3b0c44298fc1c14 stream_stable=true prompt_tokens=1022 generate_py_md5=b6d0fc6763a7cabedff830e8ea7ab1e7 wheel_so_md5=7f741814096164ab1883328c11882965.
FACE attempt2 face=mistral-7b status=DIFFERENT_STATE plateau_ms=291.167953 cache_peak_bytes=8707375104 evictions=[219,219,219,219,219,219,219,219,219,219] rc=2.
IDENTITY attempt2 face=mistral-7b status=STABLE stream_sha=e3b0c44298fc1c14 stream_stable=true prompt_tokens=1079 generate_py_md5=b6d0fc6763a7cabedff830e8ea7ab1e7 wheel_so_md5=7f741814096164ab1883328c11882965.
FACE attempt2 face=nemotron-e4b status=PASS plateau_ms=164.548593 cache_peak_bytes=0 evictions=[0,0,0,0,0,0,0,0,0,0] rc=0.
IDENTITY attempt2 face=nemotron-e4b status=STABLE stream_sha=e3b0c44298fc1c14 stream_stable=true prompt_tokens=982 generate_py_md5=b6d0fc6763a7cabedff830e8ea7ab1e7 wheel_so_md5=7f741814096164ab1883328c11882965.
FACE attempt2 face=phi4-mini status=PASS plateau_ms=132.926336 cache_peak_bytes=6272581632 evictions=[0,0,0,0,0,0,0,0,0,0] rc=0.
IDENTITY attempt2 face=phi4-mini status=STABLE stream_sha=e3b0c44298fc1c14 stream_stable=true prompt_tokens=978 generate_py_md5=b6d0fc6763a7cabedff830e8ea7ab1e7 wheel_so_md5=7f741814096164ab1883328c11882965.
FACE attempt2 face=qwen35-4b status=PASS plateau_ms=245.952087 cache_peak_bytes=0 evictions=[0,0,0,0,0,0,0,0,0,0] rc=0.
IDENTITY attempt2 face=qwen35-4b status=STABLE stream_sha=e3b0c44298fc1c14 stream_stable=true prompt_tokens=1005 generate_py_md5=b6d0fc6763a7cabedff830e8ea7ab1e7 wheel_so_md5=7f741814096164ab1883328c11882965.

SUMMARY attempt2 PASS_FACES=5/7; attempt1 VOID instrument error; percentages=not_computed; milliseconds_primary=true.
MEMORY over-cap faces completed all 10 reps without allocation death; llama31-8b and mistral-7b each record 219 evictions per repetition and remain DIFFERENT_STATE.
