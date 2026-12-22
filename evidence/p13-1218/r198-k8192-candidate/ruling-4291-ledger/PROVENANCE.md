# RULING 4291 ledger provenance

MACHINE_TIME_SOURCES=five arm2-round3 session.env files and two r187-r188-attention-candidate session.env files listed in MACHINE-TIME.md; all values are read from those files, with rc values retained.
COMBINE_SOURCES=mlx/backend/rocm/flash_attention_wmma.hip host launch and allocation code plus r187-r188-attention-candidate/ruling-4285/raw/logs/02-gqa.log:18; the source-formula partial-byte recompute is shown beside Cloudy's quoted value.
NO session file, raw array, or prior bank was edited. Git authorship is unchanged. No build, card, PR, merge, anchor change, board relabel, decode, or vLLM operation was started for these two ledger items.
RULING_4294_BUILD_PROVENANCE=source_head=c10e36e903565f3e97b93c0c923491abbc848e18; build_host=accelerator; scratch=/var/tmp/r198-chunked-tmp5; build_temp=/var/tmp/r198-chunked-build5-c10e36e9; start_iso=2026-12-22T19:55:12Z; done_iso=UNSTAMPED; last_log_write_iso=2026-12-22T19:56:53.603515Z; exit_code=2; libmlx_so_md5=NOT_PRODUCED.
ATTEMPT_5_COMMAND=setup.py build_ext --inplace --build-temp /var/tmp/r198-chunked-build5-c10e36e9 with CMAKE_ARGS="-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_PREFIX_PATH=/opt/rocm -Drocwmma_DIR=/opt/rocm/lib/cmake/rocwmma"; TMPDIR=/var/tmp/r198-chunked-tmp5.
ATTEMPT_5_ERROR=qmm.hip:1592-1593: no template named 'gpu_ptr' in namespace 'mlx::core::rocm'; did you mean simply 'gpu_ptr'?.
STOP=CLOUDY_RULING_4294; no attempt six; no GPU card runs; decode=FROZEN; PR=NONE; MERGE=NONE; ANCHOR=UNCHANGED; BOARD_RELABEL=NONE; VLLM=UNTOUCHED.
