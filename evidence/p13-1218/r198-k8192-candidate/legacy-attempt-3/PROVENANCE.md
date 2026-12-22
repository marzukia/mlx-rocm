# Legacy RULING 4291 attempt 3 failure

SOURCE_HEAD=c10e36e903565f3e97b93c0c923491abbc848e18; WORKTREE_HEAD_AT_INSPECTION=e8f221fb61ab4b31affb515e19ada6f30856de57; START_ISO=2026-12-22T19:51:27Z; LOG_MTIME=2026-12-22T19:52:51.458830700Z; PROCESS=STOPPED.
ATTEMPT_BUDGET=EXHAUSTED; attempt 2 stopped before compilation on /tmp disk quota; attempt 3 used /var/tmp scratch and the proven ROCm command but failed during nanobind stub import.
EXACT_ERROR=ImportError: /var/tmp/r198-lane/python/src/../mlx/core.cpython-314-x86_64-linux-gnu.so: undefined symbol: _ZN3mlx4core25decode_arena_freeze_floorEv.
RAW_SOURCES=pid, session environment, and a 200-line bounded log tail copied from Neon. Text files were sanitized for fleet identifiers before commit.
DISPOSITION=NO_FURTHER_BUILD; NO_GPU_RUN; NO_SPEED_SENTENCE; Decode=FROZEN; PR=NONE; MERGE=NONE; ANCHOR=UNCHANGED; BOARD_RELABEL=NONE; VLLM=UNTOUCHED.
