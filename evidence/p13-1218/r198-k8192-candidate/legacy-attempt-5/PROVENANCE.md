# Legacy RULING 4291 attempt 5 failure

SOURCE_HEAD=c10e36e903565f3e97b93c0c923491abbc848e18; START_ISO=2026-12-22T19:55:12Z; LOG_MTIME=2026-12-22T19:56:53.603515218Z; PROCESS=STOPPED.
ATTEMPT_HISTORY=namespace error, /tmp disk quota, missing CMAKE_ARGS ROCm flag, missing rocwmma package path; attempt 5 supplied the proven ROCm and rocwmma paths and /var/tmp scratch.
EXACT_ERROR=qmm.hip:1592:38 and :1593:23: error: no template named gpu_ptr in namespace mlx::core::rocm; did you mean simply gpu_ptr? CMake returned status 2 and Python raised CalledProcessError.
RAW_SOURCES=pid, session environment, and a 200-line bounded log tail copied from Neon. Text files were sanitized for fleet identifiers before commit.
DISPOSITION=NO_FURTHER_BUILD; NO_GPU_RUN; NO_SPEED_SENTENCE; Decode=FROZEN; PR=NONE; MERGE=NONE; ANCHOR=UNCHANGED; BOARD_RELABEL=NONE; VLLM=UNTOUCHED.
