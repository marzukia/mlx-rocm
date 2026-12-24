# R162 provenance

PRODUCT_COMMIT: 61b9b3f1d62fa8ec3e213259f033ae1e0ae1f4db on candidate/r162-width-contract; one insertion and one deletion in mlx/backend/rocm/flash_attention_wmma.hip at line 798.
CANDIDATE_WHEEL: library MD5=55bcfe4403f4ec78ae1006ea76d79508; candidate source head=61b9b3f1d62fa8ec3e213259f033ae1e0ae1f4db.
PR_WHEEL: library MD5=637ff91e27b1ed966bec41335bd6e674; PR source head=ff7bb2589018cc079e375d65d5d44e89dc19fffc.
BUILD: warm ROCm wheel install with CMAKE_ARGS=-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm; build rc=0; build log is session/logs/build.log.
RAW_SESSION: session/ is the copied raw Thebox session. The original terminal is preserved as session/terminal-raw.log. The derived root terminal.md removes only the FAILED field and uses EXCEPTION_COUNT; no raw result or log bytes are edited by that presentation correction.
HEAD_WIDTH: each arm prints R162-LOADED-HEAD-WIDTH with head_width=128, hidden_size=3072, and num_attention_heads=24 from the loaded model config.
ANALYSIS: scripts/r162_analyze.py recomputes output-class checks, per-arm and pooled wall statistics, and Cloudy reads (a)-(c) from raw JSON. Cold rep is excluded from wall statistics; evictions are checked in every rep.
SCOPE: decode=FROZEN; no PR; no merge; vLLM=UNTOUCHED; no anchor change.
