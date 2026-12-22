# R165 provenance
RESTORED_SOURCE: commit=573233c96e954578636116f867351707b407f989; file=mlx/backend/rocm/flash_attention_wmma.hip; source SHA256=5dc26fe1b8f8c12a2f7022a4888b22038e0db2e31b00946075a3015b75893893.
READ_METHOD: scripts/r165_read.py uses read-only git show and writes source-excerpt.hip with line-numbered excerpts; no GPU process, build, card, or product edit.
R162_COMPARISON: commit=61b9b3f1d62fa8ec3e213259f033ae1e0ae1f4db; r162-launch.diff preserves the one-line launch-template change; r162-source-excerpt.hip preserves the chunking and launch context used for the qualification.
RESULT: result.json contains the source-backed answer and prediction; mechanism.md contains the quoted restored lines; terminal.md is machine-only and contains no percentage or verdict word.
SCRUB: content-only path and identifier neutralization; git authorship untouched; original git objects remain unchanged.
SCOPE: decode=FROZEN; build=NOT_RUN; PR=NONE; merge=NONE; vLLM=UNTOUCHED; anchor=NONE.
