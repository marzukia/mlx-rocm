# R187/R188 source read

- Our host fixes the 64-row/64-column default and derives the launch grid at mlx/backend/rocm/flash_attention_wmma.hip:983-1014; the launch templates are at :1167-1169.
- The candidate implementation uses MLX_ROCM_REFERENCE_PARTITION=1, four split launches, and a two-dimensional head-slot block; the host prints expected output tiles and allocated rows before timing.
- R190 work-equivalence records reference 496 workgroups versus ours 384 and names the reference 16-query-row by 4-head-slot partition with stream-K/parallel-KV decomposition and a combine path.
- R185 records ours=34.325 ms/pass and reference=10.222 ms/pass; its occupancy-ratio prediction was refuted, so this card uses direct reference-parity arithmetic rather than an occupancy ratio.
- R197 records REFERENCE_PARTITION_SENSITIVE and ACCUMULATION_DISTINCT; exactness therefore remains a gate, not an assumption.
- RULING 4264 ordered the R187 floor read and the R188 card; this file is the file-only candidate card ordered by RULING 4281.
