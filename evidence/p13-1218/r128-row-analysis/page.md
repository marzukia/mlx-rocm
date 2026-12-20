# R128 CPU-only row analysis

STATUS: R128_COMPLETE; READ_A_BLOCK_LOCAL; R129_GATED_ON_SITE. ANALYSIS_DEVICE=cpu; GPU_USED=false; TIP=1a670dbcc0f7d2bbb7ad476c4df61faeb35e5767.
SOURCE: R127 attempt2 rep0 arrays only. No build, no GPU run, no arithmetic patch.
PRIMARY_SITE_FOR_R129: per-block global-scratch indexing at `mlx/backend/rocm/flash_attention_wmma.hip:187-190` (`block_linear`, `S_global`, `V_global`), with the matching host allocation at `:666-673`.
CAUSAL_WINDOW_REVIEW: `:234-238` computes `last_q` from `q_start`, and `:327-336` computes `q_idx = q_start + row`; those lines already use the global row and are not the selected site.
READ_A: FIRED for all nine launched cases. Rows 0..31 are bit-equal; differences begin at row 32 or later. rows32 has no difference and is labelled NO_DIFFERENCE, not a pass for a multi-block case.
READ_B: DID_NOT_FIRE. No launched case has its first difference at row 0 or inside the first 32 rows.
READ_C: DID_NOT_FIRE. Differences are not uniform across every row of every case.
D_CHUNK_DISCRIMINATOR: d64 and d128 both read READ_A_BLOCK_LOCAL; the specific d64-read-A / d128-read-B condition is absent, so the D-chunk term is not implicated by that discriminator.
NARROWING: rows32 is bit-exact and exercises 31 K-blocks at BN=32, two D chunks (D=128/DW=64), and the O-rescale recurrence. Tile arithmetic is proven right for one M block; every case needing a second M block differs. The defect depends on the M-block index.

Per-query-row records are in `per-query-row.jsonl` and each per-case JSON. Paths below are home-neutralized tracked copies; raw paths remain on the GPU host.

CASE d64 shape=[1, 24, 978, 64] sequence_rows=978 batch_head_rows=24 scalar_entries=1502208 first_different_row_any=33 differing_rows_any=944/978 differing_rows_gt_1e-3=341/978 rows_0_31_bit_equal=true read_class=READ_A_BLOCK_LOCAL
PATHS_READ d64 flag0=<HOME>/r127-repeat-attempt2/flag0/d64.rep0.npy flag1=<HOME>/r127-repeat-attempt2/flag1/d64.rep0.npy
CASE d128 shape=[1, 24, 978, 128] sequence_rows=978 batch_head_rows=24 scalar_entries=3004416 first_different_row_any=33 differing_rows_any=944/978 differing_rows_gt_1e-3=695/978 rows_0_31_bit_equal=true read_class=READ_A_BLOCK_LOCAL
PATHS_READ d128 flag0=<HOME>/r127-repeat-attempt2/flag0/d128.rep0.npy flag1=<HOME>/r127-repeat-attempt2/flag1/d128.rep0.npy
CASE rows32 shape=[1, 24, 32, 128] sequence_rows=32 batch_head_rows=24 scalar_entries=98304 first_different_row_any=None differing_rows_any=0/32 differing_rows_gt_1e-3=0/32 rows_0_31_bit_equal=true read_class=NO_DIFFERENCE
PATHS_READ rows32 flag0=<HOME>/r127-repeat-attempt2/flag0/rows32.rep0.npy flag1=<HOME>/r127-repeat-attempt2/flag1/rows32.rep0.npy
CASE rows64 shape=[1, 24, 64, 128] sequence_rows=64 batch_head_rows=24 scalar_entries=196608 first_different_row_any=33 differing_rows_any=31/64 differing_rows_gt_1e-3=31/64 rows_0_31_bit_equal=true read_class=READ_A_BLOCK_LOCAL
PATHS_READ rows64 flag0=<HOME>/r127-repeat-attempt2/flag0/rows64.rep0.npy flag1=<HOME>/r127-repeat-attempt2/flag1/rows64.rep0.npy
CASE rows128 shape=[1, 24, 128, 128] sequence_rows=128 batch_head_rows=24 scalar_entries=393216 first_different_row_any=33 differing_rows_any=94/128 differing_rows_gt_1e-3=90/128 rows_0_31_bit_equal=true read_class=READ_A_BLOCK_LOCAL
PATHS_READ rows128 flag0=<HOME>/r127-repeat-attempt2/flag0/rows128.rep0.npy flag1=<HOME>/r127-repeat-attempt2/flag1/rows128.rep0.npy
CASE rows512 shape=[1, 24, 512, 128] sequence_rows=512 batch_head_rows=24 scalar_entries=1572864 first_different_row_any=34 differing_rows_any=478/512 differing_rows_gt_1e-3=366/512 rows_0_31_bit_equal=true read_class=READ_A_BLOCK_LOCAL
PATHS_READ rows512 flag0=<HOME>/r127-repeat-attempt2/flag0/rows512.rep0.npy flag1=<HOME>/r127-repeat-attempt2/flag1/rows512.rep0.npy
CASE rows978 shape=[1, 24, 978, 128] sequence_rows=978 batch_head_rows=24 scalar_entries=3004416 first_different_row_any=33 differing_rows_any=945/978 differing_rows_gt_1e-3=695/978 rows_0_31_bit_equal=true read_class=READ_A_BLOCK_LOCAL
PATHS_READ rows978 flag0=<HOME>/r127-repeat-attempt2/flag0/rows978.rep0.npy flag1=<HOME>/r127-repeat-attempt2/flag1/rows978.rep0.npy
CASE heads_single shape=[1, 1, 128, 128] sequence_rows=128 batch_head_rows=1 scalar_entries=16384 first_different_row_any=37 differing_rows_any=79/128 differing_rows_gt_1e-3=72/128 rows_0_31_bit_equal=true read_class=READ_A_BLOCK_LOCAL
PATHS_READ heads_single flag0=<HOME>/r127-repeat-attempt2/flag0/heads_single.rep0.npy flag1=<HOME>/r127-repeat-attempt2/flag1/heads_single.rep0.npy
CASE heads_grouped shape=[1, 24, 128, 128] sequence_rows=128 batch_head_rows=24 scalar_entries=393216 first_different_row_any=32 differing_rows_any=95/128 differing_rows_gt_1e-3=89/128 rows_0_31_bit_equal=true read_class=READ_A_BLOCK_LOCAL
PATHS_READ heads_grouped flag0=<HOME>/r127-repeat-attempt2/flag0/heads_grouped.rep0.npy flag1=<HOME>/r127-repeat-attempt2/flag1/heads_grouped.rep0.npy

R128-SESSION-DONE failed=0 card_minutes=0
