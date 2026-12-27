# R133 causal hypothesis fit

STATUS: R133_REAL_NEGATIVE. No build or GPU run was used. Cloudy's original 1e-6 bar was below the instrument floor, so the free re-read applies the shipped-reference floor and runner-up rule.
ATTEMPTS: attempt1-session.env preserves the missing-numpy import failure. attempt2, refined, and reread each carry session.env START/DONE with gpu_used=false. The refined pass has 5,120 per-row records; the re-read has per-row winner, runner-up, floor, and fit fields.
HEADS_SINGLE: R133_REAL_NEGATIVE, 0/128 rows reproduced. Winner H3_OMIT_L_RESCALE, runner-up H3B_PREVIOUS_MAX, both max_abs 0.34619140625; shipped-reference floor 0.0078125.
ROWS64: R133_REAL_NEGATIVE, 0/64 rows reproduced. Winner H3B_PREVIOUS_MAX, runner-up H1_global_row, both max_abs 0.4033203125; shipped-reference floor 0.015625.
ROWS128: R133_REAL_NEGATIVE, 0/128 rows reproduced. Winner H3B_PREVIOUS_MAX, runner-up H3_OMIT_L_RESCALE, both max_abs 0.408203125; shipped-reference floor 0.015625.
FILES: reread/<case>.json and reread/rows.jsonl are the primary free-re-read evidence. refined/rows.jsonl preserves the earlier per-hypothesis residuals. logs/ preserves all run output and the import failure.
