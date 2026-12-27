STATUS: R133_REAL_NEGATIVE; NO_BUILD; NO_GPU; FREE_RE_READ_COMPLETE.
DESIGN_ERROR_RECORDED: Cloudy's original 1e-6 bar was below the shipped-versus-CPU-reference floor. The re-read uses the floor and runner-up rule instead of treating that bar as a negative.
ATTEMPT1: import failed with ModuleNotFoundError: No module named numpy; attempt1-session.env records START, DONE, failed=1, rc=1, and gpu_used=false. Attempt2 supplied the existing dependency PYTHONPATH.
REFINED_PASS: session.env START/DONE and gpu_used=false are banked under refined/. It contains 5,120 per-row records under refined/rows.jsonl.
FREE_RE_READ: session.env START/DONE and gpu_used=false are banked under reread/. The ranking uses candidate-minus-hypothesis residuals and the shipped-control-minus-H1 floor.
HEADS_SINGLE: status=R133_REAL_NEGATIVE; winner=H3_OMIT_L_RESCALE; runner_up=H3B_PREVIOUS_MAX; winner_residual_max_abs=0.34619140625; runner_up_residual_max_abs=0.34619140625; shipped_reference_floor_max_abs=0.0078125; rows_reproduced=0/128.
ROWS64: status=R133_REAL_NEGATIVE; winner=H3B_PREVIOUS_MAX; runner_up=H1_global_row; winner_residual_max_abs=0.4033203125; runner_up_residual_max_abs=0.4033203125; shipped_reference_floor_max_abs=0.015625; rows_reproduced=0/64.
ROWS128: status=R133_REAL_NEGATIVE; winner=H3B_PREVIOUS_MAX; runner_up=H3_OMIT_L_RESCALE; winner_residual_max_abs=0.408203125; runner_up_residual_max_abs=0.408203125; shipped_reference_floor_max_abs=0.015625; rows_reproduced=0/128.
PRIMARY_EVIDENCE: reread/<case>.json, reread/rows.jsonl, reread/session.env, refined/rows.jsonl, logs/.
CLOUDY_NOTIFIED: fleet say with the real-negative verdict and R132 execution proof.
