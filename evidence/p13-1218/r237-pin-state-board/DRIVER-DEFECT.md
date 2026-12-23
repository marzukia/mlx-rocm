# R237 attempt-2 stop

ATTEMPT=2; STATUS=GATE_FAIL; FIRST_FAILED_ARM=pin-off-llama31-8b; ELAPSED_S=29.88244588417001; THIRD_ATTEMPT=NONE.

The arm itself returned rc=0, produced 22 repetition records with 21 steady records, and reached `R70-ARM-DONE ... valid=True`. Its identity verdict was `OUTPUT_MOVE`, which is allowed for pin-off. The driver nevertheless marked the arm incomplete because no `[pin-debug] INJECT-POINT ... enabled=0|1` line appeared in the log. The log contains `[pin-debug] PIPE-HIT` lines but no `INJECT-POINT` effective-state line, so the mandatory binary-print gate is `PIN_STATE_UNPRINTED`.

The session aborted at the first failed arm before the pin-on llama31 arm and the closing phi4 pin-on arm. One correction round had already been used for the attempt-1 probe guard. No third run was made and no result was promoted to a complete board. The raw arm, log, and analysis are preserved under `attempt2/`.
