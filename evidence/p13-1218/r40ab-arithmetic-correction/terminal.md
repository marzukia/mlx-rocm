# R40ab arithmetic correction

STATUS=CLOUDY_R40AB_BAR_CORRECTION_BANKED; NO_CARD; DECODE=FROZEN.

WRONG_COMPARISON=candidate_noflag_minus_candidate_flag_ms; VALUE_MS=9.448478; ERROR=INTRA_CANDIDATE_DELTA_NOT_GAIN_OVER_PR_BOARD.
CORRECT_COMPARISON=pr_noflag_minus_candidate_flag_ms; VALUE_MS=7.511114003136754.
CORRECTED_ARITHMETIC=best_measured_wall_ms=142.2242; operator_line_ms=127.2232; need_ms=15.0011; funded_s_global_ceiling_ms=13.505752607463688; wall_minus_ceiling_ms=128.7185; still_fail_by_ms=1.4953.
CLOUDY_DISPLAY=best_wall_percent=71.56; funded_ceiling_percent_of_need=90.0; wall_minus_ceiling_percent=79.07; LABEL=CLOUDY_CORRECTION_NOT_A_NEW_MEASUREMENT.
OVERLAP=CLOSED_WITHOUT_CARD; dw64 is already inside the 142.2242 ms base and R40u banks a shared staging region; no ceiling sum with dw64 is legal.
RUN_CONTROL=candidate=237e1b147f6c39ea75b66476610f0f9a70f46d31; parent=ff7bb2589018cc079e375d65d5d44e89dc19fffc; board_wheel_md5=637ff91e27b1ed966bec41335bd6e674; cap_s=420; decode=FROZEN.
PRE_ARM_ADDITIONS=legs=board,candidate-off,candidate-on; PRIMARY_COMPARISON=candidate_off_minus_candidate_on; ROUTE_PROOF=PASS; OCCUPANCY=board_num_regs=164/board_blocks_per_CU=2/candidate_on_num_regs=164/candidate_on_blocks_per_CU=1/TRANSITION=2->1.
RETRACTION=invented_number_bytes=3145728; LABEL=RETRACTED_INVENTED_NUMBER; CORRECTED_STATEMENT=SINGLE_MECHANISM only the S tile moves from global scratch to LDS; global scratch remains 6291456 B for V staging in both modes.
RESULT=status=R40AB_UNDER_12; primary_gain_ms=-8.262115181423724; mechanism=MEASURED_NEGATIVE_EXPLAINED_BY_OCCUPANCY; bitwise=11/11; original_elapsed_s=230; candidate_wheel_md5=9a7a9bf13bc9f685bcb77475e3a2ef9f.
RECORD_ITEMS=this bank carries MANIFEST.md, MD5SUMS, FILE-COUNT.txt, path-scan, and line-wrap; R40aa README.md is renamed to terminal.md; the R40ab bank carries the retraction and corrected statement.
