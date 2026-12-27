# R40L matrix-headroom read

STATUS=ZERO_CARD_FILE_ONLY; NO_BUILD; NO_CARD; NO_PR; NO_MERGE; DECODE=FROZEN; ANCHOR=UNCHANGED; VLLM=UNTOUCHED.
SOURCE_RECORD=43dc9da6c82d7a31e9aea49bcf86ecac8e515085; ORDER=RULING-4457.
DENOMINATOR=The frozen Phi-4-mini reference prefill wall for 978 tokens is 101.778 ms. The criterion is that wall minus the reference table's non-matrix kernel rows; all comparisons are milliseconds per pass, not a percentage of our history.
OUR_MATRIX=66.14220333333331 ms/pass from evidence/p13-1218/r153-attention/r153-analysis.json, clean_trace.control-prefill.classes, class=matrix.
REFERENCE_MATRIX=66.00690499999986 ms/pass from evidence/p13-1218/r87-attempt1/kernel-table.json, comparison row class=matrix and leg=REFERENCE, tracked_csv.gpu_ms_per_pass.
REFERENCE_TOTAL=99.52084649999986 ms/pass from summing gpu_ms_per_pass over legs.reference in the same reference kernel table.
REFERENCE_NONMATRIX=33.51394150000000 ms/pass = REFERENCE_TOTAL - REFERENCE_MATRIX.
WALL_DERIVED_CRITERION=68.26405850000000 ms/pass = 101.778 - REFERENCE_NONMATRIX.
OUR_MINUS_CRITERION=-2.12185516666669 ms/pass = OUR_MATRIX - WALL_DERIVED_CRITERION.
RAW_PROFILED_DIFFERENCE=0.13529833333345 ms/pass = OUR_MATRIX - REFERENCE_MATRIX; context only, not a member price.
REFERENCE_WALL_RESIDUAL=2.25715350000014 ms/pass = 101.778 - REFERENCE_TOTAL; context only, not a member price.

FINDING=AT PARITY CONFIRMED. Our matrix class is below the wall-derived criterion, so there is no positive matrix headroom to price. The remaining gap is outside the matrix class. The target moves to the non-matmul class and must be priced from a banked PAIR, never a remainder. No candidate is selected by this read.
