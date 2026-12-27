# R282 output-preservation column

STATUS=BANKED_FOR_CLOUDY_REVIEW; CARD_SECONDS=0; BUILDS=0; RUNS=0; ROWS=46.
SOURCE=evidence/p13-1218/r277-prior-build-inventory/inventory.csv; SOURCE_SHA256=51fb39daa5ad7c6c143dbcd9bb2b7a933739ba8b1f5ce9549613d3b44e036931.
METHOD=Each row keeps the R277 speed classification and paired_gain_ms unchanged. GRADED_PIN_IDENTICAL requires an explicit graded-pin/output-gate pass or matching digest comparison. ANSWERS_MOVED requires an explicit moved output, failed exactness/identity gate, or differing digest. NOT_RECORDED is used when the row has no candidate output or exactness result.
PROOF=Every proof reference is validated against the cited file and line range; Git references name the commit as well as the file. No output state is inferred from a structure description alone.
COUNTS classification_built-negative=29; classification_built-positive=8; classification_genuinely-unbuilt=9.
COUNTS output_GRADED_PIN_IDENTICAL=15; output_ANSWERS_MOVED=20; output_NOT_RECORDED=11.
CROSS built-positive/GRADED_PIN_IDENTICAL=2 (R166 and R168); built-positive/ANSWERS_MOVED=6; built-positive/NOT_RECORDED=0.
NOTE=R166 remains dead as a lever under its existing speed ruling. R168 is the output-preserving absent candidate identified by RULING-4417. No build decision is made by this column.
