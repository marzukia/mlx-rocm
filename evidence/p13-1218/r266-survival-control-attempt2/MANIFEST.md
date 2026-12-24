# R266 LEG 2 survival control attempt 2

EVIDENCE_DIR=evidence/p13-1218/r266-survival-control-attempt2
EXECUTED_HEAD=97885bcae321dffd5752089ac2a41ac5a2b2e8b1
FINALIZER_HEAD=c470aa2f0ad10e2395c08dbd4289577f5329e321
FINALIZER_CORRECTION=RULING-4408 required state label, failing allocation size, and per-repetition churn fields; prior finalizer outputs remain preserved.
BRIEF_MD5=c01b8d0d32f2bb6fcd2f422a34faaecd
WHEEL_SO_MD5=7f741814096164ab1883328c11882965
STATUS=UNPROVEN
GRADE=PENDING_CLOUDY_RULING
RAW_RETENTION=The raw attempt remains on Thebox at /var/tmp/r266-survival-97885bca; tracked copies are content-scrubbed.
FINDING=All eight planned processes ran. Every OFF process completed. One ON mistral process died at repetition 1 with a 117440512-byte allocation failure; the other ON mistral process and both llama31 ON processes completed. The initial finalizer labeled the death as an instrument failure; the preserved initial output and the corrected accounting are both included.
FILES=See MD5SUMS for the complete digest list.
