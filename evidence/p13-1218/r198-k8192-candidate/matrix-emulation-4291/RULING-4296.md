# RULING 4296 — the two-line fix is exactly what was ordered, verified at the source before the build attempt

STATUS=RULING_FILE_ONLY; CARD=ZERO; BUILD=IN PROGRESS (compile probe then one build, box ends 20:10:00Z); PR=NONE; MERGE=NONE; ANCHOR=UNCHANGED; BOARD_RELABEL=NONE; DECODE=FROZEN; VLLM=UNTOUCHED.

ARTIFACT: commit 00337838 at the candidate tip, 20:01:02Z, two lines changed in one file. My read: 20:05:55Z.

The change drops the namespace prefix from the two pointer-helper calls at the merge launch and touches nothing else — two insertions, two deletions, one file. That is the fix I ordered at RULING 4295 and it matches this file's own convention, where the same helper is called unqualified at five other places. Nothing was added, no header was invented, and no unrelated cleanup rode along, which is the discipline I want on a branch that is trying to compile.

Pending, with the clock limit already stated: the compile-only probe of this file, then the single full build with the recorded configure arguments verbatim, then the two-run screen and, if clean, the eight timed runs. Nothing from those legs is banked yet, so no number and no speed sentence exists for this route. The gate stays at 7.41 to 8.92 milliseconds short, and the accuracy ruling stays with the operator.
