# Matrix-reduction pre-flight card — RULING 4289

STATUS=FILE_ONLY_PRE_FLIGHT; BUILD=NOT_ORDERED; CARD=NOT_RUN; GPU_RUN=NOT_RUN; DECODE=FROZEN; NO_SPEED_SENTENCE.
TARGET=hand-written chunked reduction inside our own kernel for the K=8192 down projection; shape M=3072, N=978, K=8192.
SOURCE_CONTEXT=the hipBLASLt selector family is closed as API_UNSUPPORTED_FOR_K8192_SHAPE_FAMILY; existing route context is mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:580-655, :765-1035, :1165-1177 and mlx/backend/rocm/quantized/qmm.hip:1529-1577, :4605-4617. The new reduction site is to be named at GO, not invented here.
PREDICTION=the approximately 6.023 ms projection win is a target, not a measured gain; no speed sentence or anchor percentage is made.

## Mandatory gates before any timed leg counts

- Same-wheel flag-off control, fresh process or distinct server session per arm, rotated arm order, frozen prompt identity of 978 tokens and the banked prompt SHA-256.
- Route proof at the target K=8192 shape: the new chunk route must be observed with per-launch path, algorithm identity, workspace required and granted, and launch counts; an unobserved route is ROUTE_NOT_TAKEN.
- Word and stream comparison against the same-wheel control; words-identical alone is not sufficient.
- Score-delta board is mandatory: changed-element count, mean and worst delta in bfloat16 steps, count above eight, and the absolute-delta fields needed to audit the board.
- Winner/rank check is mandatory: argmax position plus the rank distribution of the control's leading positions, including best, worst and median rank; magnitude-ratio band and sign-flip count are reported alongside it.
- Any winner movement is dead regardless of speed. A magnitude-ratio band wider than a few percent is dead. A candidate with identical words but a changed winner or an excessive band does not pass.
- Per-run result files and walls, scrubbed raw logs, token IDs, digests, and a manifest generated from git ls-files after commit with committed-tree md5sum -c rc=0 and no untracked files at exit.

## Pre-registered reads

- (a) words, route proof, delta board and winner/rank gates all pass: Cloudy may order the timed card; the accuracy ruling remains required.
- (b) words differ: built negative; stop at the first reproduction and do not time the wrong computation.
- (c) winner moves or the magnitude-ratio band exceeds a few percent: dead regardless of speed, even when words match.
- (d) route proof fails: instrument failure; nothing from that run counts.
- (e) crash or timeout: stop, print stamps, count the time as spent, and make no speed sentence.

## Price and scope

BUILD=NOT_ORDERED; CARD=NOT_RUN; EXPECTED_AT_GO=build plus approximately one to two minutes of card, as scoped by RULING 4287; HARD_STOP=TO_BE_SET_AT_GO.
SCOPE=file-only pre-flight; no PR, merge, anchor change, board relabel, decode, or vLLM operation. The matrix build remains on Cloudy's order.
