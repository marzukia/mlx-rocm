# R225 zero-card staging source read

STATUS=R225_ZERO_CARD_SOURCE_READ; DUE=2026-12-23T04:25Z; CARD=0; BUILD=NOT_STARTED; IMPLEMENTATION=R223_FOLD_DEAD; STAGING_CLASS=OPEN_WITH_ONE_UNBUILT_MEMBER; PR14=OPEN_ff7bb258_UNCHANGED; DECODE=FROZEN; ANCHORS=UNCHANGED; VLLM=UNTOUCHED.
RULING_4336=BINDING: the implementation is dead, the mechanism is unbuilt and unpriced, and the staging class remains open. The audited 5.682 ms/pass prize, with lower bound 5.650 ms/pass, is not retired by this read.
SOURCE_DIFF=44 lines across four files at 9bcd7930 against ff7bb258; the product diff contains only those staging-fold files.

## Zero site

ZERO_SITE=mlx/backend/rocm/copy.hip:56-59 selects `broadcast(in, out)` for scalar copies. mlx/backend/common/broadcasting.cpp:12-21 creates a shared view with zero strides and `data_size=in.data_size()`. mlx/backend/gpu/primitives.cpp:192-203 selects `CopyType::Scalar` for scalar inputs in `Full::eval_gpu` and calls `copy_gpu` at :203. This is the changed path that can make the generation argmax see a broadcast scalar and emit index 0. The candidate emitted eight zero token IDs and `identity_1token` stream `5feceb66ffc86f38`, the SHA-256 prefix of the single-token string `0`. The separate last-step logits digest is not an output-equality witness under RULING 4336.

## Consumer map

- GENERAL_COPY_FOLD=copy.hip:61-65 feeds `Contiguous::eval_gpu` at mlx/backend/gpu/primitives.cpp:68-79 and `contiguous_copy_gpu` call sites including mlx/backend/rocm/matmul.cpp:126,148 and mlx/backend/rocm/quantized/qmm.hip:388. RUNS_ON_GRADED_PREFILL=YES: the R110 control trace has 125 Cijk matrix launches and 94 `copy_g_byval` launches per clean pass.
- SCALAR_BROADCAST_FOLD=copy.hip:56-59 feeds `Full::eval_gpu` at mlx/backend/gpu/primitives.cpp:192-203 and scalar call sites at mlx/backend/rocm/indexing.hip:1257-1259 and mlx/backend/gpu/primitives.cpp:165-168. RUNS_ON_GRADED_PREFILL=YES: the trace has 64 `copy_s` launches per clean pass. RUNS_IN_GENERATION=YES: harness/run.py:252-256 calls `generate_step`, whose greedy sampler applies `mx.argmax`.
- CONCATENATE_FOLD=mlx/backend/rocm/slicing.cpp:31-49 feeds `Concatenate::eval_gpu` at mlx/backend/gpu/primitives.cpp:63-65. RUNS_ON_GRADED_PREFILL=YES: the trace has 64 `copy_gg_byval` launches per clean pass.
- SLICE_DONATION_FOLD=mlx/backend/rocm/indexing.hip:1249-1259 and mlx/backend/gpu/primitives.cpp:154-168 feed `SliceUpdate::eval_gpu` and `DynamicSliceUpdate::eval_gpu`. RUNS_ON_GRADED_PREFILL=YES: the trace has 63 `slice_update_op_kernel` launches per clean pass.

FINDING=NEVER_RUN_CONSUMER=NONE_PROVEN. All four consumer classes appear in the graded trace. The general, concatenate, and slice fast paths did not fire, while the scalar broadcast changed generation. That explains the unchanged 2260-copy histogram and the zero-token stream without inventing a kernel that never runs.

## Discriminating prediction

NAMED_CORRECTION=remove the scalar broadcast branch at copy.hip:56-59 and tighten general donation to the existing `is_donatable` predicate plus an explicit safe-layout proof. FIRST_GATE=general copies must fall below 2260 before any wall is printed. COPY_MOVE=2260 to at most 2259, at least one whole-run copy removed; the 285 clean-pass launches are a separate denominator and are not subtracted from the whole-run histogram. STREAM_MOVE=all eight expected token IDs return and the stream hash returns to adc48af7, an 8/8-token restoration from 4683c7ec to adc48af7. No copy fall is a built negative and closes the class honestly.

FILE_ITEM=the driver and every preserved run-result JSON now carry `rc`; the R223 and R224 artifacts were corrected with `rc=0`, and future driver output writes `rc` at evidence/p13-1218/r223-staging-build/scripts/r223_driver.py.

NEXT=only after Cloudy rules on this read may a second build run: 179 s build plus about 25 s paired card, cap 4 minutes. No build or card is claimed here. If the read cannot name a site with a prediction, the class closes for gate purposes with the unbuilt member named and the lane returns to the accuracy trade at no machine time.
