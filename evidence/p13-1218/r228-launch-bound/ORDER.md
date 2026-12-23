# R228 launch-bound order

STATUS=ORDERED_BY_RULING_4339; BASE=ff7bb2589018cc079e375d65d5d44e89dc19fffc; BUILD_CAP_S=240; CARD_HARD_STOP_S=150; STOP_AT_FIRST_FAILED_GATE=YES.
GEOMETRY_CHANGE=__launch_bounds__(256) to __launch_bounds__(128) in mlx/backend/rocm/flash_attention_wmma.hip only. DIAGNOSTIC_ONLY=the existing layout print adds block_size and declared_bound; tile shape, local share, and predicates are unchanged.
CONTROL=wheel 637ff91e27b1ed966bec41335bd6e674 at ff7bb258, package <HOME>/r72-pr-target-20261221, source <HOME>/r72-pr-control-20261222. CANDIDATE=one new wheel at the R228 source head.
GATE_ORDER=presence; reconciliation RECONCILED; identity stream adc48af7 with all eight ids and logits db90f032; instrument-OFF walls; attention class and bars.
PRESENCE=candidate binary layout line retains dynamic_smem=32768 and local_shared_bytes=32768, prints block_size=128 and declared_bound=128, and the child prints the actual MLX_ROCM_LAYOUT_FUSED_STAGING value 1.
WALLS=instrument OFF; one arm per process; 5 reps per arm; two rotated rounds; one result file per run with rc, result SHA-256, library MD5, and source head.
ATTENTION_POPULATION=profiled non-cold, non-error probe records; output-gate rows outside record windows excluded; combined rotated rounds are labeled HARNESS_POPULATION_NOT_GRADED_BOARD. Missing CSV means ATTENTION_CLASS=NOT_RUN and no board claim.
BARS=candidate attention class <=33.906646888888886 ms/pass earns the graded seven-face board re-run; a fall of 4.6 to 8.9 ms is real but short and stacks with the accuracy trade; under 4.6 ms is a branch item. A slower class or any output move is a defect. The third measured negative inside attention closes that class for gate purposes.
DENOMINATOR=33.906647 ms/pass is a harness-population figure; 7.41-8.92 ms is a graded-board figure. Only the graded re-run publishes a percentage against the 80 per cent line.
CANDIDATE_A_NEXT=if this geometry candidate is a branch item, A_REFERENCE_EXT_Q_IN_REG_16x4 is funded next under the same protocol; its 19,712 B local share and no-occupancy-gain disclosure remain unchanged.
RAW_DRIVER=scripts/r228_driver.py. No build or card is claimed by this order file.
