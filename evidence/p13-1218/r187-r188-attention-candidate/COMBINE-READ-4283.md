# RULING 4283 combine read

STATUS=READ_COMPLETE; NEW_BUILD=NOT_RUN; TIMED_CARD=NOT_RUN; DECODE=FROZEN; NO_SPEED_SENTENCE. CANDIDATE_SOURCE=f740ae3db9cf2b1d207fe7d6d6037859cfd103a1; RULING_RECORD=3116e912.

## Source read

- `mlx/backend/rocm/flash_attention_wmma.hip:580-607` forms each split's running state: `new_m=max(old_m,local_max)`, `scale_old=exp2((old_m-new_m)*LOG2E)`, and `l_reg=old_l*scale_old+local_sum`.
- `mlx/backend/rocm/flash_attention_wmma.hip:637-680` rescales the old output accumulator by `scale_reg` before the new P@V contribution; `:689-702` converts P to bf16 for WMMA.
- `mlx/backend/rocm/flash_attention_wmma.hip:778-789` writes the unnormalized output accumulator and `(m_reg,l_reg)` to the partial arrays for each split.
- `mlx/backend/rocm/flash_attention_wmma.hip:842-892` finds `M=max(m_s)`, computes `scale_s=exp2((m_s-M)*LOG2E)`, accumulates `N=sum(scale_s*O_s)` and `L=sum(scale_s*l_s)`, then writes `N/L` and `M+log(L)`.
- Recurrence verdict: the combine is algebraically equivalent to the single-pass online-softmax recurrence for disjoint K splits. It is not bit-exact: the split boundaries change floating-point reassociation and the bf16 P conversion at `:689-702` occurs before the merge.

## Defect read

- The target face has `H=24` query heads and `KV=8` K/V heads, so `gqa_factor=3`. The candidate hard-codes four head slots at `:204`, `:1022`, `:1061`, and `:1091`, while `:182-184` computes `reference_head=blockIdx.x*gqa_factor+head_slot` and clamps only the head index.
- The partial-output index at `:781-789` uses `bid_h` but not `bid_kv_h` or `head_slot`. Consequently, slots from different KV heads write the same `(split,query head,query row,head dim)` partial slot.
- The collision set is query heads `3,6,9,12,15,18,21,23`. For example, head `3` is written by `(kv=0,slot=3)` and `(kv=1,slot=0)`; head `23` is written by `(kv=7,slot=2)` and `(kv=7,slot=3)` after the clamp. Thus the end-to-end path does not reproduce the single-pass recurrence even though the combine formula is sound.

## One named change

`NAMED_CHANGE=GQA_DERIVED_HEAD_SLOTS`: replace the hard-coded four-slot reference launch with the actual `params.gqa_factor` slot count and derive the device `head_slots`, host `block.y`, scratch allocation, and route-proof fields from that value. Keep the combine formula unchanged. For this face the launch has three slots per KV head and 24 distinct query-head slots.

## Discriminating prediction

- With only that change, each partial-output slot has one writer per split, and the reference arm should reproduce control stream `adc48af7fc0a03dc` with token IDs `[976,88835,540,52186,382,261,9800,3675]` on the ordered re-screen.
- Source evidence separates the candidate into four split launches and one combine launch per attention call; it does not separate their wall costs. The observed overhead remains launch-plus-combine overhead, unmeasured per part, with no speed sentence.

SCOPE=read=COMPLETE; new_build=NOT_RUN; timed_card=NOT_RUN; decode=FROZEN; pr=NONE; merge=NONE; anchor=UNCHANGED; board_relabel=NONE; vllm=UNTOUCHED.
