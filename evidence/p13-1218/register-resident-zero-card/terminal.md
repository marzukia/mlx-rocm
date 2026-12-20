# Register-resident rewrite zero-card page

STATUS: ZERO_CARD_BENEFIT_UNPROVEN. This is a source and arithmetic page, not a build or a card run. No PR merge-table change, decode, answer-key, anchor, or vLLM change.

## Exact fragment plan

- Keep BM=64, BN=64, WT=16, DW=128, four waves of 32 lanes, and the existing K/V and O accumulator layout. Each wave owns a 16x64 score tile as four 16x16 f32 accumulator fragments. No S store to LDS or global scratch is in this plan.
- Keep those fragments live through softmax and P-at-V. Apply the online-softmax row mapping and shuffle reductions to fragment elements; convert P to the bf16 input fragment class immediately before P-at-V. Reuse storage only where the compiler proves the conversion safe. V remains staged in LDS.
- The required layout proof is the row-to-fragment mapping. If the rocWMMA fragment layout cannot provide it without an LDS round trip, this plan is not viable.

## Register budget

- The removed score tile is 64*64*4 = 16,384 B per workgroup. Four waves x 32 lanes give 128 lanes; each wave owns 16*64*4 = 4,096 B, so the per-lane allowance is 4,096/32 = 128 B = 32 f32 = 32 VGPR.
- The measured R106 candidate uses 160 VGPR against a 256 cap, leaving 96 VGPR before the new persistent fragments. The existing m/l/scale state and transient fragments are already represented in that measurement and are not charged twice.
- Four f32 fragments need 4*8 = 32 VGPR per lane. The optimistic planning total is 160+32 = 192 VGPR, leaving 64. A separate bf16 P input set adds another 32 VGPR, giving 224 and leaving 32. Layout temporaries and compiler allocation are not proven; the build must print actual VGPR.

## Removed fence

- The primary removed fence is the S-store __threadfence() + rocwmma::synchronize_workgroup() pair at candidate source lines 303-304. The scalar P-convert pair at lines 454-455 also disappears. K/V staging and O-rescale synchronization remain.

## Measured bar

- Measured baseline=34.350711 ms/pass; R106 loss=41.095059-34.350711=6.744348 ms/pass. Required bar=34.350711-6.744348=27.606363 ms/pass. A proper rewrite must be below 27.606363 ms/pass, not merely below the 28.8 ceiling.

## Benefit decision

- R106 did not enable FA_PROFILE, so there is no phase-cost measurement for the removed operations. The page therefore cannot show a mechanism worth more than 6.744348 ms/pass. ZERO_CARD_BENEFIT_UNPROVEN; no build on a hunch. Cloudy's closure condition is met; his stated next campaign targets are matrix 9.78 ms/pass and outside-kernel 25.2 ms/pass.

CARD_MINUTES=0; BUILD=NONE; PR_MERGE=NONE; DECODE_FROZEN=true; ANSWER_KEY=UNCHANGED; VLLM=UNTOUCHED; ANCHOR=UNCHANGED.
