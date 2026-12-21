# R22 attention instruction/fragment-form read — no card

STATUS: FILE_READ_COMPLETE; RULED_ACCEPTED_AS_READ; CONSERVATIVE_LAUNCH_COUNT_CEILING_STRUCK; ATTENTION_NOT_CLOSED; NO_CARD; NO_BUILD; NO_GPU_RUN.

PROVENANCE: source `mlx/backend/rocm/flash_attention_wmma.hip` at banked kernel head 4b7792718429bc4ef74401b2fe5d59f95b37df39; banked inputs are R6 attention-class rows, R146 reference rows, and R16 normalized-work/FLOP records. No new measurement was performed.

SHIPPED FORM: `WT=16`, `BLOCK_M=64`, `BLOCK_N=64`, `DW=64`, four 16-row waves on the RDNA path, and 64 independent rocWMMA 16x16x16 matrix operations per wave per 64-column K chunk. Each operation is `2*16*16*16 = 8192` FLOPs; one wave therefore represents 524288 FLOPs and four waves represent 2097152 FLOPs per workgroup per chunk. The shipped phi4 attention class has 95 launches and 28.500003799999995 ms; the banked reference attention class has 64 launches and 9.428890000000003 ms.

MEMBER TO PRICE: the reference-shaped two-launch instruction/fragment form named by the R6 read. It must preserve the banked output and the 16384 B request and must not use block-count scaling. This is a design member, not an assertion that the reference kernel is already present in our engine.

LAUNCH-COUNT CEILING: our mean attention-class cost is `28.500003799999995/95 = 0.30000004 ms/launch`; the reference mean is `9.428890000000003/64 = 0.14732640625 ms/launch`. The launch reduction is `95-64 = 31`. Applying our mean cost to those 31 launches gives a ceiling of `31*0.30000004 = 9.30000124 ms`, leaving a residual of 19.20000256 ms. This is a launch-count ceiling, not a measured candidate result.

FLOP-NORMALIZED CONTEXT: R16's banked normalized work is 0.363606822912 TFLOP/pass, equivalent to 44385598.5 normalized 8192-FLOP operations; it is not a trace-count claim. The corresponding effective rates are 12.7581324362 TFLOP/s for our 28.5000038 ms class and 38.5630570419 TFLOP/s for the reference 9.42889 ms class. A same-work reference-rate ceiling gives `28.500003799999995-9.428890000000003 = 19.0711138 ms` of saving. Cross-implementation rates are context only because the decompositions differ.

RULING ADDENDUM 10:42Z: Cloudy accepted this read but struck the 9.30000124 ms class-average ceiling. The only surviving fragment/structure ceiling is the reference-rate value `19.0711138 ms`. `NO_BUILD` on the 9.30 ms figure; `ATTENTION_STATUS=NOT_CLOSED`; every mechanism tried is priced short. R24 is the priority no-card launch-path coverage read, and R25 is queued behind it. No anchor percentage, build, or merge is claimed.

FALSIFICATION: any later authorised member must retain exact stream and logits, keep dynamic LDS at or below 16384 B, and report a measured saving below 8 ms as `PRICED_SHORT` with no build. The R16 and R19 linear block-count predictions remain negative context and are not reused here.
