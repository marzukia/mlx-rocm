# R27 attention inner-loop family read — no card

STATUS: FILE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; R27_INNER_LOOP_FAMILY_PRICED.

CLASS CEILING: read-input deficit=18.057157000 ms; current-build range=18.275149000-19.055149000 ms; gate need=17.80 ms; member bar=8.0 ms. Label=CEILING_CONTEXT_FULL_CLOSURE_NOT_SAVING.

CLOSURE RULE: NO_MEMBER_CLOSES_UNBUILT. Every member has measured_candidate=NONE and closure=UNBUILT_NO_MEMBER_CLOSES_UNBUILT.

- a-kv-lds-staging: How K/V tiles reach LDS/registers: packed read versus full-width staging. price_ms=6.838355751; status=PRICED_SHORT_UNBUILT; basis=R15 full S+V+K bandwidth-equivalent traffic; global V prefetch and one-DW components are also printed. PREDICTION: A global V double buffer can hide no more than 1.710 ms of V round-trip traffic; the full S+V+K member remains below 8 ms before occupancy cost. Source: evidence/p13-1218/r15-memory-read/read.md.
  Components: {"global_v_prefetch": 1.709588937653631, "one_dw_slice": 0.8547944688268155}.
- b-accumulation-fragment: Accumulation form and fragment count at frozen 16384 B LDS and 4 blocks/CU. price_ms=13.860000000; status=BUILD_CANDIDATE_UNBUILT; basis=R16 BM=128 linear block-scaling ceiling; reference-rate parity is context only. PREDICTION: At frozen 16384 B LDS and 4 blocks/CU, BM=128 halves workgroups from 384 to 192; linear scaling predicts 13.860 ms while output pins must remain exact. Source: evidence/p13-1218/r16-parallel-decomposition/r16_price.json.
  Reference parity context: 18.275149000 ms.
- c-online-softmax-rescale: Online-softmax rescale pass and its named barrier class. price_ms=6.838355751; status=PRICED_SHORT_UNBUILT; basis=R15 full S+V+K barrier-traffic ceiling; R19 split combine component is printed separately. PREDICTION: A split-key combine with two partial O/meta states costs 0.980836398 ms; the full S+V+K barrier traffic is 6.838 ms, so rescale alone is PRICED_SHORT. Source: evidence/p13-1218/r15-memory-read/read.md and evidence/p13-1218/r19-split-key-read/r19_price.json.
  Components: {"combine_read_final_write": 0.544897287150838, "split_combine_with_partial_writes": 0.9808363977653631}.
- d-output-store-width: Output store width and its traffic. price_ms=4.273972344; status=PRICED_SHORT_UNBUILT; basis=R15 full-tile S_global traffic ceiling; R19 final normalized write is context. PREDICTION: Full-tile S_global traffic is 4.274 ms bandwidth-equivalent and the final normalized write is 0.544897287 ms, so output-width reduction is PRICED_SHORT. Source: evidence/p13-1218/r15-memory-read/read.md and evidence/p13-1218/r19-split-key-read/r19_price.json.
  Components: {"final_normalized_write": 0.544897287150838, "split_combine_with_partial_writes": 0.9808363977653631}.
- e-wave-scheduling-persistent: Wave scheduling and persistent-workgroup form. price_ms=12.879163602; status=BUILD_CANDIDATE_UNBUILT; basis=R19 split=2 priced saving; prior R18/R20b measured walls are negative context, not closure. PREDICTION: Split=2 persistent workgroups price 12.879163602 ms; prior split walls of 1.319705 and 1.912061 ms are measured negative context, not closure. Source: evidence/p13-1218/r19-split-key-read/r19_price.json and evidence/p13-1218/r20b-card/RESULTS.md.
  Prior measured context: {"r18_median_paired_saving": -2.1617149468511343, "r20b_split2_wall": 1.319705042988062, "r20b_split4_wall": 1.9120610086247325}.

R22 IDENTITY: the earlier launch-reduction multiplication is not a ceiling. The reference uses more launches, so the deficit is per-launch duration. R22's two-launch reference-shaped form is withdrawn for inner-loop re-arguing.

CAVEATS: bandwidth-equivalent prices use R15's Cloudy-supplied 1.79 TB/s and workgroup/chunk/layer inputs; they are not new kernel measurements. Prior built negatives are context and do not close a new R27 member. No speed sentence, anchor percentage, build, PR, merge, or new GPU run is claimed.
