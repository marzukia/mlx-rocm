# R40aa paper-ceiling audit

STATUS: no card, no build, no PR, no merge, no vLLM change. Only supplied-rate byte ceilings are recomputed. Every revived line uses multiplier 3.16 (= 1790 / 566.5), rate 566.5 GB/s, and label CEILING_NOT_A_SAVING.

UNTOUCHABLE MEASURED WALLS:
- R40-v2 unroll: MEASURED_WALL; UNTOUCHABLE_NOT_RECOMPUTED.
- R37 register-resident: MEASURED_WALL; UNTOUCHABLE_NOT_RECOMPUTED.
- R40t re-tile: MEASURED_WALL; UNTOUCHABLE_NOT_RECOMPUTED.
- R40w fragment instance: MEASURED_WALL; UNTOUCHABLE_NOT_RECOMPUTED.
- R40x fragment instance: MEASURED_WALL; UNTOUCHABLE_NOT_RECOMPUTED.
- R40f regression: MEASURED_WALL; UNTOUCHABLE_NOT_RECOMPUTED.
- R40h regression: MEASURED_WALL; UNTOUCHABLE_NOT_RECOMPUTED.
- R40i regression: MEASURED_WALL; UNTOUCHABLE_NOT_RECOMPUTED.
- M-tile builds: MEASURED_WALL; UNTOUCHABLE_NOT_RECOMPUTED.
- split builds: MEASURED_WALL; UNTOUCHABLE_NOT_RECOMPUTED.
- batching prices: MEASURED_WALL; UNTOUCHABLE_NOT_RECOMPUTED.
- dispatch prices: MEASURED_WALL; UNTOUCHABLE_NOT_RECOMPUTED.

REVIVED CEILINGS, RANKED BY CORRECTED CEILING ASCENDING:
- Rank 1: one DW slice / K prefetch component; bytes=1530082099.2; byte model=384 workgroups; 7.6 causal-visible chunks; 32 layers; 16384 B per chunk; BF16 tile geometry; full-tile upper bound; no measured wall; occupancy cost excluded; supplied-rate=0.8547944688268155 ms; multiplier=3.16 (= 1790 / 566.5); corrected=2.701150521492737 ms at 566.5 GB/s; headroom vs 22.5116=19.810449478507266 ms; headroom vs 25.6398=22.938649478507266 ms; room=BELOW_TRAFFIC_ROOM; funding=REVIVED_BUT_NOT_SUFFICIENT_ALONE; label=CEILING_NOT_A_SAVING; members=R15 K prefetch component; R27 a-kv-lds-staging component.
- Rank 2: occupancy-neutral global V double buffer; bytes=3060164198.4; byte model=384 workgroups; 7.6 causal-visible chunks; 32 layers; 32768 B per chunk; BF16 K/V tile geometry; full-tile upper bound; no measured wall; occupancy cost excluded; supplied-rate=1.709588937653631 ms; multiplier=3.16 (= 1790 / 566.5); corrected=5.402301042985474 ms at 566.5 GB/s; headroom vs 22.5116=17.109298957014527 ms; headroom vs 25.6398=20.237498957014527 ms; room=BELOW_TRAFFIC_ROOM; funding=REVIVED_BUT_NOT_SUFFICIENT_ALONE; label=CEILING_NOT_A_SAVING; members=R15 global V double buffer; R27 a-kv-lds-staging component.
- Rank 3: minimal S/V subset, 31 WMMA launches; bytes=4446801100.8; byte model=384 workgroups; 7.6 causal-visible chunks; 31 WMMA launches; 49152 B per chunk; full-tile upper bound; no measured wall; supplied-rate=2.484246425027933 ms; multiplier=3.16 (= 1790 / 566.5); corrected=7.850218703088268 ms at 566.5 GB/s; headroom vs 22.5116=14.661381296911733 ms; headroom vs 25.6398=17.789581296911734 ms; room=BELOW_TRAFFIC_ROOM; funding=REVIVED_BUT_NOT_SUFFICIENT_ALONE; label=CEILING_NOT_A_SAVING; members=R32 minimal_SV_subset 31-layer model.
- Rank 4: minimal S/V subset, 32 layers; bytes=4590246297.6; byte model=384 workgroups; 7.6 causal-visible chunks; 32 layers; 49152 B per chunk; full-tile upper bound; no measured wall; supplied-rate=2.564383406480447 ms; multiplier=3.16 (= 1790 / 566.5); corrected=8.103451564478213 ms at 566.5 GB/s; headroom vs 22.5116=14.408148435521788 ms; headroom vs 25.6398=17.536348435521788 ms; room=BELOW_TRAFFIC_ROOM; funding=REVIVED_BUT_NOT_SUFFICIENT_ALONE; label=CEILING_NOT_A_SAVING; members=R32 minimal_SV_subset 32-layer model.
- Rank 5: full-tile S_global output-store bound; bytes=7650410496; byte model=384 workgroups; 7.6 causal-visible chunks; 32 layers; 81920 B per chunk; full-tile S_global upper bound; causal reduction not assumed; R19 final-write component excluded; supplied-rate=4.273972344134078 ms; multiplier=3.16 (= 1790 / 566.5); corrected=13.505752607463688 ms at 566.5 GB/s; headroom vs 22.5116=9.005847392536314 ms; headroom vs 25.6398=12.134047392536313 ms; room=WITHIN_TRAFFIC_ROOM; funding=REVIVED_CANDIDATE_NOT_A_SAVING; label=CEILING_NOT_A_SAVING; members=R27 d-output-store-width.
- Rank 6: full S/V upper bound, 31 WMMA launches; bytes=10375869235.2; byte model=384 workgroups; 7.6 causal-visible chunks; 31 WMMA launches; 114688 B per chunk; full-tile upper bound; causal masking may reduce reads; occupancy cost excluded; supplied-rate=5.796574991731844 ms; multiplier=3.16 (= 1790 / 566.5); corrected=18.317176973872627 ms at 566.5 GB/s; headroom vs 22.5116=4.1944230261273745 ms; headroom vs 25.6398=7.322623026127374 ms; room=INCONSISTENT_EXCEEDS_TRAFFIC_ROOM; funding=NOT_FUNDED_INCONSISTENT; label=CEILING_NOT_A_SAVING; members=R32 full_SV_upper_bound 31-layer model.
- Rank 7: full S/V upper bound, 32 layers; bytes=10710574694.4; byte model=384 workgroups; 7.6 causal-visible chunks; 32 layers; 114688 B per chunk; full-tile upper bound; causal masking may reduce reads; occupancy cost excluded; supplied-rate=5.9835612817877095 ms; multiplier=3.16 (= 1790 / 566.5); corrected=18.908053650449162 ms at 566.5 GB/s; headroom vs 22.5116=3.6035463495508395 ms; headroom vs 25.6398=6.731746349550839 ms; room=INCONSISTENT_EXCEEDS_TRAFFIC_ROOM; funding=NOT_FUNDED_INCONSISTENT; label=CEILING_NOT_A_SAVING; members=R32 full_SV_upper_bound 32-layer model; R15 S/V round-trip elimination.
- Rank 8: full S/V+K upper bound, 31 WMMA launches; bytes=11858136268.8; byte model=384 workgroups; 7.6 causal-visible chunks; 31 WMMA launches; 131072 B per chunk; full-tile upper bound; causal masking may reduce reads; occupancy cost excluded; supplied-rate=6.624657133407821 ms; multiplier=3.16 (= 1790 / 566.5); corrected=20.933916541568713 ms at 566.5 GB/s; headroom vs 22.5116=1.577683458431288 ms; headroom vs 25.6398=4.705883458431288 ms; room=INCONSISTENT_EXCEEDS_TRAFFIC_ROOM; funding=NOT_FUNDED_INCONSISTENT; label=CEILING_NOT_A_SAVING; members=R32 SVK_upper_bound 31-layer model; R27 a-kv-lds-staging and c-online-softmax-rescale.
- Rank 9: full S/V+K upper bound, 32 layers; bytes=12240656793.6; byte model=384 workgroups; 7.6 causal-visible chunks; 32 layers; 131072 B per chunk; full-tile upper bound; causal masking may reduce reads; occupancy cost excluded; supplied-rate=6.838355750614524 ms; multiplier=3.16 (= 1790 / 566.5); corrected=21.609204171941897 ms at 566.5 GB/s; headroom vs 22.5116=0.9023958280581041 ms; headroom vs 25.6398=4.030595828058104 ms; room=INCONSISTENT_EXCEEDS_TRAFFIC_ROOM; funding=NOT_FUNDED_INCONSISTENT; label=CEILING_NOT_A_SAVING; members=R32 SVK_upper_bound 32-layer model; R27 a-kv-lds-staging and c-online-softmax-rescale; R15 S/V+K elimination.

FIRST RE-TEST: R15 occupancy-neutral global V double buffer. Its closure rested only on a supplied-rate paper ceiling and it has an occupancy-neutral byte model; no measured wall is used.

SCOPE EXCLUSIONS:
- R27 b-accumulation-fragment: R16 linear block-scaling basis, not a bytes-divided-by-rate ceiling; not recomputed.
- R27 e-wave-scheduling-persistent and the split builds: measured-wall context is untouchable; R19 combine is not a standalone revived closure.
- R39 P convert and R40y traffic model: prior bounds, not closures; their SUPPLIED_RATE_NOT_MEASURED corrections remain in evidence/p13-1218/r40z-resource-read/RATE-CORRECTIONS.md.

CONCLUSION: Data movement alone probably does not reach the operator line. Revived ceilings are ceilings, not savings; inconsistent room fits are not funded.
