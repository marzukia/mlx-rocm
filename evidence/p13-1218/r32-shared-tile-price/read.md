# R32 shared-tile mechanism price

STATUS: FILE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; R32_SHARED_TILE_PRICE.

PROVENANCE: mlx/backend/rocm/flash_attention_wmma.hip; R9 layout proof and R15 traffic model. Source checks={"r15_supplied_inputs": true, "r9_layout_proof": true, "source_global_scratch_is_SV": true, "source_scratch_constants": true}.

INPUTS: scratch_per_launch_B=6291456; scratch_per_workgroup_B=16384; workgroups=384; causal_visible_chunks=7.6; bandwidth_B_per_s=1790000000000; bandwidth and chunks are SUPPLIED_NOT_MEASURED.

FRACTION ACCOUNTING: the source says the global scratch holds S and V only. Full S/V is 87.500000% of S+V+K; the minimal subset is 37.500000%. At 7.6 chunks, full S/V round-trip traffic is 53.2x the per-launch scratch allocation, so the allocation is 1.879699% of that traffic; S+V+K is 60.8x, so the allocation is 1.644737%.

PRICE TABLE: per-chunk bytes come from the named source model; per-pass bytes use the stated layer denominator.

- model=minimal_SV_subset; layers=31; per_chunk_B=49152; per_layer_B=143445196.8; per_pass_B=4446801100.8; price_ms=2.484246425; branch=PRICED_SHORT; round_trip_multiple_of_scratch_per_launch=22.800000; scratch_fraction_of_round_trip=4.385965%.
- model=minimal_SV_subset; layers=32; per_chunk_B=49152; per_layer_B=143445196.8; per_pass_B=4590246297.6; price_ms=2.564383406; branch=PRICED_SHORT; round_trip_multiple_of_scratch_per_launch=22.800000; scratch_fraction_of_round_trip=4.385965%.
- model=full_SV_upper_bound; layers=31; per_chunk_B=114688; per_layer_B=334705459.2; per_pass_B=10375869235.2; price_ms=5.796574992; branch=UNPRICED_BETWEEN_BANDS; round_trip_multiple_of_scratch_per_launch=53.200000; scratch_fraction_of_round_trip=1.879699%.
- model=full_SV_upper_bound; layers=32; per_chunk_B=114688; per_layer_B=334705459.2; per_pass_B=10710574694.4; price_ms=5.983561282; branch=UNPRICED_BETWEEN_BANDS; round_trip_multiple_of_scratch_per_launch=53.200000; scratch_fraction_of_round_trip=1.879699%.
- model=SVK_upper_bound; layers=31; per_chunk_B=131072; per_layer_B=382520524.8; per_pass_B=11858136268.8; price_ms=6.624657133; branch=UNPRICED_BETWEEN_BANDS; round_trip_multiple_of_scratch_per_launch=60.800000; scratch_fraction_of_round_trip=1.644737%.
- model=SVK_upper_bound; layers=32; per_chunk_B=131072; per_layer_B=382520524.8; per_pass_B=12240656793.6; price_ms=6.838355751; branch=UNPRICED_BETWEEN_BANDS; round_trip_multiple_of_scratch_per_launch=60.800000; scratch_fraction_of_round_trip=1.644737%.

DECISION: primary full-S/V upper bound at 32 layers=5.983561282 ms, branch=UNPRICED_BETWEEN_BANDS. The minimal subset is PRICED_SHORT at 2.564383406 ms (32 layers) and 2.484246425 ms (31 WMMA launches). No model exceeds 8 ms, so above_8ms_candidate=None and the card remains FROZEN_PENDING_CLOUDY_R32_RULING. R28 attempt 4 remains FROZEN_DOWNSTREAM_OF_R32.

CAVEATS: the 1.79 TB/s bandwidth and 7.6 causal-visible chunks are supplied inputs, not new measurements. Full-tile values are upper bounds; causal masking can reduce read passes. The 31-WMMA-launch denominator is shown beside the R15 32-layer model. Scratch allocation and round-trip traffic are different quantities. No build, card, GPU run, PR, merge, anchor percentage, or R28 attempt 4 is claimed.
