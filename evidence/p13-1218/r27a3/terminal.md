# ROUND 27 terminal

Provenance: extract_md5=5febe9c400f9ee8cc166f3399bd517e0; replay_md5=2809fa54b5e69f8340cbd518468932ef; analyze_md5=f0ad6481db9aa8994b3f15b28aec593e; wheel_so_md5=7f741814096164ab1883328c11882965.
Machine time: start=10:02:15; done=10:02:35; seconds=20.
SHAPE DIGEST: d0095c751a868b1d452bdfbe1b91d050db3cb17f2208ef869998d042592438be.
ARM class_index=0 arm=dense_ref median_full_list_ms=3.813149 spread_full_list_ms=0.836685 per_launch_ms=0.123005 allocation_bytes=30879744 live_with_outputs_bytes=None live_after_free_bytes=None active_after_alloc_bytes=None.
ARM class_index=0 arm=quantized_q4 median_full_list_ms=9.082493 spread_full_list_ms=1.264404 per_launch_ms=0.292984 allocation_bytes=46215168 live_with_outputs_bytes=4597621160 live_after_free_bytes=4547813752 active_after_alloc_bytes=4087472136.
COMPARE class_index=0 quantized_over_dense=2.381888 quantized_weighted_per_layer_ms=0.283828 dense_weighted_per_layer_ms=0.119161.
DEGENERACY class_index=0 flops_per_launch_gflops=18.440 dense_implied_tflops_per_s=149.915 quantized_implied_tflops_per_s=62.940.
ARM class_index=2 arm=dense_ref median_full_list_ms=7.672456 spread_full_list_ms=0.656443 per_launch_ms=0.239764 allocation_bytes=47464448 live_with_outputs_bytes=None live_after_free_bytes=None active_after_alloc_bytes=None.
ARM class_index=2 arm=quantized_q4 median_full_list_ms=75.299788 spread_full_list_ms=2.177814 per_launch_ms=2.353118 allocation_bytes=73023488 live_with_outputs_bytes=4411351048 live_after_free_bytes=4411351048 active_after_alloc_bytes=4091011080.
COMPARE class_index=2 quantized_over_dense=9.814301 quantized_weighted_per_layer_ms=2.353118 dense_weighted_per_layer_ms=0.239764.
DEGENERACY class_index=2 flops_per_launch_gflops=30.734 dense_implied_tflops_per_s=128.183 quantized_implied_tflops_per_s=13.061.
ARM class_index=1 arm=dense_ref median_full_list_ms=9.216569 spread_full_list_ms=0.352557 per_launch_ms=0.297309 allocation_bytes=72341504 live_with_outputs_bytes=None live_after_free_bytes=None active_after_alloc_bytes=None.
ARM class_index=1 arm=quantized_q4 median_full_list_ms=22.751317 spread_full_list_ms=0.624161 per_launch_ms=0.733913 allocation_bytes=113235968 live_with_outputs_bytes=5321220600 live_after_free_bytes=5321220600 active_after_alloc_bytes=4106313736.
COMPARE class_index=1 quantized_over_dense=2.468523 quantized_weighted_per_layer_ms=0.710979 dense_weighted_per_layer_ms=0.288018.
DEGENERACY class_index=1 flops_per_launch_gflops=49.174 dense_implied_tflops_per_s=165.397 quantized_implied_tflops_per_s=67.002.
ARM class_index=3 arm=dense_ref median_full_list_ms=19.977803 spread_full_list_ms=0.884123 per_launch_ms=0.644445 allocation_bytes=138680320 live_with_outputs_bytes=None live_after_free_bytes=None active_after_alloc_bytes=None.
ARM class_index=3 arm=quantized_q4 median_full_list_ms=224.459528 spread_full_list_ms=10.268928 per_launch_ms=7.240630 allocation_bytes=220469248 live_with_outputs_bytes=5102919688 live_after_free_bytes=4142489608 active_after_alloc_bytes=4110475272.
ARM class_index=3 arm=quantized_q4_default median_full_list_ms=225.984394 spread_full_list_ms=11.095052 per_launch_ms=7.289819 allocation_bytes=220469248 live_with_outputs_bytes=5102919688 live_after_free_bytes=4142489608 active_after_alloc_bytes=4110475272.
COMPARE class_index=3 quantized_over_dense=11.235446 quantized_weighted_per_layer_ms=7.014360 dense_weighted_per_layer_ms=0.624306.
DEGENERACY class_index=3 flops_per_launch_gflops=98.348 dense_implied_tflops_per_s=152.609 quantized_implied_tflops_per_s=13.583.
PIN COMPARISON class_index=3 default_over_pin0=1.006794 slower_fraction=0.006794 status=PIN_QUESTION_CLOSED action=within 10 percent; pin question closed for this campaign.
WEIGHTED SUM: dense_ms_per_layer=1.271249 quantized_ms_per_layer=10.362285 layer_wall_ms=4.5413 unit_crosscheck_ok=True.
READ: status=INSTRUMENT_NOT_COMPARABLE; read=READ_C_INSTRUMENT_NOT_COMPARABLE; action=instruments are not comparable; name the differing state before interpretation.
STATE DIFFERENCE: quantized packed-weight allocation and dequant-cache state versus the accepted dense bank; per-arm active, peak, and cache bytes are banked.
REFERENCE: dense values come from accepted r26a3 with pin=0; quantized arms use real q8full model weights re-quantized to affine 4-bit. Packed-weight engine reproduction is limited to the selected projections.
No anchor percentage, PR, merge, or graded-gain claim is made by this terminal.
