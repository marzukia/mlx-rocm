# R62 pre-registered order

Source: Cloudy fleet say at 2026-12-20T02:46:39.872Z, Discord wake msgId 1584039367041880197. R60 bank head 8057feb; R60 candidate code commit 74a8196.

Cloudy accepts that removing the Mrun==977 guard restores the graded cache state and proves the guard was the cache bypass. Cloudy also accepts that the GQA attention change is a measured loss: paired attempt 2 control median 152.76363457087427 ms versus candidate 208.85328494478017 ms, delta 56.0896503739059 ms, with bit-identical answers. The R58 environment independently measured a 44.375 ms loss. The traffic-only prediction is refuted; the grouping mechanism is unproven.

Cloudy corrects the R59 environment-shift claim. The byte-identical board control at 152.76363457087427 ms is inside the accepted 155.2205 ms +/- 5.45 ms band. Cross-session steady-median scatter for this face is about 148.7 to 155.8 ms, so paired in-session controls are mandatory.

R62(A): revert the GQA attention commits 3686d69 and 55a7c41 on the lane as an applied rollback-to-known-good commit. Keep the R58 evidence and the R60 Mrun==977 revert. Rebuild with the same corrected recipe and prove the lane clean against a same-session board-binary control. Budget: two builds x 60 s and two runs x 15 s. The paired control decides the result; no new gate or answer-key change.

Clean proof requires five reps with steady n=4, hits [0,125,125,125,125], inserts [125,0,0,0,0], zero evictions, cache_bytes_peak=6272581632, dcache stats present, and stream SHA 3cb65cad26f0a517. The rollback steady median must be inside the paired board control scatter. Print the paired control and historical accepted 155.2205 ms side by side, never blended.

R62(B): after A, do free zero-card trace mining of evidence/p13-1218/r55-phi4/profile/phi4-mini/trace/1962780_kernel_trace.csv. For kernel_sdpa_flash_wmma and the dense Cijk GEMM family, report Grid_Size_X/Y/Z, Workgroup_Size_X, LDS_Block_Size, Scratch_Size, VGPR/Accum_VGPR, and per-launch duration distributions. Compute blocks per launch, threads per launch, and work per block, compare the families, and give one discriminating prediction in ms/step for the next candidate.

R62(C): hold the 419-guard/route-extension work under the operator prefill-bar order. No PR and no answer-key change. Report machine time as START/DONE windows per build and per run.
