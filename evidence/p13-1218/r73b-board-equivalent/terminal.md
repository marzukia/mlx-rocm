# R73b detached board-source battery terminal

STATUS: R73B_PARTIAL_MIXED. Session 2026-12-20T04:47:05Z to 2026-12-20T04:51:32Z; elapsed 267 s; cap 720 s; cap stops=0.

BINARY: detached head 6312ad6caa61cd0ac3103a50b44f91c49a9c48e5. Expected board version 0.32.3.dev20261219+6312ad6c; printed version 0.32.3.dev20261220+6312ad6c. Expected board .so MD5 7f741814096164ab1883328c11882965; actual .so MD5 adecf60f6f57b937d552b2a6079384c3. Cloudy's version-differs clause applies, so the wheel is labelled BOARD_SOURCE_EQUIVALENT, not BOARD_IDENTICAL. Build completed at 04:50:05Z with rc=0.

PRE-REGISTERED READS:
- Mistral-7b: both processes fail at rep 1 with RuntimeError malloc_async unable to allocate 117440512 bytes (HBM full after cache reclaim). Under Cloudy's board-equivalent read, this is a pre-existing defect, not a regression caused by the rolled-back residency change. Memory work re-opens as a defect hunt with per-rep device bytes.
- Llama31-8b: process 1 fails at rep 6 with the same 117440512-byte allocation error after five steady reps; process 2 completes 10 reps with valid=True and complete=True. The face does not satisfy the two-process complete-steady-reps read, so the two-face result is MIXED rather than a clean regression or pre-existing-defect verdict.
- Previously clearing faces: phi4 remains inside its stated scatter at 152.44924102444202 ms versus R70 152.92702848091722 ms, delta -0.4777874564752 ms within +/-5.45 ms. Other R70-clearing face deltas are context only because no additional scatter band was supplied: llama32 -0.6848748307675 ms, gemma +1.1216851416975 ms, qwen35 +0.5908404709771 ms, nemotron +0.2889445750043 ms. No instrument finding is claimed from those deltas.

SUMMARY:
- Complete matched-position reads: llama32-3b, phi4-mini, gemma-4-e4b, qwen35-4b, nemotron-e4b.
- Below 80% line: phi4-mini.
- Ungraded or partial: mistral-7b, llama31-8b.
- The raw analyzer's summary includes llama31-8b in faces_meeting_80_percent because partial matched positions exist; that list is not a verdict. Llama31 remains UN_GRADED under the required two-process complete gate.

POPULATION: complete faces use processes [1, 2], attempt session 2026-12-20T04:47:05Z, and matched positions [1, 2, 3, 4, 5, 6, 7, 8, 9]. Llama31 partial context uses the same processes and session with matched positions [1, 2, 3, 4, 5].

FACE llama32-3b STATUS MATCHED_POSITION_READ_COMPLETE COUNTER_CLASS CACHE_COUNTER_VERIFIED median_over_positions_ms=125.4796605790034 gap_to_80_ms=-25.728823666907147 gap_to_100_ms=4.512873182274944 percent_reference=96.40350223976452
FACE phi4-mini STATUS MATCHED_POSITION_READ_COMPLETE COUNTER_CLASS CACHE_COUNTER_VERIFIED median_over_positions_ms=152.44924102444202 gap_to_80_ms=25.226087971606702 gap_to_100_ms=50.67071858217376 percent_reference=66.76223624225864
FACE mistral-7b STATUS UN_GRADED_ALLOCATION_FAILURE COUNTER_CLASS UN_GRADED_ALLOCATION_FAILURE median_over_positions_ms=None both_processes_fail_at_rep_1=true failing_allocation_bytes=117440512
FACE llama31-8b STATUS UN_GRADED_PARTIAL_CONTEXT_ONLY COUNTER_CLASS UN_GRADED_ALLOCATION_FAILURE median_over_positions_ms=292.2848699381575 matched_positions=[1, 2, 3, 4, 5] gap_to_80_ms=-151.33772963818728 gap_to_100_ms=-62.61320972291833 percent_reference=121.42198114331617 process_1_failure_rep=6 process_2_complete=true
FACE gemma-4-e4b STATUS MATCHED_POSITION_READ_COMPLETE COUNTER_CLASS INERT_COUNTERS_NOT_CACHE_COUNTER_VERIFIED median_over_positions_ms=183.7208280339837 gap_to_80_ms=-130.39453099155492 gap_to_100_ms=-67.57145918644719 percent_reference=136.7794222949769
FACE qwen35-4b STATUS MATCHED_POSITION_READ_COMPLETE COUNTER_CLASS INERT_COUNTERS_NOT_CACHE_COUNTER_VERIFIED median_over_positions_ms=262.57485791575164 gap_to_80_ms=-54.00444756280285 gap_to_100_ms=9.311413532908034 percent_reference=96.45380612339677
FACE nemotron-e4b STATUS MATCHED_POSITION_READ_COMPLETE COUNTER_CLASS INERT_COUNTERS_NOT_CACHE_COUNTER_VERIFIED median_over_positions_ms=183.89282457064837 gap_to_80_ms=-86.82747890074683 gap_to_100_ms=-32.68341820646779 percent_reference=117.77307966353598

MEDIAN-OF-PROCESS-MEDIANS IS RETIRED FROM VERDICT LINES. Each reported wall is the median of per-position means over matched positions; the process and attempt-session population is named above. Raw arms and per-rep route counters remain in attempt1/.

R72 remains ON HOLD. R71 remains ACCEPTED DEAD with all-zero output; no retune, rerun, or quoted wall. Cloudy's R73-B self-report classifies the earlier digest gate as a vacuous-gate defect. Strategy audit ticket 4161 remains open. No PR, answer-key change, precision move, anchor change, or vLLM touch.
