# R55b mistral-only bar experiment terminal

STATUS: INSTRUMENT_FINDING; partition_published=False.
MACHINE TIME: {"done": "2026-12-20T01:35:01Z", "seconds": 10.0, "start": "2026-12-20T01:34:51Z"}.
PROVENANCE: {"analyzer_md5": "ffcec1529df501b576bb0a2b20de5dc9", "analyzer_repo_head": "d3a97051a34be597917e078ae1734c7ae816497e", "probe_md5": "5980e987db473dfabde918daa1f09197", "profiler_md5": "132cb6a860aa84f0457251da97f6aa73", "profiler_support_banner_present": true, "prompt_file_md5": "ebcf931fa66a1a86b4c1e444d4fd968c", "repo_head": "d3a97051a34be597917e078ae1734c7ae816497e", "wheel_so_md5": "7f741814096164ab1883328c11882965"}.
ERRORS: ["mistral-7b:profiled:ARM_VALIDITY_FAIL", "mistral-7b:REP_2:OUTPUT_STREAM_MISMATCH"].
FACE mistral-7b: {"complete": true, "prompt_sha256": "69095c639045b164f4e2e1cc7b82f050c28bf1057d9dc847abfadebeba38378e", "steady": {"median_ms": 309.00123715400696, "n": 9, "spread_ms": 18.274212023243308, "walls_ms": [292.15603205375373, 293.51206007413566, 307.1289521176368, 310.0009299814701, 310.2764019276947, 310.43024407699704, 309.00123715400696, 299.26463193260133, 309.47974417358637]}, "valid": true, "wall_gate": {"accepted_ms": 328.681010985747, "bank_evictions_per_rep": 219, "bank_max_ms": 362.35532397404313, "bank_min_ms": 295.2225049957633, "churn_counter_match": true, "churn_state_label": true, "delta_ms": -19.67977383174002, "median_ms": 309.00123715400696, "pass": true, "reason": null, "status": "PASS"}, "wheel_so_md5": "7f741814096164ab1883328c11882965"}
COVERAGE mistral-7b: {"band": [0.85, 1.0], "gpu_total_ms": 456.76466600000003, "ok": true, "profiled_wall_total_ms": 491.0569249186665, "ratio": 0.9301664284149007}
PARTITION mistral-7b: NOT_PUBLISHED
READS: {"a_matrix_dense_60_percent_phi4": {"reason": "instrument gate failed", "status": "NOT_EVALUABLE"}, "b_dequant_staging_20_percent": {"reason": "instrument gate failed", "status": "NOT_EVALUABLE"}, "c_attention_20_percent": {"reason": "instrument gate failed", "status": "NOT_EVALUABLE"}, "d_wide_small_op_launch_tax": {"reason": "instrument gate failed", "status": "NOT_EVALUABLE"}, "e_instrument_finding": {"errors": ["mistral-7b:profiled:ARM_VALIDITY_FAIL", "mistral-7b:REP_2:OUTPUT_STREAM_MISMATCH"], "status": "FIRED"}}.
No speed sentence, anchor percentage, PR, answer-key change, or engine change is published.

PROFILER GATE: support_banner=true csv_rows=4661 kernel_rows=4661 coverage_ratio=0.9301664284149007 band=0.85-1.0 status=PASS; partition_withheld=OUTPUT_STREAM_MISMATCH_AND_PROFILED_ARM_VALIDITY_FAIL.
DRY RUN: requested_allocation_bytes=117440512 actual_allocation_nbytes=117440512 status=DRY_RUN_OK; weight_file_bytes=4077480215 active_loaded_bytes=4194836488.
R55B SCOPE: mistral-7b only, one face per session, paired arms, three attempts of 90 s maximum; actual elapsed 10 s. Profiled rep 2 died with the 117440512-byte HBM allocation failure; the mistral partition stands down and the memory class is the named finding.
