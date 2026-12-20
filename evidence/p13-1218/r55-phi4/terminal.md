# R55 phi4-only bar experiment terminal

STATUS: PARTITION; partition_published=True.
MACHINE TIME: {"done": "2026-12-20T01:34:34Z", "seconds": 11.0, "start": "2026-12-20T01:34:23Z"}.
PROVENANCE: {"analyzer_md5": "ffcec1529df501b576bb0a2b20de5dc9", "analyzer_repo_head": "d3a97051a34be597917e078ae1734c7ae816497e", "probe_md5": "5980e987db473dfabde918daa1f09197", "profiler_md5": "132cb6a860aa84f0457251da97f6aa73", "profiler_support_banner_present": true, "prompt_file_md5": "ebcf931fa66a1a86b4c1e444d4fd968c", "repo_head": "d3a97051a34be597917e078ae1734c7ae816497e", "wheel_so_md5": "7f741814096164ab1883328c11882965"}.
ERRORS: [].
FACE phi4-mini: {"complete": true, "prompt_sha256": "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da", "steady": {"median_ms": 154.31129606440663, "n": 9, "spread_ms": 20.465529058128595, "walls_ms": [158.03003613837063, 145.45517694205046, 150.8248639293015, 153.56369107030332, 165.92070600017905, 160.72793514467776, 154.31129606440663, 151.97186614386737, 154.31688609533012]}, "valid": true, "wall_gate": {"accepted_ms": 155.2205, "band_ms": 5.45, "delta_ms": -0.9092039355933537, "median_ms": 154.31129606440663, "pass": true, "reason": null, "status": "PASS", "warm_path": true}, "wheel_so_md5": "7f741814096164ab1883328c11882965"}
COVERAGE phi4-mini: {"band": [0.85, 1.0], "gpu_total_ms": 1301.9678050000002, "ok": true, "profiled_wall_total_ms": 1479.2716146912426, "ratio": 0.8801411397809795}
CLASS phi4-mini {"class": "matrix_dense", "median_gpu_ms": 89.36795499999992, "median_launches": 383, "median_share_of_unprofiled_C": 0.5792990006016459}
CLASS phi4-mini {"class": "attention", "median_gpu_ms": 39.10441, "median_launches": 97, "median_share_of_unprofiled_C": 0.25096602120324446}
CLASS phi4-mini {"class": "dequant_staging", "median_gpu_ms": 7.714039000000002, "median_launches": 739, "median_share_of_unprofiled_C": 0.04927645735556685}
CLASS phi4-mini {"class": "other", "median_gpu_ms": 7.351641000000005, "median_launches": 675, "median_share_of_unprofiled_C": 0.04745195542292368}
READS: {"a_matrix_dense_60_percent_phi4": {"status": "NOT_FIRED", "target": "GEMM rate at M=977; price against 28.0 ms phi4 needs"}, "b_dequant_staging_20_percent": {"faces": [], "status": "NOT_FIRED", "target": "full-width materialization / cache policy; price against 8.5 ms mistral needs"}, "c_attention_20_percent": {"faces": ["phi4-mini"], "status": "FIRED", "target": "attention core candidate"}, "d_wide_small_op_launch_tax": {"faces": [], "status": "NOT_FIRED", "target": "fusion / launch-count campaign"}, "e_instrument_finding": {"reason": "all wall and coverage gates passed", "status": "NOT_FIRED"}}.
No speed sentence, anchor percentage, PR, answer-key change, or engine change is published.

PROFILER GATE: support_banner=true csv_rows=19821 kernel_rows=19821 coverage_ratio=0.8801411397809795 band=0.85-1.0 status=PASS.
PER-REP NORMALIZATION: kernel name to GPU ms per rep; class share uses the corresponding unprofiled wall C; launch counts and hits/inserts/evictions are retained per rep.
R55 SCOPE: phi4-mini only, one face per session, paired arms, three attempts of 90 s maximum; actual elapsed 11 s from session START/DONE.
