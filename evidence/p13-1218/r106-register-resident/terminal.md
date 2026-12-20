# R106 register-resident attention terminal

R106 RESULT: R106_ATTENTION_BAR_NOT_MET; unprofiled identity gate=PASS; attention bar=30.00 ms/pass; bar_met=false.

IDENTITY: control and candidate unprofiled output stream sha=adc48af7fc0a03dc and logits sha256=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 match; all steady rep stream hashes match. Profiled digests are context only.

WALL PAIR (raw unprofiled medians, not a speed claim): control=153.039043 ms candidate=155.328777 ms. Profiled context only: control=158.172129 ms candidate=166.111399 ms. PERCENTAGE=NONE WALL_SENTENCE=NONE.

CLEAN BASIS: divisor=9; largest inter-kernel gap boundary; every selected pass has 666 prefill rows and 125 matrix launches. Cold records and decode rows after the boundary are excluded.

ATTENTION BAR: control=34.350711 ms/pass; candidate=41.095059 ms/pass; bar=30.00 ms/pass; ceiling=38.2 - 9.4 = 28.8 ms/pass; bar_met=false.

CLASS TOTALS: aggregate kernel milliseconds and launches per clean pass.
- matrix: control launches_per_pass=125.000000 gpu_ms_per_pass=68.327991; candidate launches_per_pass=125.000000 gpu_ms_per_pass=79.929999; candidate_minus_control_ms_per_pass=11.602008.
- weight_unpack_dequant: control launches_per_pass=1.000000 gpu_ms_per_pass=0.033800; candidate launches_per_pass=1.000000 gpu_ms_per_pass=0.032489; candidate_minus_control_ms_per_pass=-0.001311.
- copies_staging: control launches_per_pass=290.000000 gpu_ms_per_pass=6.296367; candidate launches_per_pass=290.000000 gpu_ms_per_pass=6.304606; candidate_minus_control_ms_per_pass=0.008239.
- normalisation_rope_small: control launches_per_pass=219.000000 gpu_ms_per_pass=6.183631; candidate launches_per_pass=219.000000 gpu_ms_per_pass=5.709215; candidate_minus_control_ms_per_pass=-0.474417.

LAYOUT/VGPR: candidate dynamic_smem=49152 B; global_scratch=0 B; state_lds=16384 B; score_store=lds; attention WMMA VGPR=['160']; control VGPR=['168']. Requested shared memory and VGPR are printed from the artifacts.

PREDICTION: attention_bar_met=false; identity_pass=true; finding=R106_ATTENTION_BAR_NOT_MET. No speed sentence is published.

BUILD: attempt1 start_iso=2026-12-20T14:16:02Z done_iso=2026-12-20T14:18:02Z elapsed_s=120 rc=8; attempt2 head=f08ed68a1a5b830ac156e1e52062e0af13ca5573 so_md5=d0cb27a746cc9829dc43c5a9030bb92a start_iso=2026-12-20T14:18:16Z done_iso=2026-12-20T14:19:32Z elapsed_s=76 rc=0. RUN: all four arms passed and SESSION-DONE printed. Total card seconds=221.

PER-REP COUNTERS: full per-rep wall, hits, inserts, evictions, cache, residency, scratch, stream, and error fields are preserved in results/*.json and summarized in r106-analysis.json.

STATUS: no PR merge, no decode, no answer-key change, no anchor change, no vLLM change. R106 is banked as R106_ATTENTION_BAR_NOT_MET.
