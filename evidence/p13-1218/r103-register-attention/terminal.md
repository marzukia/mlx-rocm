# R103 register-resident attention terminal

R103 RESULT: R103_ATTENTION_BAR_NOT_MET; unprofiled identity gate=PASS; attention bar=28.24 ms/pass; bar_met=false.

IDENTITY: control and candidate unprofiled output stream sha=adc48af7fc0a03dc and logits sha256=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 match; all steady rep stream hashes match. Profiled digests are context only.

WALL PAIR (raw unprofiled medians, not a speed claim): control=156.276565 ms candidate=150.066386 ms. Profiled context only: control=164.101246 ms candidate=159.978732 ms. PERCENTAGE=NONE WALL_SENTENCE=NONE.

CLEAN BASIS: divisor=9; largest inter-kernel gap boundary; every selected pass has 666 prefill rows and 125 matrix launches. Cold records and decode rows after the boundary are excluded.

ATTENTION BAR: control=38.519358 ms/pass; candidate=34.953217 ms/pass; required below 28.24 ms/pass; bar_met=false.

CLASS TOTALS: aggregate kernel milliseconds and launches per clean pass.
- matrix: control launches_per_pass=125.000000 gpu_ms_per_pass=68.488657; candidate launches_per_pass=125.000000 gpu_ms_per_pass=69.366195; candidate_minus_control_ms_per_pass=0.877539.
- weight_unpack_dequant: control launches_per_pass=1.000000 gpu_ms_per_pass=0.032662; candidate launches_per_pass=1.000000 gpu_ms_per_pass=0.032951; candidate_minus_control_ms_per_pass=0.000289.
- copies_staging: control launches_per_pass=290.000000 gpu_ms_per_pass=6.763921; candidate launches_per_pass=290.000000 gpu_ms_per_pass=6.335356; candidate_minus_control_ms_per_pass=-0.428566.
- normalisation_rope_small: control launches_per_pass=219.000000 gpu_ms_per_pass=5.719477; candidate launches_per_pass=219.000000 gpu_ms_per_pass=5.751162; candidate_minus_control_ms_per_pass=0.031685.

LAYOUT/VGPR: candidate dynamic_smem=32768 B; state_lds=0 B; attention WMMA VGPR=['168']; control VGPR=['160']. Requested shared memory and VGPR are printed from the artifacts.

PREDICTION: attention_bar_met=false; identity_pass=true; finding=R103_ATTENTION_BAR_NOT_MET. No speed sentence is published.

BUILD: head=ad68af9ff436161a419f2438e5823c3e5a9dc344 so_md5=6f67866e9dd1345dddc0412b82afd469 start_iso=2026-12-20T12:59:02Z done_iso=2026-12-20T12:59:30Z elapsed_s=28. RUN: attempt1 stopped on the board residency-counter gate; attempt2 passed all four arms. Total card seconds across build and both sessions=59.

PER-REP COUNTERS: full per-rep wall, hits, inserts, evictions, cache, residency, scratch, stream, and error fields are preserved in results/*.json and summarized in r103-analysis.json.

STATUS: no PR merge, no decode, no answer-key change, no anchor change, no vLLM change. R103 is banked as ATTENTION_BAR_NOT_MET.
