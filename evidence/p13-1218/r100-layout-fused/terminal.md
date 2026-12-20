# R100 layout-fused staging terminal

R100 RESULT: R100_INERT_ON_THIS_PATH; unprofiled identity gate=PASS; no speed sentence.

IDENTITY: control and candidate unprofiled output stream sha=adc48af7fc0a03dc and logits sha256=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 match; all steady rep stream hashes match.

WALL PAIR (raw unprofiled medians, not a speed claim): control=155.887958 ms candidate=154.177119 ms. Profiled context only: control=162.370570 ms candidate=163.562386 ms. PERCENTAGE=NONE WALL_SENTENCE=NONE.

CLEAN BASIS: divisor=9; largest inter-kernel gap boundary; every selected pass has 666 prefill rows and 125 matrix launches. Cold records and decode rows after the boundary are excluded.

CLASS TOTALS: aggregate kernel milliseconds and launches per clean pass.
- matrix: control launches_per_pass=125.000000 gpu_ms_per_pass=69.136067; candidate launches_per_pass=125.000000 gpu_ms_per_pass=69.986908; candidate_minus_control_ms_per_pass=0.850841.
- weight_unpack_dequant: control launches_per_pass=1.000000 gpu_ms_per_pass=0.032640; candidate launches_per_pass=1.000000 gpu_ms_per_pass=0.032711; candidate_minus_control_ms_per_pass=0.000071.
- copies_staging: control launches_per_pass=290.000000 gpu_ms_per_pass=6.241937; candidate launches_per_pass=290.000000 gpu_ms_per_pass=6.247889; candidate_minus_control_ms_per_pass=0.005952.
- normalisation_rope_small: control launches_per_pass=219.000000 gpu_ms_per_pass=5.668920; candidate launches_per_pass=219.000000 gpu_ms_per_pass=5.686188; candidate_minus_control_ms_per_pass=0.017268.

PREDICTION: copies_removed_ms_per_pass=-0.005952; matrix_rise_ms_per_pass=0.850841; prediction_pass=false. The candidate does not reduce the general-copy class, so this is INERT_ON_THIS_PATH rather than a gain.

COPY HISTOGRAM: control general copies=3690; candidate general copies=3690.

BUILD: head=51aa44ef6e071c60ea73db082cb4640bb6f7be1f so_md5=2c7cd7d327a771f4b314bac70ec3d9bd start_iso=2026-12-20T12:47:14Z done_iso=2026-12-20T12:50:13Z elapsed_s=179. RUN: attempt1 emitted no traces with the alternate profiler path; attempt2 produced both traces with the preserved profiler path. Total card seconds across build and both sessions=226.

PER-REP COUNTERS: full per-rep wall, hits, inserts, evictions, cache, residency, scratch, stream, and error fields are preserved in results/*.json and summarized in r100-analysis.json.

STATUS: no PR merge, no decode, no answer-key change, no anchor change, no vLLM change. R100 is banked as an inert-on-this-path result; no speed sentence is published.
