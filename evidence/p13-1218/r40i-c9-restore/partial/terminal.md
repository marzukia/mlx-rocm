# R40i partial session terminal

STATUS: R40I_PARTIAL_TERMINAL_BANKED.
SESSION: start=2026-12-21T15:58:35Z done=2026-12-21T15:59:47Z elapsed_s=72 cap_s=600 cap_stopped=0 rc=0 failed=0.
DRIVER: done_line_present=True last_line=R40I-SESSION-DONE iso=2026-12-21T15:59:47Z elapsed_s=72 rc=0 failed=0 cap_stopped=0.
BAD_CASE: {"assertion_fired": true, "expected_bad_case": true, "log": "bad-case/phi4-mini.log", "mlx_rocm_vars_not_empty": true, "present": true}.
BUILD: {"build_rc": "0", "library": "<HOME>/r112-pristine-target-20261222/mlx/lib/libmlx.so", "library_md5": "0af191d941185962de2ba32eb3b8503f", "rocm_symbol_count": "45658", "source_head": "573233c96e954578636116f867351707b407f989"}.
ACCEPTANCE: {"flash_vs_known_good": "PASS", "pr_head": "ff7bb2589018cc079e375d65d5d44e89dc19fffc", "pr_wheel_md5": "637ff91e27b1ed966bec41335bd6e674", "qmm_vs_pr": "PASS", "restore_vs_pr_files": "mlx/backend/rocm/flash_attention_wmma.hip", "restored_head": "573233c96e954578636116f867351707b407f989"}.
METHOD: superseded partial run; no-flag cells only; decode FROZEN; no percentages in this terminal.

ARM paired/pr-round1:phi4-mini: rc=0 valid=True steady_n=9 median_ms=152.4855620227754 spread_ms=34.67982588335872 default_route=yes pin=ACCEPTED_STREAM_CLASS_MATCH
ENV paired/pr-round1:phi4-mini: mlx_env={} mlx_rocm_vars=EMPTY assertion=PASS default_route=yes
ROUTES paired/pr-round1:phi4-mini: 0:784.0695020277053:0/125/0:CHURNED,1:151.2780380435288:125/0/0:CHURNED,2:142.98971206881106:125/0/0:CHURNED,3:143.62591784447432:125/0/0:CHURNED,4:147.6082990411669:125/0/0:CHURNED,5:152.4855620227754:125/0/0:CHURNED,6:177.66953795216978:125/0/0:CHURNED,7:154.9159549176693:125/0/0:CHURNED,8:152.53826300613582:125/0/0:CHURNED,9:161.14605986513197:125/0/0:CHURNED
RELATIVE_OUTLIERS paired/pr-round1:phi4-mini: threshold_ms=182.37462157245028 values=NONE
PINS paired/pr-round1:phi4-mini: output_count=8 stream=adc48af7fc0a03dc logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 accepted_idfull_match=True accepted_id128_match=False
PIN_GATE paired/pr-round1:phi4-mini: {"logits_pin_match": true, "logits_sha256": "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4", "recorded_token_order": [976, 88835, 540, 52186, 382, 261, 9800, 3675], "stream_1token_pin_match": true, "stream_1token_values": ["3cb65cad26f0a517"], "stream_8token": "adc48af7fc0a03dc", "stream_8token_pin_match": true, "token_stream_stable": true, "top10_stability": "NOT_RECORDED_BY_R168_PROBE"}

ARM paired/pr-round2:phi4-mini: rc=0 valid=True steady_n=9 median_ms=151.8725510686636 spread_ms=11.796545004472136 default_route=yes pin=ACCEPTED_STREAM_CLASS_MATCH
ENV paired/pr-round2:phi4-mini: mlx_env={} mlx_rocm_vars=EMPTY assertion=PASS default_route=yes
ROUTES paired/pr-round2:phi4-mini: 0:749.4442730676383:0/125/0:CHURNED,1:151.0425708256662:125/0/0:CHURNED,2:159.14295800030231:125/0/0:CHURNED,3:147.34641299583018:125/0/0:CHURNED,4:149.79083999060094:125/0/0:CHURNED,5:150.53556207567453:125/0/0:CHURNED,6:151.8725510686636:125/0/0:CHURNED,7:152.70557906478643:125/0/0:CHURNED,8:153.42451096512377:125/0/0:CHURNED,9:153.83203304372728:125/0/0:CHURNED
RELATIVE_OUTLIERS paired/pr-round2:phi4-mini: threshold_ms=161.1569756991893 values=NONE
PINS paired/pr-round2:phi4-mini: output_count=8 stream=adc48af7fc0a03dc logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 accepted_idfull_match=True accepted_id128_match=False
PIN_GATE paired/pr-round2:phi4-mini: {"logits_pin_match": true, "logits_sha256": "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4", "recorded_token_order": [976, 88835, 540, 52186, 382, 261, 9800, 3675], "stream_1token_pin_match": true, "stream_1token_values": ["3cb65cad26f0a517"], "stream_8token": "adc48af7fc0a03dc", "stream_8token_pin_match": true, "token_stream_stable": true, "top10_stability": "NOT_RECORDED_BY_R168_PROBE"}

ARM paired/restored-round1:phi4-mini: rc=0 valid=True steady_n=9 median_ms=152.268772944808 spread_ms=19.05511016957462 default_route=yes pin=ACCEPTED_STREAM_CLASS_MATCH
ENV paired/restored-round1:phi4-mini: mlx_env={} mlx_rocm_vars=EMPTY assertion=PASS default_route=yes
ROUTES paired/restored-round1:phi4-mini: 0:779.9610830843449:0/125/0:CHURNED,1:145.48538788221776:125/0/0:CHURNED,2:164.54049805179238:125/0/0:CHURNED,3:148.5693180002272:125/0/0:CHURNED,4:147.91485806927085:125/0/0:CHURNED,5:152.268772944808:125/0/0:CHURNED,6:151.46817592903972:125/0/0:CHURNED,7:152.82865311019123:125/0/0:CHURNED,8:154.98774102889:125/0/0:CHURNED,9:153.5327062010765:125/0/0:CHURNED
RELATIVE_OUTLIERS paired/restored-round1:phi4-mini: threshold_ms=167.72978396690812 values=NONE
PINS paired/restored-round1:phi4-mini: output_count=8 stream=adc48af7fc0a03dc logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 accepted_idfull_match=True accepted_id128_match=False
PIN_GATE paired/restored-round1:phi4-mini: {"logits_pin_match": true, "logits_sha256": "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4", "recorded_token_order": [976, 88835, 540, 52186, 382, 261, 9800, 3675], "stream_1token_pin_match": true, "stream_1token_values": ["3cb65cad26f0a517"], "stream_8token": "adc48af7fc0a03dc", "stream_8token_pin_match": true, "token_stream_stable": true, "top10_stability": "NOT_RECORDED_BY_R168_PROBE"}

ARM paired/restored-round2:phi4-mini: rc=0 valid=True steady_n=9 median_ms=153.3951060846448 spread_ms=11.583840940147638 default_route=yes pin=ACCEPTED_STREAM_CLASS_MATCH
ENV paired/restored-round2:phi4-mini: mlx_env={} mlx_rocm_vars=EMPTY assertion=PASS default_route=yes
ROUTES paired/restored-round2:phi4-mini: 0:767.4420089460909:0/125/0:CHURNED,1:150.47287195920944:125/0/0:CHURNED,2:161.22140316292644:125/0/0:CHURNED,3:150.29702987521887:125/0/0:CHURNED,4:149.6375622227788:125/0/0:CHURNED,5:153.00676901824772:125/0/0:CHURNED,6:153.58375199139118:125/0/0:CHURNED,7:154.5019308105111:125/0/0:CHURNED,8:153.42310792766511:125/0/0:CHURNED,9:153.3951060846448:125/0/0:CHURNED
RELATIVE_OUTLIERS paired/restored-round2:phi4-mini: threshold_ms=163.13189395351966 values=NONE
PINS paired/restored-round2:phi4-mini: output_count=8 stream=adc48af7fc0a03dc logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 accepted_idfull_match=True accepted_id128_match=False
PIN_GATE paired/restored-round2:phi4-mini: {"logits_pin_match": true, "logits_sha256": "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4", "recorded_token_order": [976, 88835, 540, 52186, 382, 261, 9800, 3675], "stream_1token_pin_match": true, "stream_1token_values": ["3cb65cad26f0a517"], "stream_8token": "adc48af7fc0a03dc", "stream_8token_pin_match": true, "token_stream_stable": true, "top10_stability": "NOT_RECORDED_BY_R168_PROBE"}

## Partial comparison

COMPARISON {"known_good_trace_on_mean_ms": 138.32497491966933, "missing_cells": ["restored-flag", "pr-flag", "single-variable-trace-pair"], "pr_mean_ms": 152.1790565457195, "pr_trace_on_mean_ms": 154.49563402216882, "r40h_pristine_pr_mean_ms": 151.81823447346687, "restored_mean_ms": 152.8319395147264, "restored_minus_pr_ms": 0.652882969006896, "status": "PARTIAL_NO_FLAG_CELLS_ONLY"}

ASSERTIONS: no percentages; decode frozen; driver DONE present=True.

VOID_OUTPUT_DEFECT: Cloudy R40i ruling 2026-12-21T16:14:32Z; pointer=evidence/p13-1218/VOID-OUTPUT-DEFECT-RULING.md; affected figures are void output defects, not performance results.
