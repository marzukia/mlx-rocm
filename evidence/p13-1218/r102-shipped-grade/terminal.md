# R102 shipped-wheel gradeability terminal

R102 RESULT: R102_BOARD_CARRIES; unprofiled identity digests match=true; no percentage.

IDENTITY: baseline and shipped unprofiled stream sha=adc48af7fc0a03dc and logits sha256=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 match across all phi4 arms. Semantics finding=false.

PHI4 GRADEABILITY: shipped median=151.137750 ms; target=155.220500 ms; absolute delta=4.082750 ms; tolerance=5.454000 ms; board_carries=true. Baseline medians: a=155.235378 ms, b=155.279009 ms. PERCENTAGE=NONE.

BOARD: shipped wheel head=d4428f7d9473a36ad9015d6aa018ed0bcfb541ca so_md5=23039c8fa8777db8ec83763fef442fc0. Six face arms follow; values are raw unprofiled medians, not a merge verdict.
- gemma-4-e4b: median_ms=183.143584 spread_ms=3.345243 valid=true rc=0 output_gate=DISABLED.
- nemotron-e4b: median_ms=183.369011 spread_ms=2.729135 valid=true rc=0 output_gate=DISABLED.
- qwen35-4b: median_ms=260.670700 spread_ms=3.120267 valid=true rc=0 output_gate=DISABLED.
- llama32-3b: median_ms=124.853367 spread_ms=8.086017 valid=true rc=0 output_gate=DISABLED.
- mistral-7b: median_ms=266.205427 spread_ms=6.313062 valid=true rc=0 output_gate=DISABLED.
- llama31-8b: median_ms=249.383762 spread_ms=7.179551 valid=true rc=0 output_gate=DISABLED.

PROVENANCE: build start_iso=2026-12-20T12:55:04Z done_iso=2026-12-20T12:55:32Z elapsed_s=28; run elapsed_s=56; total card seconds=84; measurement_runs=9. Full per-rep walls and counters are preserved in results/*.json and r102-analysis.json.

STATUS: no PR merge, no decode, no answer-key change, no anchor change, no vLLM change. Board carries is the pre-registered gradeability read only; merge remains withheld.
