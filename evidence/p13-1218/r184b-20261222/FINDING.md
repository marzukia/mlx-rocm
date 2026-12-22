# R184b finding

VERDICT=UNTIMED_EXTRA_OUTPUT_GATE_PASS_NOT_DRAIN DECODE=FROZEN BUILD=NOT_RUN PR=NOT_RUN BOARD_RELABEL=NOT_RUN

## Probe gate

Source: evidence/p13-1218/r179-20261222/scripts/r179_probe.py:123-155 and :175-180; SHA256=26722b0d29872d07db99e5633f7de484fc2e4e24ac677515d7a1c1e2330df205.
The loop at lines 123-141 runs five prompt-only reps and records only those rep walls. After the loop, lines 147-155 run the untimed output gate: eight-token identity generation, a full prompt forward, last-logits evaluation, and SHA256; line 175 computes walls only from the rep list, and line 180 names PROMPT_ONLY_MAX_TOKENS_0_PLUS_UNTIMED_OUTPUT_GATE.
The 7018-row, 389.427 ms tail is therefore the untimed extra output-gate pass, not a drain of the timed reps. It is outside the timed-rep windows and is not a new timed absolute.

## Weight-cache phase

The probe clears the cache at line 111, calls R.load_engine at line 113, and starts the timed rep loop at lines 123-124. The engine adapter calls mlx_lm.utils.load at harness/run.py:168. The weight cache is filled during engine setup/cold rep 0, before the steady passes, not once per pass.
The existing R183 trace attributes 128 cache-fill launches and 39.736 ms to cold rep 0; steady passes pay only two launches. This is phase attribution from the existing bank, not a new measurement or a per-pass charge.

## Controls

No card, GPU run, build, PR move, or board relabel was made. Single-pass absolutes are not quoted as results. The matrix 1.65x swing and swiglu 18x swing remain instrument controls; shares are quoted only over pooled windows. No repeat was run, so no new swiglu-class claim is made. Decode stays FROZEN.
