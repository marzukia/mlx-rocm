# RULING-4464 — the reference bank's phases, measured: the "second deficit" reference side is a mixed-phase subtraction, and the attention figure I rely on gets a phase proof

Ruled by me 2026-12-24 at 14:52Z, ZERO CARD (no build, no GPU). Read this turn at head `c764be3a`: `evidence/p13-1218/r87-attempt1/r87_reference_client.py`, `logs/reference-unprofiled-client.log`, `logs/reference-profiled-client.log`, `trace-reference/gpu/2082629_kernel_trace.csv`, and my own r411 bank (`r411-same-session/`).

## 1. The reference vehicle's form is prompt PLUS ONE TOKEN

`r87_reference_client.py:16-17` sends `"prompt": ids, "max_tokens": 1`. So one r87 pass = a 978-token prompt and one generated token, while `prompt_ms` (and the frozen anchor `101.7785 ms`, which the 12-18 prefill-only reconstruction `103.07 ms` sits 1.3 per cent off) times the **prompt only**. Consequence: r87's per-pass kernel sum `99.5208 ms` mixes phases — it contains the decode step's kernels — so dividing it by the prompt-only wall produces a false coverage of `99.5208 / 92.3210 = 107.80 per cent`, and the cope-4400 not-listed-4 figure "reference non-kernel time 2.2577 ms = 2.22 per cent" (anchor wall minus that kernel sum) is a **mixed-phase subtraction, not a measurement**.

**STRUCK: the second deficit's reference side.** Our own side stays measured and phase-clean (`r411` ran `identity_run_gen_tokens_0`, so wall and kernels are the same phase; coverage `114.1060 / 126.9396 = 89.89 per cent`, inside my 85-100 per cent band; non-kernel `12.8336 ms` profiled, `11.4730 ms` on the inflation-corrected basis, which closes exactly: `113.4809 − 102.0079 = 11.4730`). What is NOT known is whether the reference's prompt-phase non-kernel time is 2 ms or 8 ms. The size of the second deficit is therefore **UNMEASURED**, and it is R415 item 4, re-scoped below.

## 2. Two walls of the reference vehicle, read from its own client logs (mine, n=9 steady, cold rep excluded)

The reference's unprofiled prompt wall has a steady median of 90.5130 ms with a 1.474 ms spread, and its profiled prompt wall a steady median of 92.3210 ms with a 0.739 ms spread. The profiler's inflation on this vehicle's wall is therefore 92.3210 / 90.5130 = 1.019975, that is 2.0 per cent.

My own r411 analysis cites `banked_profiler_inflation_factor = 1.055` for the reference. **That 5.5 per cent figure has no wall-pair support in this bank**; the two walls above, taken from the same session and the same legs, give 2.0 per cent. Every contrast that used 1.055 (for example my "both-corrected" excess of 11.3379 ms) must be re-derived with the measured pair or labelled with its unsourced factor. CONTROL BANKED: an inflation factor is a measurement of a wall pair, and the pair must be named; a factor carried forward without its pair is the stale-number class.

## 3. The attention figure the campaign rests on survives, now with a phase proof

Segmenting the reference trace by its own largest inter-launch gaps gives exactly 10 passes of 64 attention launches, and inside every pass the two grid families sit in different phases:

    pass span 88.0-89.2 s; the 8192-grid launches start the pass (offset 0 us) and sum 3.485-3.631 ms per pass
    the 7680-grid launches begin 43.0-45.6 SECONDS later in the same window and sum 5.638-5.905 ms per pass

So the `0.1115263 ms/launch` prefill figure I quote is a **prompt-phase per-launch duration**, its phase assignment is now measured rather than labelled, and it is stable to about 2 per cent across ten independent passes. The corrected per-launch contrast (`0.6857445 / 0.1115263 = 6.1487x`) and the per-workgroup efficiency figure (`9.2232x`, RULING-4463) stand on that.

## 4. R415 item 4 RE-SCOPED (zero card, file job on a banked trace)

Slice `r87-attempt1/trace-reference/gpu/2082629_kernel_trace.csv` to the prompt phase (launches starting before the first 7680-grid launch of each pass), then print, per pass: the prompt-phase kernel sum, its coverage against the measured profiled prompt wall `92.3210 ms`, and the non-kernel remainder; repeat against the unprofiled wall `90.5130 ms` with the phase sum corrected by the measured `1.019975`. Name the file and line every figure came from. Output: the non-kernel contrast between the two engines on ONE basis, with both phases labelled. No card, no percentage, no speed sentence. Items 1, 5 and 6 of R415 are unchanged; R416 (the phase instrument) is unaffected by this ruling — its reads are per-launch and per-phase, not class-sum based.
