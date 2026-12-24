# R28 phase-measurement bank

PROVENANCE: candidate/r116-retile commits d2e2b9d, 090f70a, 42e9a04, and ebbee79. Raw originals remain on Thebox under the attempt directories; this bank carries content-scrubbed copies and regenerated manifests.

ATTEMPT 1: VOID_AS_EXECUTED; driver rc=127; elapsed=189 s. The instrumented arm failed on the external env command form after the build. The control arm passed its output pins and layout stamps.

ATTEMPT 2: INSTRUMENT_FINDING; driver rc=2; elapsed=9 s. Both arms returned rc=0 and passed output pins and layout. The analyzer found no profiler CSV, an output-gate scope leak, and a thread-0/block-0 phase denominator mismatch. No partition was published.

ATTEMPT 3: OUTPUT_PIN_GATE_FAIL; driver rc=2; elapsed=82 s; cap=120 s. The zero-work profiler trial passed with three artifacts. The build completed, but the control logits digest changed and the instrumented arm did not run. No phase partition or attempt 4 is claimed.

FINAL STATE: the in-kernel stamp route has not produced a publishable partition. Cloudy's final ruling requires the same-workgroup span denominator, timed-region coverage, a zero-work external-tool trial, root-filesystem TMPDIR, and DONE on every driver exit. The bank preserves the failed attempts and the exact gate evidence for the next ordered step.

No speed sentence or anchor percentage is issued.
