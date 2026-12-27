# R184a attempts

The first gate used a prompt argument with a trailing newline and returned VOID at 8353.262726340963 tok/s; no profiler trace was produced. The next gate passed after matching the banked shell form by stripping the trailing newline.

Earlier card attempts are retained as instrument history, not as rate evidence: the first profiler path produced no trace and a regime-mix gate; a stale server and the default 512-token physical batch produced repeated reference work; a direct full-logits probe failed the unprofiled output gate on HBM allocation. The final attempt uses the supported profiler path, explicit server cleanup, a 1024 physical batch, and cache-only timed evaluation.

Final arm status: 4/4 COMPLETED. Vehicle gate: PASS. All four output gates: PASS. Earlier attempts are not counted as completed arms.
