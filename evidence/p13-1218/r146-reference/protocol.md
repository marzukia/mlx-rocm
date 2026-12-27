# R146 pre-registered protocol

Source: Cloudy's R145/R143 ruling at candidate head 7e42bcc. The frozen anchor remains unchanged; the graded denominator remains 9609.1 tok/s.

Runs: profiled-a and profiled-b use the same prompt-only server form as R143 attempt2, with the same server binary, GGUF, and 978-token prompt ID list. The anchor-form cross-check is one generation-attached llama-cli run with threads=8 and n=512, using the same GGUF and the banked identity prompt text.

Gates: each profiled run must produce nine steady records and one kernel trace. Coverage is GPU kernel time divided by HTTP wall time and must be inside 0.85-1.0 before any class rollup is published. Contamination between the two profiled runs uses movement_ratio > 0.03 and labels rows in untouched classes. The anchor-form cross-check compares its prefill rate with 9609.1 tok/s at tolerance 0.05 and is reported without changing the frozen denominator.

Pre-registered candidate inputs: matrix=84.45 ms, attention=33.24 ms, outside-kernel=19.45 ms, wall=151 ms. The named shortfall range is 24-28 ms and the named class threshold is 20 ms. Absolute gaps are computed against the measured reference classes; no percentages are published in the terminal.

Scope: no build, no product-source change, no PR, no merge, no vLLM operation, and no anchor re-point. Each run preserves its own raw result, command, return code, and START/DONE records.
