# R449 attempt 2 - capture counter absent

- Start: `2026-12-25T04:58:57Z`.
- Done: `2026-12-25T04:59:02Z`.
- Elapsed: 5 s; void attempt time counts as machine time spent.
- Result: stopped at the op-coverage gate; rc=2; per-run JSON files=1.
- Cause: `MLX_PURE_DEBUG=1` was absent, so the capture counter was not printed and `cap_nodes` was null.
- Measurement context: uninstrumented wall 13.49302826759716 ms/step; instrumented wall 27.349759234736364 ms/step; streams were bit-identical; floor-corrected partition coverage was 0.966578422049357.
- Evidence: `SESSION.log`, `phi4-mini/rep00.log`, and `phi4-mini/phi4-mini-rep00.json` are preserved in this directory.
