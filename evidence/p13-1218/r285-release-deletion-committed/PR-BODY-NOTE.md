# R285 pull-request note

## Product change

The lane commit changes only `scripts/p7_overlay.py`. The injected prefill block now defaults `MLX_ROCM_PREFILL_CACHE_RELEASE` to `0`, so the shipped choice is line removed. Setting it to `1` retains the legacy line-present control. The generated process prints `P7-PREFILL-CACHE-RELEASE resolved=OFF knob=0` or `P7-PREFILL-CACHE-RELEASE resolved=ON knob=1` before the conditional release call.

The existing post-chunk `mx.clear_cache()` remains unchanged. The overlay upgrade path replaces the old default-ON block once and leaves a subsequent rerun byte-identical. No other product file or pull-request head is changed.

## Memory consequence

On `mistral-7b` and `llama31-8b`, the banked cache peak is 8,707,375,104 B against the 8,589,934,592 B effective cap, with hits 0 and 219 evictions per repetition. This is a separate filed memory-budget defect; this change does not claim to fix it.

## Survival evidence

LEG 2 corrected reports 0 deaths line-removed in 4 processes and Fisher p=1.0. This supports no statistical claim either way. The evidence is cited from `evidence/p13-1218/r265-size-paired/RULING-4409.md` and `evidence/p13-1218/r278-line-removed-driver-a/RULING-4415.md`.

## Review state

No merge and no change to PR #14 head. Cloudy review is required before this change joins the pull request. Identifier scan: 0 hits. Wrap check: 0 hits.
