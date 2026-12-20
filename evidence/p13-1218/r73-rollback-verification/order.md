# R73 rollback verification order

Operator order, banked verbatim from msgId 1584066323988873247: "the answer to regressions is not to fix them, its to roll back. cope check your strat, is there anything of true value there we shouldn't just roll back? weve regressed idiot".

R73 is product-code-only rollback verification with a 12-minute card cap. The required board source is 6312ad6. The product diff named exactly three files: mlx/backend/rocm/flash_attention_wmma.hip, mlx/backend/rocm/quantized/qmm.hip, and mlx/backend/rocm/scaled_dot_product_attention.cpp. All three were restored from 6312ad6. Evidence, harness, scripts, and GATE-CHANGELOG records were kept.

GATE R73-A requires an empty `git diff 6312ad6..HEAD -- mlx/ python/`; it passed at rollback commit bda8aaff8763fd713223c5b2ef4b3ab98f4d6e03. GATE R73-B requires .so MD5 7f741814096164ab1883328c11882965. The rebuilt wheel was 67799cfa75b0c1f9fa34438880c1a712, so R73-B failed and the operator's stop rule prevents the R70 battery from running.

R72 is ON HOLD until the operator rules on R73 and the strategy audit. The R72 attempt-2 build had already completed before the hold arrived; no R72 battery or further build is claimed. R71 is closed as DEAD_ARITHMETIC_REORDER and nothing merges on the pre-rollback head.
