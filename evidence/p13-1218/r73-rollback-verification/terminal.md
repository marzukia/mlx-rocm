# R73 rollback verification terminal

R73-A PASS: the product diff against board source 6312ad6 is empty at rollback commit bda8aaff8763fd713223c5b2ef4b3ab98f4d6e03. The rollback restored exactly the three files named by the diff and left evidence, harness, scripts, and GATE-CHANGELOG records intact.

R73-B FAIL: the rebuild started at 2026-12-20T04:37:29Z and completed at 04:38:25Z with rc=0, but the resulting .so MD5 is 67799cfa75b0c1f9fa34438880c1a712 instead of the required 7f741814096164ab1883328c11882965. The operator's stop rule applies. No R73 battery arm or wall was read.

R72 remains ON HOLD. Its attempt-2 build had completed before the operator's hold arrived; no R72 battery or further build is claimed. R71 remains DEAD_ARITHMETIC_REORDER and nothing merges on the pre-rollback head. The strategy audit is ticket 4161.
