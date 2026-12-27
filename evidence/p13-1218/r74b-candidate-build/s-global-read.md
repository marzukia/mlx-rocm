# R74b no-card S-global read

Observed candidate `b2631f8737d94b7c31c783839ed83b644c948c60`: lines 301-303 store scaled S fragments to `S_global` with `rocwmma::store_matrix_sync`; line 314 already has `__threadfence(); rocwmma::synchronize_workgroup();` before the scalar readers. The board at `6312ad6caa61cd0ac3103a50b44f91c49a9c48e5` stores to `S_sh` in LDS at lines 317-319 and uses `rocwmma::synchronize_workgroup()` at line 330.

The R74b diff changes only the flag barrier at line 404. The S-global store and its fence were already present in `854b80b` and are unchanged in `b2631f8`. The flag-barrier prediction is therefore falsified. Deterministic zero output across R74 and R74b, and the identical flag block, argue against a race at that site. The remaining structural difference is the global S destination versus board LDS.

Discriminating prediction: an authorized LDS S-staging change will restore nonzero phi4 tokens and the board checksums. If the stream remains all-zero, the next read inspects the output write and allocation path. No round 4 build until Cloudy rules on this read.

No build, GPU run, PR, answer-key change, precision move, anchor change, or vLLM touch was made for this read.
