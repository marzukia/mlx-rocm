# R4960 exactness repair terminal

VERDICT: HOLD. The packed and unpacked arms match the banked unpacked reference, but the external full-float32 reference and the targeted pytest gate do not pass.

- Code branch: `candidate/r4960-packed-route-python-fix` at `458bc6fc94dde22b4387564e619ea10ec0c80054`; the only diff is `harness/f32_logits.py`.
- Build fingerprint: wheel `0.32.3.dev20270101+458bc6fc`, libmlx MD5 `d0d21322e66f56b01fa518a46b32f8e4`, build rc=0; pre-flight found 12 float QMV symbols and 215 quantized-matmul eval symbols.
- Reference probe: the frozen 1021-token prompt and all token IDs match exactly; raw reference logits SHA256 is `51f7b0029908300036173ba383433d46ee41514b79bb8a2d418665d17b102efd`; this external hash matches neither MLX arm.
- Route controls: five steady processes per arm completed. Packed default is `18baa846ecce826b4fbf4ecc80e09a7dafd1c96d92bcbdd3ac578238b4248035`; `MLX_QMV_NO_WIDE=1` is `95558825c834519fd320c52bb9075261ffe8a1e53979c690ae2358f4768b3d74`; unpacked is `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369`. Prompt gates pass in all 15 processes; the NO_WIDE stream and bank gates fail in 5/5.
- Post-fix A/B: packed and unpacked both produce `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369` in 5/5 processes. All prompt, one-token, eight-token, stream-bank and validity gates pass in 10/10 processes.
- External-reference gate: FAIL. The external reference matches 0/5 packed and 0/5 unpacked processes. No performance pass is claimed.
- Actual pytest: 47 script entries were run with pytest and `mlx.core`; 46 valid nodes plus the missing `test_shape` entry produced 18 passes, 2 skips, 20 failures, 5 timeouts, 1 collection error and 1 other error. Runner rc=27; targeted-test gate FAIL.
- CPU gates: Ruff check PASS, Ruff format PASS, and all five pre-commit hooks PASS.
- Raw archive: MD5 `cdb6605a439166349883a0886bf673a5`, SHA256 `6212af6c0abe0cfb3a5a65eb684f9ef02c5c54c127d5cfd72b17f93f962fb472`, handle `r4960-exactness-fix-raw.tar.gz`.
- Decode: no new performance measurement or pass is claimed; the prior terminal review remains below 80%.
- PR #23 remains unchanged. No merge or deploy.
