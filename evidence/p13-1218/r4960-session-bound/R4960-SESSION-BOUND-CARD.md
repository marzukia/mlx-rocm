# R4960 session-bound evidence

VERDICT: HOLD.

- Code head `458bc6fc94dde22b4387564e619ea10ec0c80054`; wheel `0.32.3.dev20270101+458bc6fc`; libmlx MD5 `d0d21322e66f56b01fa518a46b32f8e4`.
- Mixed Q4_1/F32-norm reference `ec73931cfe7852fd96989c480e4f5587481ff4b4f911fdc13c675e1aa3e35821` uses the exact 1021-token frozen prompt. It matches 0/5 packed and 0/5 unpacked processes.
- Ten raw arm logits payloads are under `raw/`. All prompt, one-token, eight-token, stream-bank, validity, completeness, raw-hash, code-head, wheel, and exit-code gates pass 5/5 per arm.
- Session-bound pytest ran 47 methods with actual pytest and mlx.core. Result: 18 pass, 2 skip, 19 fail, 5 timeout, 1 collection error, 2 errors; raw runner exit code 27. The fingerprint binds the code head, wheel, core SHA256, Python, pytest version, wrapper, and timeout.
- NO_WIDE and preflight failures remain in the prior evidence. Decode remains below 80 percent.
- Raw archive handle `r4960-session-evidence-raw.tar.gz`; MD5 `5482b66fa288d598d82b41c369d2fd16`; SHA256 `ad8af614c0e396933e08fc3f79489259955a394aaee37713d819dc74cc1b68e7`.
- Product branch and PR #23 are unchanged. No merge, deploy, anchor, gate, history rewrite, or vLLM change is made.
