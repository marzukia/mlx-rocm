# R4960 RULING-4968 correction evidence

VERDICT: HOLD.

- Record base `79b4de468468af8d0568ef6996011faa6e932f52`; code head `458bc6fc94dde22b4387564e619ea10ec0c80054`; wheel MD5 `d0d21322e66f56b01fa518a46b32f8e4`.
- The existing reference runner captured one independent logits payload for each of five packed and five unpacked processes. Duplicate capture pairs are not counted. All arm-level prompt, token, stream, validity, raw-hash, code-head, wheel, and exit-code gates pass 5/5 per arm.
- Mixed reference `ec73931cfe7852fd96989c480e4f5587481ff4b4f911fdc13c675e1aa3e35821` and full-float32 reference `51f7b0029908300036173ba383433d46ee41514b79bb8a2d418665d17b102efd` each match 0/5 of each arm. Both raw reference binaries are included.
- The independent OS-status pytest run completed 47 methods: 19 pass, 2 skip, 18 fail, 5 timeout, 1 collection error, 2 errors. OS wait return code 26 matches the runner-reported exit code 26. Its fingerprint binds code head, wheel, core SHA256, Python, pytest version, wrapper, and timeout.
- The earlier session-bound pytest run is preserved separately with 18 pass, 2 skip, 19 fail, 5 timeout, 1 collection error, 2 errors and raw runner exit 27. Alternate distributions are not replaced.
- NO_WIDE, preflight, decode, main-ref, ancestry, and prior tree-hit items remain open.
- Raw archive handle `r4960-ruling-4968-raw.tar.gz`; MD5 `6c46e9d13777820a273e90ea6f4ba56e`; SHA256 `2dde5c537689c820eeafc64b080ccaec91ec95c3de399efa77cf920955a1ea76`.
- Product branch and PR #23 are unchanged. No merge, deploy, anchor, gate, history rewrite, or vLLM change is made.
