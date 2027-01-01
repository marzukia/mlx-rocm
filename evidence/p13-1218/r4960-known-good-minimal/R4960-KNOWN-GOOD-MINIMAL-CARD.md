# R4960 known-good minimal rebuild

VERDICT: HOLD for the external full-float32 reference and targeted pytest gates. Packed byte exactness against the banked unpacked payload passes.

- Code branch `candidate/r4960-known-good-minimal` is at `c3b59f3e41380f4197f0df079bae2b6d766290e2`, based on `def837d62b47c7724a214c6cce86abdec73148cd`. The branch diff changes only `harness/f32_logits.py`; full precision and answer-key files are unchanged.
- Rebuild rc=0. Wheel `0.32.3.dev20270101+c3b59f3e`; core MD5 `903a30c12435f2aa9b9bfa124580191a`; core SHA256 `ef01b6835bd3416ad5ab85548ec3cb9bbc30ec2d2933cec814ee5cb01f8d269a`. Build log SHA256 `ec12b2e3e9cf5a8bc6ad7c1a8ea399f49df7d3ea00f53ca131ffaa4e7ade36eb`.
- Frozen prompt `2621dc4effbd5326801785b7da2b452bc735a5d344bf6550a0289f604999a93b` with 1021 tokens. Five distinct processes per arm, one independent capture per process. All prompt, token, stream, validity, raw-hash, code-head, wheel, and exit-code gates pass 5/5 per arm.
- Packed and unpacked payloads both hash `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369`; packed matches the banked unpacked payload 5/5 and is byte-equal to unpacked in 5/5 paired rounds.
- Mixed reference `ec73931cfe7852fd96989c480e4f5587481ff4b4f911fdc13c675e1aa3e35821` and full-float32 reference `51f7b0029908300036173ba383433d46ee41514b79bb8a2d418665d17b102efd` each match 0/5 of each arm. The external reference gate remains failed.
- Independent OS-status pytest has 47 rows: 18 pass, 2 skip, 18 fail, 5 timeout, 1 collection error, 3 errors. OS wait status 27 matches runner-reported exit 27. The fingerprint binds code head `c3b59f3e`, wheel version, core hashes, Python, pytest 9.2.0, wrapper, and timeout.
- Raw archive handle `r4960-known-good-minimal-raw.tar.gz`; MD5 `a452936b5a42f6822b4d4fe88ab1f69b`; SHA256 `8d8c4b7979f3e565baf219848a753be03119b078f38e3634b5896744e5b77255`. Inventory: 140 archive members, 139 payload files, 139 list entries, plus the unlisted self-list.
- PR #23 remains unchanged. No merge, deploy, anchor, gate, history rewrite, or vLLM change is made.
