# R4960 RULING-4970 bounded audit

VERDICT: HOLD. A fresh read-only audit used chunked reads. No GPU job or product-code change was made.

- Raw archive handle `r4960-ruling-4968-raw.tar.gz`; MD5 `6c46e9d13777820a273e90ea6f4ba56e`; SHA256 `2dde5c537689c820eeafc64b080ccaec91ec95c3de399efa77cf920955a1ea76`.
- Recomputed inventory: 236 archive members; 235 unique extracted files; 235 list entries; 234 unique listed paths plus the unlisted root self-list `raw-file-list.json`. `reference/full-f32-validation.json` occurs twice in the tar and list. Every listed byte-count, MD5, and SHA256 tuple matches.
- Mixed reference `ec73931cfe7852fd96989c480e4f5587481ff4b4f911fdc13c675e1aa3e35821` and full-float32 reference `51f7b0029908300036173ba383433d46ee41514b79bb8a2d418665d17b102efd` were re-hashed. Each matches 0/5 of each arm.
- Five independent process captures per arm pass all arm-level gates. There is one unique arm payload hash `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369`, not ten hash-diverse outputs.
- Independent OS-status pytest has 47 rows: 19 pass, 2 skip, 18 fail, 5 timeout, 1 collection error, 2 errors. OS wait status 26 matches runner-reported exit 26. The fingerprint binds code head, wheel, core SHA256, Python, pytest version, wrapper, and timeout. The prior rc=27 session remains preserved separately.
- NO_WIDE, preflight, decode, main-ref, ancestry, and prior tree-hit items remain open.
- Product branch and PR #23 are unchanged. No merge, deploy, anchor, gate, history rewrite, or vLLM change is made.
