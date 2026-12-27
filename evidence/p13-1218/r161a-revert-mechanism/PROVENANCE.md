# R161a provenance

SOURCE_COMMITS: PR=ff7bb2589018cc079e375d65d5d44e89dc19fffc; restored=573233c96e954578636116f867351707b407f989.
LIBRARY_DIGESTS: PR=637ff91e27b1ed966bec41335bd6e674; restored=0af191d941185962de2ba32eb3b8503f. These were re-read with md5sum on Thebox without starting a GPU process.
DIFF: only mlx/backend/rocm/flash_attention_wmma.hip; 169 insertions and 37 deletions; diff SHA256=500a84213e41b96c01a47309cb7ba9edbe2955948ce7a453c5eea50ea330afe5.
NUMERIC_EVIDENCE: banked R40q/COPE-1221b comparison and R160 raw output. No new GPU measurement is claimed by R161a.
REPRODUCE: run scripts/r161a_read.py with the record repository root and this bank path as arguments; it uses git diff and git show only.
SCOPE: no card, no build, no GPU run, no PR, no merge, no vLLM operation, and no anchor change.
