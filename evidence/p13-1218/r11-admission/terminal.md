# R11 admission terminal — exactness restored

STATUS: R11_ADMISSION_PASS; EXACTNESS_RESTORED; NO_SPEED_SENTENCE; MECHANISM_NOT_RUN; PAIRED_WALL_NOT_RUN.

REPAIR: R11 made exactly one repair at the R10 alias site. KEY128 receives a separate V scratch allocation through the host scratch stride and kernel V_STRIDE mapping; online-softmax, rescale, and PV chunk order are unchanged. The discriminating prediction was confirmed by the admission gate.

BUILD: source head 2da4db5ab187d290235e3857d60bbc983bf02ed7; empty git status; wheel MD5 76f3e7ceca3b34505ee8ae7c0783ab40; rc=0 in 50 s. `TMPDIR=/var/tmp` is part of the build launcher itself. The launcher writes `<HOME>/r11-build-attempt1`; the banked build.env and build.log are preserved beside this terminal.

ROUTE AND EXACTNESS: PRE-ARM ENV DIFF passed with only `MLX_ROCM_ATTENTION_KEY_TILE_128` allowed to differ. Route presence passed on the candidate arm log. Control and candidate both reproduced stream 3cb65cad26f0a517 and logits db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4. Admission elapsed 15 s with rc=0.

OCCUPANCY: control prints dynamic_smem=16384, blocks_per_CU=4, registers=177, global_scratch_bytes=6291456. Candidate key128 prints dynamic_smem=24576, blocks_per_CU=2, registers=253, global_scratch_bytes=18874368. These are evidence, not a speed verdict.

MEASUREMENTS ONLY: control median 143.52070819586515 ms; candidate median 147.08986692130566 ms. R11 was build + admission only. Mechanism and paired wall were not run, and no speed sentence is published.
