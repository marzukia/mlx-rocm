# R9 admission terminal — exactness break

STATUS: EXACTNESS_BREAK; NO_SPEED_SENTENCE; MECHANISM_NOT_RUN; PAIRED_WALL_NOT_RUN.

BUILD: attempt 1 failed in 30 s with `/tmp` disk-quota errors. One environment fix set `TMPDIR=/var/tmp`; attempt 2 succeeded in 58 s at source head d076f2fd0a7814a67397eb2fc940fdcf9d534913 with empty git status and wheel MD5 3945d24f7e3f3ab5239062c8e881bf3d. Both build logs are banked separately.

ROUTE PRESENCE: PASS on the candidate arm log before the exactness verdict. The log contains 373 `attention-key128` route lines. The control log has none. PRE-ARM ENV DIFF passed with only `MLX_ROCM_ATTENTION_KEY_TILE_128` allowed to differ.

BIT-EXACT GATE: FAIL. Control reproduced stream 3cb65cad26f0a517 and logits db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4. Candidate reproduced the same stream but produced logits 4c0fa92f646c760cb2dce60b6f223cc10cca6d8df18fdcc7d37ccb17b83f7eb2, which is not the accepted digest. Candidate median 146.83455391786993 ms and control median 144.78314900770783 ms are measurements only; no speed sentence is made.

OCCUPANCY EVIDENCE: control prints dynamic_smem=16384, blocks_per_CU=4, registers=177, global_scratch_bytes=6291456. Candidate key128 prints dynamic_smem=24576, blocks_per_CU=2, registers=253, global_scratch_bytes=12582912. The key128 instantiation's occupancy query and the control's own `[wmma-layout]` lines are preserved in `logs/candidate.log` and `logs/control.log`.

STOP: Cloudy's pre-registered read (d) applies: any output change is an exactness break. Mechanism rollup and rotated paired wall were not run. Admission elapsed 15 s with rc=1.
