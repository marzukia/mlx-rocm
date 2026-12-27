# R34 zero-base terminal

STATUS: BUILD_PASS; ADMISSION_PASS; TIMED_ARM_PASS; ZERO_BASE_CANARY_PASS; AWAIT_CLOUDY_REVIEW.

STEP 0: NO_CARD. The copy_s paragraph is banked in step0.md. The checkout of flash_attention_wmma.hip from 4b7792718429bc4ef74401b2fe5d59f95b37df39 returned rc=0; relative to the prior HEAD it named only that file, and git diff --check passed. The kernel-only build input is commit aeffdb33b9caf176bf65144c69cf664fa84ce92e.

STEP 1: BUILD_START=2026-12-21T12:54:16Z; BUILD_DONE=2026-12-21T12:55:19Z; elapsed=63 s; rc=0. The build used TMPDIR=/var/tmp and one fresh target. New libmlx.so MD5=50a0925663a0b98c6d6d47e49afdf8c6. The source change is the pre-R28 kernel plus the host-side same-stream hipMemsetAsync whenever FA_PROFILE allocates dbg; no math was changed.

STEP 2: The first control launcher aborted before GPU work because remote zsh treated the loop variable path as its special PATH array; no card time was spent. The successful flag-off control ran 2026-12-21T12:56:18Z to 12:56:22Z, elapsed=4 s, rc=0. Admission PASS: logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4; streams 3cb65cad26f0a517 and adc48af7fc0a03dc passed; steady median wall=141.069633886 ms versus graded 145.0205 ms, delta=-3.950866114 ms within the 5.454 ms tolerance. Wheel pin status=ADMISSION_PASS.

STEP 3: The new-wheel zero-work trial and timed arm ran 2026-12-21T12:58:13Z to 12:58:17Z, elapsed=4 s, rc=0. Zero-work artifact_count=3. The timed arm used FA_PROFILE=1, TMPDIR=/var/tmp, the phi4-mini graded shape, and exactly 3 measured reps. Per-run result and log are preserved under arm/. Probe walls=[3.567934968, 3.573836992, 3.585669212] ms; these are direct-attention walls, not the graded full-model wall.

CANARY: 640 FAPHASE rows were parsed; column 136 is 0.000000 in every row, including all 384 measured rows after excluding 256 warmup rows. The mix scope is aggregate across workgroups, cycles are not wall, and the print is block-0-only. Wheel pin status=ADMISSION_PASS.

READ: median class shares are QK pipeline=73.768781095%, PV accumulation=18.881322255%, staging/finalize=7.325816411%. No individual column reaches 40%; the QK pipeline is the target. Named findings against FBANK are softmax +12.321085007 points and V stage -14.330727842 points. No saving is inferred from cycles.

ELAPSED: ordered build+control+arm steps total 71 s, excluding analysis and the pre-GPU launcher abort. No second card was spent. No PR, merge, anchor change, or vLLM operation is claimed.
