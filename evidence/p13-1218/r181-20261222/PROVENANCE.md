# R181 provenance

SOURCE_HEAD=4149b57fe13e6d1d4c5fc95b1d0b39acdf3b0277
WHEEL_MD5=a88cdbbfe172c16a45470531e94c22ef
BUILD=COMPLETED DECODE=FROZEN PR=NOT_RUN BOARD_RELABEL=NOT_RUN

The selector change is in mlx/backend/rocm/quantized/qmm.hip. MLX_ROCM_QMV_USE_WARP=0 preserves the existing chooser; =1 selects the packed tiled route for M>=64 4-bit and 8-bit affine weights. A launch-site [qmm-path] TILED_KERNEL record is emitted at the existing tiled launch. The four wall arms are unprofiled; no rocprofv3 regime is mixed into the output gate.

The build used a fresh clone of the pushed commit at /var/tmp/r181-lane and installed into /var/tmp/r181-target with the box ROCm toolchain. build/build.env, build/build.log, build/clone.log, and build/driver.log preserve the build identity and timing. The wheel was stamped in every result JSON and in WHEEL-STAMPS.csv.

The output reference is reference/graded-phi4-unprofiled.json, copied from evidence/p13-1218/r168-pr-partition/results/unprofiled.json. Its stream is adc48af7fc0a03dc and its logits SHA256 is db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4. The selector-on checksum 595668569464e2a360d746a18c91d41b54109dc2affeb7650666d8a5c5bd41ea is a numerical defect, not a speed item.

The GPU lock was <HOME>/gpu.lock.1, acquired with flock. TMPDIR=/var/tmp, HOME=/var/tmp, XDG_CACHE_HOME=/var/tmp, and PYTHONDONTWRITEBYTECODE=1 were used. Personal identifiers are scrubbed in evidence content only; git authorship is unchanged.
