# R281 pre-flight stop

STATUS=STOPPED_AT_APPLY_CHECK. No build, card measurement, timing round, merge, or pull-request head change was made.

The R168 port commit `302af976edfd968fb74879b793f2ef7651f8d93a` does not apply to the brief's named shipping base `25fb6c5091e9fed0d2beae8a1b774bba15e55cca`. `git apply --check` returned 1 at `mlx/backend/rocm/flash_attention_wmma.hip:178` with `patch does not apply`.

The port parent blob is `685447acc9da60f7189fb6d9d5e528a6b5593905`, the named-base blob is `414bb2cc5c6597c299af38c2a16a666c2e01fcc6`, and the current lane blob is `c02b9ae50858cdcab498722a7d5a59c7a66b7ca0`. The current lane check also returns 1 at the same line.

The exact command outputs and object IDs are preserved in `preflight.json` and the two apply-check logs. A Cloudy ruling on the source conflict is required before any re-author or build.
