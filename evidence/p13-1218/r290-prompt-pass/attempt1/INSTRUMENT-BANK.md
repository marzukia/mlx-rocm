# R290 instrument bank

STATUS=APPLIED_FILES_BANKED; CARD=NONE; PRODUCT_CHANGE=NONE.

The executed probe, launcher, and their supporting instruments are copied unchanged into `driver/`. Their MD5 values match the files named by the raw session log under `/var/tmp/r290-scripts-15f97891`; the raw log is not rewritten. The launcher defaults resolve those instruments relative to its own `SCRIPT_DIR`, so the bank copy runs by repo-relative path.

- `driver/r290_cost_probe.py`: md5 `8e7edd3c3a4f05d0e4becf68810c102a`.
- `driver/r290_run.sh`: md5 `3fbad032731235809140b6765bc8e22e`.
- Supporting observer, wrapper, device, yardstick, VRAM, finalizer, and brief copies are listed in `MD5SUMS`.

No new measurement was run for this banking step.
