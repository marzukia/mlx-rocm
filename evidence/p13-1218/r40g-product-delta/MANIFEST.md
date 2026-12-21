# R40g evidence manifest

Inventory: inventory.md and inventory.json. The inventory classifies all 14 record-only commits and all 15 product-changing commits and ranks seven behaviour classes for phi4 prefill slowdown.
Raw mirror evidence: raw/ contains the range log, product log, per-commit stats, full commit diffs, direct product diff, diff stat, name status, and source snapshots used for line references. Trailing whitespace is normalized without changing commit IDs or diff content.
Reproducer: scripts/r40g_inventory.py validates the 14/15 commit counts and regenerates inventory.json from the raw logs.
Scope: CPU-only bare-mirror read. No card, build, GPU run, or revert is proposed.
Gate record: path-scan.json and line-wrap.json are generated before publication.
