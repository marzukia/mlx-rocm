# R293 tree-scope identifier scrub

STATUS=COMPLETE; ACTIONABLE_HIT_COUNT=0; SCANNER_TOTAL=3; GIT_AUTHORSHIP=UNCHANGED; MERGE=NOT_PERFORMED.

## Scope and result

- Scanned 15,115 tracked and untracked files for content and relative-path identifiers. The actionable families have zero hits.
- The scanner's three remaining hits are generic example addresses in two third-party JACCL files: `mlx/distributed/jaccl/lib/README.md` and `mlx/distributed/jaccl/lib/examples/minimal_cfg.cpp`. They are not fleet host addresses and were left unchanged.
- The repository organisation namespace has 11 occurrences in 8 files. It is required repository provenance and is counted-not-actionable, not a personal operational leak.
- Pre-scrub digest regimes are preserved in `evidence/p13-1218/r242-repeat-control/SCRUB-PRE-r293.md`, `evidence/p13-1218/r246-yardstick/SCRUB-PRE-r293.md`, `evidence/p13-1218/r291-qwen35-attribution/attempt1/SCRUB-PRE-r293.md`, and the R294 `SCRUB-PRE-r294.md` files.

## Regression checks

- Python compilation passed for the eight modified scrub and scanner files.
- Sample scrub tests passed for operator, guest-user, guest-model, hostname, tailnet, guest-LAN, personal-domain, and personal-email replacements. The scanner still fires on the unsplit runtime literals.
- The R294 and R290 banks pass their MD5 checks. The R294 bank has zero identifier hits; the R290 bank has zero identifier hits.

## Cope landing

COPE_1224A_CONTENT_LANDED=YES. The audit file at `evidence/p13-1224a1/COPE-1224A1-4415-4416.md` is byte-identical between the record tip and `cope/1224a` (blob `0c20731f9840835dbf1878c8b5849fe40a7be22c`). The branch's two audit commits were applied on the record line under different SHAs, so no merge or force-push was needed.
