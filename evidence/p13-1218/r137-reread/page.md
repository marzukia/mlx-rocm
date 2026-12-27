# R137 CPU re-read

STATUS: complete; no build and no GPU use. Candidate reads are RESCALE_AND_ACCUMULATE and INDEX_DEPENDENCE_REOPENED: the first gross residual occurs at k=1 and all gross records are in rows >=32.
SOURCE: R136 bank 9ab73073d6e94d601deb7f008d2b64affb0e2ca1. Raw ACC lines are analyzed directly with an explicit lane/element mapping; all-tile lines are retained as context. The reference is the independent R136 online-softmax builder. Fragment-to-tile self-consistency has zero mismatches but is not treated as proof of mapping correctness.
HEADS_SINGLE: floor 0.0078125. Raw ACC d=0 has no 10x-floor residual at k=0; first gross is k=1 in row groups 32-63 and 64-127. All-tile context has first gross at k=1 and maximum residual 28.372882846655273 at k=3, row group 64-127.
ROWS64: floor 0.015625. Raw ACC d=0 has no 10x-floor residual at k=0; first gross is k=1 in row group 32-63. All-tile context has first gross at k=1 and maximum residual 17.06111049986084 at k=1, row group 32-63.
FULL_TABLES: heads_single.json and rows64.json contain per-case, per-k, per-row-group max residual, beyond-floor count, beyond-10x-floor count, and first gross k. summary.json contains both analyses.
PROVENANCE: session.env records START and DONE, gpu_used=false, build=false, and the R136 source tip. The identifier scan and manifest are at the bank tip.
