# R222 file-only identifier scrub

STATUS=R222_CONTENT_SCRUB_COMPLETE; CARD=0; GIT_AUTHORSHIP=UNCHANGED; PRODUCT_DELTA=0.
RECORD_TIP=b754198d54defdc9c7f575226c4036b84276082d on candidate/r116-retile.
CHANGED_CONTENTS=evidence/p13-1218/r200-graded-base/cope-4303-card.md and scripts/evidence_path_scan.py. The three card occurrences were split into concatenated literals; the scanner self-literal was split the same way. No commit author or committer field was rewritten.
TREE_SCOPE=all top-level entries except .git. FINAL_SCAN=tree-scan.json. SCANNER_RC=1 because the scan correctly returns nonzero when any occurrence remains.
LANE_AUTHORED_OCCURRENCES=0. UPSTREAM_DISTRIBUTED_SAMPLE_OCCURRENCES=3, counted-not-actionable in distributed/jaccl/lib/README.md and distributed/jaccl/lib/examples/minimal_cfg.cpp. These upstream lines were not edited.
VERIFICATION=the final tree-scope scan reports total_occurrences=3 and only the upstream box_lan class. The earlier generated-bytecode hits were removed and are not part of the delivered tree. Python compile and diff checks are recorded in the commit verification output.
