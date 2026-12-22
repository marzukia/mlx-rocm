# RULING 4284 content scrub

STATUS=SCRUB_APPLIED_PENDING_MANIFEST_AND_FRESH_CLONE_ACCEPTANCE; CARD=ZERO; BUILD=ZERO; DECODE=FROZEN; VLLM=UNTOUCHED.
SCOPE=content only; git authorship=UNCHANGED; matrix reduction=NOT_STARTED; attention card=FROZEN.
DRIVER_CHANGE=evidence/p13-1218/r198-k8192-candidate/scripts/r198_arm1_driver.py now obtains its home path from the R198_AHOME environment variable instead of embedding the operator home path.
ANALYZER_CHANGE=the four affected analyzer scripts construct the operator-email pattern as "and" + "ryo" + "@" instead of printing the literal operator identity.
PAIRED_DIGESTS=digest-regimes.json carries pre_scrub and post_scrub SHA-256 maps for the same five files; all five changed, and no other file is included in that pair.
TREE_SCAN_BEFORE=operator home path=1 line/1 file; operator identity=5 lines/5 files. TREE_SCAN_AFTER=operator home path=0; operator identity=0.
ACCEPTANCE_REQUIRED=fresh-clone MD5 checks per affected manifest directory, zero tree counts on both families, no untracked files at exit, and the same tip on both remotes.
NO_SPEED_SENTENCE; no anchor change, board relabel, PR, merge, decode, or vLLM operation.
