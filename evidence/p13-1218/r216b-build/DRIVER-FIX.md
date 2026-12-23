# R216b driver launch fix

ATTEMPT=1; RUNS_COMPLETED=0; CARD_RUNS_STARTED=0; ROOT_CAUSE=the public identifier scrub replaced <HOME> with <HOME> in the driver's hard-coded paths, so subprocess launch failed with FileNotFoundError before the floor kernel ran. The failed driver log and empty floor log are preserved in provenance/r216b-driver-attempt1.log and provenance/r216b-floor-attempt1.log.
FIX=the driver now derives HOME_DIR from the runtime HOME environment variable and constructs ROOT, PY, PYROOT, MODEL, TMPDIR, and XDG_CACHE_HOME from it. No product source or built library changed. The corrected driver passed Python AST parsing; the bank digests and fresh-clone checks were regenerated before the retry.
RETRY=the stray literal-<HOME> output directory was moved aside, not deleted. The four-run session starts with a fresh output root and the same 120 s card hard stop.
