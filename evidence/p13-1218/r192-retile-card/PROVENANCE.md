# R192 provenance

RECORD_BRANCH=candidate/r116-retile
RECORD_HEAD=65197e4aef98e5bc12a34f0aa94b35133755fa0b
WHEEL_SOURCE_HEAD=0be103d1eab70736ca2d424ebb7d0e6abe6b5aa2
WHEEL_MD5=a88cdbbfe172c16a45470531e94c22ef
PROFILER_MD5=132cb6a860aa84f0457251da97f6aa73
PROMPT_SHA256=959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da
REMOTE_RAW=/var/tmp/r192-run-attempt1
BANKED_RAW=attempt1/; personal paths and host directories are scrubbed content-only, with raw CSV bytes unchanged.
DRIVER=scripts/r192_driver.py; PROBE=scripts/r192_probe.py; ANALYZER=scripts/r192_analyze.py; SCRUB=scripts/r192_scrub.py.
The driver used the existing wheel and lane, took the GPU lock, set TMPDIR=/var/tmp, and wrote one result file per arm as each arm completed. The analyzer sorts rows by integer Dispatch_Id before window selection and aggregation.
FRESH_CLONE_PROOF=FRESH-CLONE.md; PROOF_COMMIT=37ae598bfeaacc04caf29e8de975dfea2b98f7af; final mirror verification follows.
