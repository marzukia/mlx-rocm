# R206 provenance and amended controls

SOURCE_HEAD=8da4e4d5c6131bcec68f53a091fa60c144f7e5c6; BASE_DIFF=qmm.hip only, 200 insertions at that commit; WHEEL_MD5=c5ec1e884b7e5abd14424c99960949b3.
RECONCILIATION=start_iso=2026-12-22T22:17:25Z; done_iso=2026-12-22T22:17:29Z; elapsed_s=4; rc=0; chunked_flag=OFF; pin=UNSET; output_gate=PASS; logits=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4; stream=adc48af7fc0a03dc.
WARM_PROBE=start_iso=2026-12-22T22:19:01Z; done_iso=2026-12-22T22:19:35Z; elapsed_s=34; rc=0; build_temp=/var/tmp/r205-full-build.
BUILD=start_iso=2026-12-22T22:19:50Z; done_iso=2026-12-22T22:22:49Z; elapsed_s=179; build_rc=0; wheel_md5=c5ec1e884b7e5abd14424c99960949b3; build_temp=/var/tmp/r206-full-build; scratch=/var/tmp/r206-full-tmp.
DUMP=start_iso=2026-12-22T22:22:49Z; done_iso=2026-12-22T22:22:56Z; elapsed_s=7; rc=2; R206_DUMP_LINES=6; error=RuntimeError [malloc_async] Unable to allocate 6012928 bytes (HBM full after cache reclaim); buffers=UNVALIDATED_DEVICE_OUTPUT because copies were taken between graph node additions.
FIRE_REGIONS=112 total fires, all M=977; rep0=31, rep1=31, rep2=25, rep90=25; timed_rep_fires=87; post_timed_rep_fires=25; all fires have merge_eq_c=1. Rep2 stopped at 25 when its allocation failed; rep90 is the separate output-generation pass, not a timed rep.
REPAIR=start_iso=2026-12-22T22:23:33Z; done_iso=2026-12-22T22:23:39Z; elapsed_s=6; rc=2; R206_DUMP_LINES=6; runner_stamps=rep0 value=0 and rep1 value=1; same HBM error.
ONE_REP=start_iso=2026-12-22T22:23:51Z; done_iso=2026-12-22T22:23:56Z; elapsed_s=5; rc=0; complete=true; R206_DUMP_LINES=6; runner_stamp=rep0 value=0; output_gate_error=HBM full after cache reclaim.
CAPTURE_ONLY=start_iso=2026-12-22T22:24:12Z; done_iso=2026-12-22T22:24:16Z; elapsed_s=4; rc=0; complete=true; output_gate=FAIL; captured_elements=200064; candidate_logits=b6504fc2f53086100a358a49746466211bbfa90c7637c8ff2aff8b28cb72ded4; generated stream=2e111bcf190cd0a2 rather than adc48af7fc0a03dc.
ACCURACY_BOARD=gate_pass=false; winner_unchanged=false; above_8_steps=200053/200064; changed_elements=200064; mean_bfloat16_steps=273.49881083584404; worst_bfloat16_steps=872.9154931227135; top64_inside=0; control=canonical reconciliation array; candidate=capture-only array.
CPU_EMULATION_COMPARISON=cpu-emulation/comparison.json; status=UNVALIDATED_DEVICE_OUTPUT; partial and merged values are reported but not used as a defect verdict.
RAW_SOURCES=raw results/logs and provenance copied from Neon; temporary probe variants are preserved under provenance/. Text files were sanitized for fleet identifiers before commit.
STOP=R206_BANKED_AWAITING_R207; Decode=FROZEN; PR=NONE; MERGE=NONE; ANCHOR=UNCHANGED; BOARD_RELABEL=NONE; VLLM=UNTOUCHED. No speed sentence; Cloudy computes percentages.
