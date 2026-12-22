STATUS=INSTRUMENT_FINDING PRIMARY_READ=b RUN_VALIDITY=VOID_FOR_FAILED_ATTEMPTS; SUPPORTED_FOLLOW_ON_VALID
UNPROFILED WALL PAIR (graded ruler; profiled arms are a different ruler)
UNPROFILED-WALL arm=wall-a status=COMPLETE complete=False median_ms=214.487973 logits_sha256=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 gate=True
UNPROFILED-WALL arm=wall-b status=COMPLETE complete=True median_ms=137.956162 logits_sha256=db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 gate=True
PROFILER SUPPORTED banner: version=1.3.2 git_revision=2b22ab0195cc1461cd9abf3b969e9dd7c10af350 rocm_version=7.14.0
PROFILER RESOLVED TOOL PATH=<GUEST_MODELS>/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3
PROFILER MD5=132cb6a860aa84f0457251da97f6aa73
PROFILED RUN status=COMPLETE complete=True median_ms=192.215853 logits_sha256=4ffaaad456bacc7412b603ab74b53b566fb1c9577661f53b483bbb919a3b53c7 gate=True
COVERAGE ratio=0.8888486125580929 band=0.85-1.0 row_count=5012 trace_kernel_rows=14214 steady_reps=4 remainder_ms=77.21941300000003 remainder_ratio=0.11115138744190711
SHARE class=dequant_materialisation gpu_ms=0.14964100000000002 launches=8 wall_share=0.00021539667451492305 covered_share=0.0002423322391143917
SHARE class=multiply gpu_ms=374.276287 launches=1016 wall_share=0.5387418392659292 covered_share=0.6061120326389872
SHARE class=everything_else gpu_ms=243.077548 launches=3988 wall_share=0.3498913766176488 covered_share=0.39364563512189854
DEQUANT-BLOCK dequant_materialisation_ms=0.14964100000000002 cijk_multiply_ms=333.339959 total_ms=333.4896 dequant_share=0.00044871264351272134 multiply_share=0.9995512873564874
READS a=NOT_FIRED b=FIRED c=NOT_FIRED d=FIRED PRIMARY_READ=b
INSTRUMENT-FINDING failed_legs=profiled,profiled-retry reasons=ZERO_ROWS,REGIME_MIX; supported follow-on=profiled-supported
NO SPEED SENTENCE; Cloudy computes shares and verdict. decode=FROZEN build=NOT_RUN PR=NOT_RUN BOARD_RELABEL=NOT_RUN
