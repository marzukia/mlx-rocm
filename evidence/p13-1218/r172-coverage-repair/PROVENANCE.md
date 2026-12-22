# R172 provenance

Source ruling: d4cac9b03673eaca5afeeaa20a0e9b2b931e7bb3. The restored analyzer adds PER_REP_COVERAGE_OUT_OF_BAND beside the existing pooled gate and publishes SHAPE_ONLY when any per-rep ratio is outside 0.85-1.0.
The analyzer ran on a copy of the R168 bank. The raw trace MD5 before and after is f270384c62b11371198b58098833d195. Analyzer exit 2 is the expected INSTRUMENT_FINDING result, not a successful budget publication.
Rep 1 coverage is 0.8297140709067459 and is outside the band. Pooled coverage is 0.8696580983453631; the median per-rep value is 0.8753081730230077. The names are kept separate.
SHARE.md uses the six amended R170 families and carries the R35 label independent medians, do not sum to 100 percent. The summing column is audit context, not a gate denominator. No card, build, PR, merge, anchor change or vLLM change is made.
