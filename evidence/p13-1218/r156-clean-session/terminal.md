# R156 clean-session result

STATUS: INSTRUMENT_FINDING. SESSION_ELAPSED_S=23. FAILED=1. RC=1. WHEEL_MD5=e91103079fb250d037b8374f313ea9e0. SOURCE_HEAD=890a863b55f08405fe02c1dbb5d37ad337d7edf6. BUILD=false. CANDIDATE_BUILD=NONE. PRODUCT_CHANGE=NONE. VLLM=UNTOUCHED.

Four arms completed: phi4 unprofiled and profiled, then llama32 unprofiled and profiled. Each arm has 10 reps with the cold rep excluded, nine steady records, route counters, and a stable stream digest. Both faces use identity_run_gen_tokens_1, labelled prefill+1 decode step. The session stopped at the llama32 coverage gate after the four runs; actual elapsed time is 23 seconds.

PHI4: coverage PASS at 0.8745664740, with per-rep range 0.8683096322 to 0.8800764524. Contamination is CONTAMINATED_FOR_CLASS_PRICING with 4 contaminated rows, so this is not a CLEAN funded baseline. Attention is 35.091631 ms over 97 launches, 0.361769392 ms/launch and 1.096613469 ms/layer. The WMMA row is 33.861507 ms over 31 launches, 1.092306677 ms/launch and 1.058172094 ms/layer.

LLAMA32: coverage FAIL at 0.8300235865, with per-rep range 0.8215582663 to 0.8567125994. Contamination is CONTAMINATED_FOR_CLASS_PRICING with 2 contaminated rows. Attention is 26.976693 ms over 85 launches, 0.317372859 ms/launch and 0.963453321 ms/layer. The WMMA row is 25.984650 ms over 27 launches, 0.962394444 ms/launch and 0.928023214 ms/layer.

FUNDED_BASELINE=NONE. Cloudy's required condition is coverage in band plus contamination CLEAN on both faces; phi4 is contaminated and llama32 is out of band. No speed sentence or percentage is published.

ANALYSIS_REPRODUCTION: the first analyzer run wrote both faces to one root and the second face overwrote the first analysis. The raw arms were preserved. Offline analyzers were rerun into separate face directories without another GPU run; phi4 returned 0 and llama32 returned 1 with the same coverage finding. The corrected run script writes separate face directories on future runs.

PACKET: results contains one JSON and one rc file per arm. Traces contains the two profiled kernel-trace CSVs under neutral names. phi4-analysis.json, phi4-terminal.md, llama32-analysis.json, and llama32-terminal.md contain the full per-rep rows, route counters, stream digests, class and kernel rollups, and contamination rows. Scripts and session records are scrubbed to placeholders.

R156-SESSION-DONE failed=1 card_seconds=23
