# R168 provenance

Remote session: <HOME>/r168-pr-partition-20261222 on <HOST>.

Raw arms: results/unprofiled.json and results/profiled.json, with byte-identical copies under raw/. Both arms used the PR default route, source head ff7bb2589018cc079e375d65d5d44e89dc19fffc, wheel MD5 637ff91e27b1ed966bec41335bd6e674, and the frozen prompt hash 959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da.

Trace: the original rocprofv3 output was <HOME>/r168-pr-partition-20261222/traces/profiled/<HOST>/2558677_kernel_trace.csv. The bank stores the same CSV under traces/profiled/node-a/2558677_kernel_trace.csv; path normalization is content-only and the raw bytes are preserved.

Analysis: analysis-remote.json and terminal-remote.md preserve the remote analyzer output. analysis.json and terminal.md are the local bank verification output. The original parser traceback is logs/analyze.log; the successful remote rerun is results/analyzer-rerun.env and the local verification is results/local-verification.env.

Scope: decode=FROZEN; build=NOT_RUN; no PR, merge, vLLM, answer-key, or anchor change.
