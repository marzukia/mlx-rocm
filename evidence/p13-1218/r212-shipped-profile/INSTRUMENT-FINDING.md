# R212 immediate instrument finding

STATUS=INSTRUMENT_FINDING; ANALYSIS_PUBLISHED=FALSE; BUILD=NONE; TIMED_CARD=NONE; DECODE=FROZEN; PR=#14_HEAD_ff7bb258_UNCHANGED; ANCHOR=UNCHANGED; VLLM=UNTOUCHED.
SOURCE_HEAD=ff7bb2589018cc079e375d65d5d44e89dc19fffc; WHEEL_MD5=637ff91e27b1ed966bec41335bd6e674; PROFILER=rocprofv3 version 1.3.2; PROFILER_MD5=132cb6a860aa84f0457251da97f6aa73; BUILD=NOT_RUN.
SESSION=start_iso=2026-12-22T23:21:27Z; done_iso=2026-12-22T23:21:32Z; elapsed_s=5; runs_completed=2/2; session_rc=1. Each profiler invocation returned rc=1.
EXACT_ERROR=both logs contain LLVM ERROR: IO failure on output stream: Disk quota exceeded. No trace files and no probe result JSON were produced. The derived per-run result records are raw/results/shipped1-result.json and raw/results/shipped2-result.json; the original rc files and logs are preserved beside them.
ZERO_OR_UNUSABLE_KERNEL_ROWS=true; trace_files=0; kernel_rows=0; analysis_published=false. The pre-registered immediate instrument-finding rule fires, so no second profiler attempt and no share analysis are published.
QUOTA_EVIDENCE=provenance/r212-quota-evidence.log preserves df, ulimit, findmnt, and profiler version output. ROOT_CAUSE=NOT_PROVEN; the exact tool error is reported without inventing a filesystem diagnosis.
RAW_SOURCES=raw/command.txt, raw/session.env, raw/logs/shipped1.log, raw/logs/shipped2.log, raw/results/preflight.env, raw/results/shipped1.rc, raw/results/shipped2.rc. The capture script is provenance/capture-script.sh.
NEXT_ROUTE=library-counter route named by Cloudy; no further profiler attempt is made in this bank. C2/C3 remain FROZEN.
