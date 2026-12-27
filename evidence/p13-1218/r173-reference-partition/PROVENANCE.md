# R173 provenance

Source order: Cloudy R173 record 8de26c3a. The run used the preserved llama.cpp reference vehicle, Phi-4-mini Q8 GGUF, and the banked 978-token prompt. The profiler was rocprofv3 1.3.2 with MD5 132cb6a860aa84f0457251da97f6aa73. The server, CLI, GGUF, prompt, and tool digests are in provenance.env and analysis.json.

The profiled arm used the reference client's start_ns and end_ns windows, excluded warmup, and selected KERNEL_DISPATCH rows from the profiler output directory. The analyzer maps reference kernel names explicitly into R170's six labels. Pooled family shares use pooled family GPU milliseconds divided by pooled family GPU milliseconds. Independent medians are retained separately and are not a share denominator.

The R170 comparison input is evidence/p13-1218/r170-family-pricing/analysis.json with MD5 5aecb074a8d9acef39a084133aca86c4. The compact input is scripts/ours-family-summary.json. Raw unscrubbed output remains outside the tracked tree at /tmp/r173-raw. Content-only scrubbing and the trace path rename are recorded in scrub-manifest.json; Git authorship is untouched.

The run started at 2026-12-22T10:10:53Z and finished at 2026-12-22T10:11:11Z with elapsed_s=18. The profiled and sanity arms returned rc=0. The analyzer returned rc=2 because the pre-registered cross-vehicle read fired INSTRUMENT_FINDING; no partition was published. decode=FROZEN, build=NOT_RUN, label=CANDIDATE_DENOMINATOR_NOT_YET_GRADED. No PR, merge, vLLM operation, or anchor change was made.
