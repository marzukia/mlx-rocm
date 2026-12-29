# Gap analysis brief — llama.cpp decode paths vs our ROCm decode

Operator order: msgId 1587395728299270257, verbatim: "There must be structural issues here causing our decode to be bad

Dispatch a gap analysis between llamacpp decode paths and ours"

## Question

At source head b0030cb16cd884679d5bfbd2eb5d0aeaecf6445a on candidate/r242-repeat-control, which structural differences between the reference decode path and ours explain the decode deficit? Resolve the current dispatch base by ls-remote at launch and verify ancestry. Separate measured facts from hypotheses; hardware is not a cause.

## Scope and controls

- Read-only code-first analysis. No builds, benchmarks, model loads, deploys, database edits, merges, remote history rewrites, anchor/gate/answer-key changes, or vLLM changes.
- Decode only. Prefill and MTP are context, not new graded rows.
- Precision is not a resource. Do not propose a narrower or wider dtype as the speed fix; test memory layout, staging, scheduling, occupancy, kernel selection, and full-width materialisation.
- Every gap claim needs a reference source or banked measurement. Do not invent a gate, floor, anchor, or answer key.
- Self-dispatch is authorized by operator msgId 1587397448626864140. Notify the orchestrator and supersede the earlier routed request; preserve the correction hold for all other work.

## Sources to read

- Our decode selection: mlx/backend/rocm/quantized/qmm.hip at b0030cb16cd884679d5bfbd2eb5d0aeaecf6445a, especially qmv_wide_kernel at line 3647, wide_qmv_eligible at line 4155, packed_read_eligible and scratch_mode at lines 4461 and 4502, wide_ok at line 4841, and the qmv_tiled path at line 4960.
- Our final projection: harness/f32_logits.py lines 10-38 and 101-178; harness/run.py lines 169-173.
- Graph-capture boundary: mlx/backend/rocm/allocator.cpp lines 978-984.
- Reference exemplar: evidence/p13-1218/r174-engine-neutral-mapping/MAPPING.md and MAPPING.csv at the record head. The banked reference source head is 9ad28c31f576d14d681ab4880dea4d61ad112af1. Resolve the actual reference checkout and record its repository and head; the mapping is a pointer, not a substitute for source.
- Reference matrix paths named by that mapping: ggml/src/ggml-cuda/mmvq.cu, ggml/src/ggml-cuda/mmq.cuh, and ggml/src/ggml-cuda/quantize.cu.
- Frozen anchors: harness/pins/llama-anchors-9070xt-1209.json and harness/pins/llama-mtp-anchors-9070xt-1214.json.
- Current diagnostic context: fleet memory entry 3040, the 2026-12-29 doer publication. Fetch its linked terminal cards before quoting any result.

## Required output

- A side-by-side path map covering kernel selection, dequantisation and materialisation, memory staging, launch and occupancy, final projection, and graph or capture behavior.
- For each candidate gap: exact source citation, mechanism, evidence status (measured, inferred, or unjudged), and one discriminating test with expected outcomes.
- Rank candidate gaps by expected decode impact. Every performance figure must name its leg, regime, units, denominator, and same-harness basis.
- Write the card incrementally on the record branch and record its URL. No in-run CI wait or inbox loop.

## Execution hygiene

- Read-only job: no compiles, builds, benchmarks, model loads, full-tree scans, or whole-binary symbol dumps. Use bounded reads of about 150 lines per file, grep with line limits, and git show --stat before hunks.
- Aim inside 15 minutes and 20 tool calls. Use a 150000-token bound on input+output+cache_read; report reasoning separately and do not mix the two accounting bases.
- Scratch files belong in the agent's own home directory. Mark unavailable sources cannot tell and move on.
- No wall-clock timeout is requested. If the executor adds one, require a budget line naming the bound and reason.
- Requested review profile: xhigh. Exit after posting the card and recording its URL.
