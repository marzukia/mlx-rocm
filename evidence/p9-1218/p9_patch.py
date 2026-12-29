# fmt: off
# isort: skip_file
import os

path = os.path.expanduser("~/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu")
src = open(path).read()  # noqa: SIM115

# 1. the statics (after the p5c statics, before ggml_cuda_graph_evaluate_and_capture)
anchor = "static std::atomic<double> p5c_sync_tail_ms{0.0};"
assert anchor in src, "statics anchor not found"
statics = anchor + """
// P9 per-op-sync (the per-op wait form, the decode-step instrument,
// timing-only, env-gated, default OFF): the per-op wall = launch +
// the op's OWN GPU completion (the per-op device sync serializes -
// the dispatch-wall class's async gap is closed by the sync). The
// unpatched behavior is preserved when both env vars are unset (no
// timing calls at all - the else branch is the original call). The
// accumulators are process-wide (the statics); the [ggml-perf-sync]
// lines are the per-op split, the [ggml-perf-sync-graph] line the
// running total (each op is already synced - no separate tail).
static std::atomic<double> p9s_sum_ms{0.0};
static std::atomic<int>    p9s_ops{0};"""
src = src.replace(anchor, statics, 1)

# 2. the per-op dispatch wrap (the GGML_PERF_SYNC branch BEFORE the
#    GGML_PERF branch - the sync form is the P9 vehicle)
old_call = '                if (std::getenv("GGML_PERF")) {'
assert old_call in src, "dispatch anchor not found"
new_call = """                if (std::getenv("GGML_PERF_SYNC")) {
                    // P9 per-op-sync (the per-op wait form): the per-op
                    // wall = launch + the op's own GPU completion. The
                    // per-op device sync serializes the dispatch class
                    // (the async gap is closed by the sync). The sync is
                    // SKIPPED inside a CUDA graph capture (a device sync
                    // breaks the capture - the line is marked [cap], the
                    // dispatch wall only, the capture class stated).
                    const auto p9s_t0 = std::chrono::steady_clock::now();
                    ok = ggml_cuda_compute_forward(*cuda_ctx, node);
#ifdef GGML_USE_HIP
                    hipStreamCaptureStatus p9s_cap = hipStreamCaptureStatusNone;
                    hipStreamGetCaptureInfo((hipStream_t)cuda_ctx->stream(), &p9s_cap, nullptr);
                    const bool p9s_capturing = (p9s_cap != hipStreamCaptureStatusNone);
#else
                    cudaStreamCaptureStatus p9s_cap = cudaStreamCaptureStatusNone;
                    cudaStreamGetCaptureInfo(cuda_ctx->stream(), nullptr, nullptr, nullptr, &p9s_cap);
                    const bool p9s_capturing = (p9s_cap != cudaStreamCaptureStatusNone);
#endif
                    if (!p9s_capturing) {
                        CUDA_CHECK(cudaDeviceSynchronize());
                    }
                    const auto p9s_t1 = std::chrono::steady_clock::now();
                    const double p9s_ms = std::chrono::duration<double, std::milli>(p9s_t1 - p9s_t0).count();
                    p9s_sum_ms.store(p9s_sum_ms.load() + p9s_ms);
                    p9s_ops.store(p9s_ops.load() + 1);
                    fprintf(stderr, "[ggml-perf-sync] %s %.4f%s\\n", ggml_op_name(node->op), p9s_ms,
                            p9s_capturing ? " [cap]" : "");
                } else if (std::getenv("GGML_PERF")) {"""
src = src.replace(old_call, new_call, 1)

# 3. the graph total line (after the GGML_PERF tail block)
old_ret = """    if (std::getenv("GGML_PERF")) {
        const auto p5c_t0 = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto p5c_t1 = std::chrono::steady_clock::now();
        p5c_sync_tail_ms = std::chrono::duration<double, std::milli>(p5c_t1 - p5c_t0).count();
        fprintf(stderr, "[ggml-perf-graph] sum_ms=%.2f ops=%d sync_tail_ms=%.2f\\n",
                p5c_sum_ms.load(), p5c_ops.load(), p5c_sync_tail_ms.load());
    }
"""
assert old_ret in src, "graph-tail anchor not found"
new_ret = old_ret + """
    if (std::getenv("GGML_PERF_SYNC")) {
        fprintf(stderr, "[ggml-perf-sync-graph] sum_ms=%.2f ops=%d\\n",
                p9s_sum_ms.load(), p9s_ops.load());
    }
"""
src = src.replace(old_ret, new_ret, 1)

open(path, "w").write(src)  # noqa: SIM115
print("P9-PATCH-APPLIED")
