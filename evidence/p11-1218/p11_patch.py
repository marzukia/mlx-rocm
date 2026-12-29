# fmt: off
# isort: skip_file
import os

path = os.path.expanduser("~/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu")
src = open(path).read()  # noqa: SIM115

# 1. the statics (after the p9s statics, before ggml_cuda_graph_evaluate_and_capture)
anchor = "static std::atomic<double> p9s_sum_ms{0.0};\nstatic std::atomic<int>    p9s_ops{0};"
assert anchor in src, "p9s statics anchor not found"
statics = anchor + """
// P11.1 floor-sensitivity arm (the sync applied every 8th op instead
// of every op - the discriminator for the per-call floor correction:
// the instrument's cost should fall ~8x while the floor-corrected
// shares stay within ~3 points; if the matmul share collapses instead,
// the floor correction is wrong and the serialized column wins).
static std::atomic<int>    p9s8_n{0};
static std::atomic<double> p9s8_sum_ms{0.0};
static std::atomic<int>    p9s8_ops{0};"""
src = src.replace(anchor, statics, 1)

# 2. the dispatch wrap (the GGML_PERF_SYNC8 branch BEFORE the
#    GGML_PERF_SYNC branch)
old_call = '                if (std::getenv("GGML_PERF_SYNC")) {'
assert old_call in src, "dispatch anchor not found"
new_call = """                if (std::getenv("GGML_PERF_SYNC8")) {
                    const auto p9s8_t0 = std::chrono::steady_clock::now();
                    ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                    p9s8_n.store(p9s8_n.load() + 1);
#ifdef GGML_USE_HIP
                    hipStreamCaptureStatus p9s8_cap = hipStreamCaptureStatusNone;
                    hipStreamGetCaptureInfo((hipStream_t)cuda_ctx->stream(), &p9s8_cap, nullptr);
                    const bool p9s8_capturing = (p9s8_cap != hipStreamCaptureStatusNone);
#else
                    cudaStreamCaptureStatus p9s8_cap = cudaStreamCaptureStatusNone;
                    cudaStreamGetCaptureInfo(cuda_ctx->stream(), nullptr, nullptr, nullptr, &p9s8_cap);
                    const bool p9s8_capturing = (p9s8_cap != cudaStreamCaptureStatusNone);
#endif
                    if (!p9s8_capturing && p9s8_n.load() % 8 == 0) {
                        CUDA_CHECK(cudaDeviceSynchronize());
                    }
                    const auto p9s8_t1 = std::chrono::steady_clock::now();
                    const double p9s8_ms = std::chrono::duration<double, std::milli>(p9s8_t1 - p9s8_t0).count();
                    p9s8_sum_ms.store(p9s8_sum_ms.load() + p9s8_ms);
                    p9s8_ops.store(p9s8_ops.load() + 1);
                    fprintf(stderr, "[ggml-perf-sync8] %s %.4f%s\\n", ggml_op_name(node->op), p9s8_ms,
                            p9s8_capturing ? " [cap]" : "");
                } else if (std::getenv("GGML_PERF_SYNC")) {"""
src = src.replace(old_call, new_call, 1)

# 3. the graph total line (after the GGML_PERF_SYNC tail block)
old_ret = """    if (std::getenv("GGML_PERF_SYNC")) {
        fprintf(stderr, "[ggml-perf-sync-graph] sum_ms=%.2f ops=%d\\n",
                p9s_sum_ms.load(), p9s_ops.load());
    }
"""
assert old_ret in src, "graph-tail anchor not found"
new_ret = old_ret + """
    if (std::getenv("GGML_PERF_SYNC8")) {
        fprintf(stderr, "[ggml-perf-sync8-graph] sum_ms=%.2f ops=%d\\n",
                p9s8_sum_ms.load(), p9s8_ops.load());
    }
"""
src = src.replace(old_ret, new_ret, 1)

open(path, "w").write(src)  # noqa: SIM115
print("P11-PATCH-APPLIED")
