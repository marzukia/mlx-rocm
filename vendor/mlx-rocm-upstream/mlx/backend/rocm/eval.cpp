// Copyright © 2025 Apple Inc.

#include "mlx/backend/gpu/eval.h"
#include "mlx/backend/rocm/allocator.h"
#include "mlx/backend/rocm/device.h"
#include "mlx/backend/rocm/event.h"
#include "mlx/backend/rocm/graph_decode_pilot_logic.h"
#include "mlx/primitives.h"
#include "mlx/scheduler.h"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

// G1 root-cause instrumentation (defined in device.cpp, gated by MLX_G1_TRACE).
namespace mlx::core::rocm {
extern long g1_trace_n;
extern std::atomic<bool> g_decode_capturing;
// G1 first-error tracking (defined in device.cpp).
extern void g1_check_hip(const char* call, hipError_t err, const char* phase = nullptr);
}

namespace mlx::core::gpu {

// --- Graph decode autopilot (serve/lm path wiring) -------------------------
// The build-once decode-graph backend (decode_capture_*, decode_arena_*) was
// complete but DORMANT: only the C API gpu_set_graph_decode_mode set the
// mode and nothing in-tree or in mlx-lm ever called it, so every decode step
// ran eager (~1,070 launches + ~20 commits/token). This autopilot wires the
// serve/lm path: on the default stream it watches the eval-step pattern
// (one dispatch burst per mx.eval/mx.async_eval, ending with the no-op
// "Synchronize" primitive) and, once it sees the decode-shaped pattern — a
// large step (prefill chunk) followed by two small, stable steps (decode
// tokens) — it captures the next small step into ONE HIP graph (the
// deterministic decode arena keeps every token's buffer addresses identical)
// and, for each subsequent matching step, refreshes the captured exec via
// hipGraphExecUpdate and launches it once per token.
//
// OFF BY DEFAULT; MLX_ROCM_GRAPH_DECODE=1 enables the whole autopilot.
// Any capture failure or shape mismatch falls back to eager (and cools
// down), so the worst case is exactly today's behavior.
//
// Tunables: MLX_ROCM_GRAPH_DECODE_BIG_OPS (default 4000 — a step with at
// least this many evals is "large" and resets the arming streak),
// MLX_ROCM_GRAPH_DECODE_ARENA_MB (default 2048 — decode arena capacity,
// doubled on overflow up to 8 GB).

namespace {
bool g1_trace_on() {
  static const bool on = std::getenv("MLX_G1_TRACE") != nullptr;
  return on;
}
long g1_trace_ops_limit() {
  static const long lim = [] {
    const char* e = std::getenv("MLX_G1_TRACE_OPS");
    return e ? std::atol(e) : 0;
  }();
  return lim;
}

// STATIC LAYOUT (B-substrate in-pass reclaim, ruling bjZGS08rUHEB): the
// layout mechanism applies only to the prefill classes (the pass-shaped
// steps, batch > 4); the decode classes (T=1, S=3, S=4) keep the existing
// bump-arena decode path untouched.
static bool sl_on() {
  static const bool on = [] {
    const char* e = std::getenv("MLX_ROCM_STATIC_LAYOUT");
    return e && e[0] == '1';
  }();
  return on;
}
static bool sl_class(long batch) {
  return sl_on() && batch > 4;
}

using rocm::GdPilotLogic;  // the unit-tested pilot state machine

struct GraphDecodePilot : public GdPilotLogic {
  // The pure state machine (arming streak, kind gating, replay divergence, step-end resolution) lives in the unit-tested GdPilotLogic base (graph_decode_pilot_logic.h); this struct adds the HIP-facing bookkeeping (arena, encoder, slot data).
  std::mutex mu;
  long step_seq{0};        // step counter (logging; the exec slot is the step class' slot, GdPilotLogic::slot_for_batch)
  size_t arena_cap{0};
  bool arena_realloc{false};  // deferred: arena base must be (re)allocated
  long arena_incarnation{0};   // bumped on every (re)allocation of the base (logging)
  long log_n{0};

  // --- Exec-cache replay: capture once per shape, then replay the
  // cached graph (hipGraphLaunch) instead of re-capturing every step.
  std::vector<std::string> capture_names;  // names recorded during a capture
  void* capture_slot_data[5]{nullptr};  // slot VAs baked into the exec
  // Per-step CPU cost of the replay path (first op -> graph launch).
  double cpu_total_ms{0.0};
  long cpu_n{0};
  double cpu_max_ms{0.0};
  std::chrono::steady_clock::time_point cpu_t0;

  void log(const char* fmt, ...) {
    // Rate-limited: first 8 events, then every 256th, so a long generation does not flood stderr but a failure is always visible.
    if (log_n < 8 || (log_n % 256) == 0) {
      va_list ap;
      va_start(ap, fmt);
      fprintf(stderr, "[g1] ");
      vfprintf(stderr, fmt, ap);
      fprintf(stderr, "\n");
      va_end(ap);
    }
    log_n++;
  }
};

GraphDecodePilot& pilot() {
  static GraphDecodePilot p;
  p.big_ops = [] {
    const char* e = std::getenv("MLX_ROCM_GRAPH_DECODE_BIG_OPS");
    return e ? std::max<long>(100, std::atol(e)) : 4000;
  }();
  // WIRING-FIX (WAVE-38 code angle t3817, binding correction): the
  // fused-protocol mega-op class (2-23 ops per eval, <100) never opens the
  // 289/315 arming gate at the default micro_max=100 (silent return false;
  // deterministic on the SL lib, proven by the lock-held probe). The
  // battery lowers the threshold via MLX_ROCM_GD_MICRO_MAX (2): mega-op
  // steps become arming candidates; the op-count shape_match streak + the
  // S-keyed verify separation carry the rest. Unset = 100 = stock behavior.
  p.micro_max = [] {
    const char* e = std::getenv("MLX_ROCM_GD_MICRO_MAX");
    return e ? std::max<long>(1, std::atol(e)) : 100;
  }();
  // MLX_ROCM_GRAPH_DECODE_VERIFY=1: arm the S>1 verify (batched) steps as
  // their own capture/replay class (per-S, a separate exec slot per S).
  // Off by default: the pre-verify behavior (a T>1 step runs eager and
  // clears the T=1 arming) is preserved bit for bit.
  p.enable_verify([] {
    const char* v = std::getenv("MLX_ROCM_GRAPH_DECODE_VERIFY");
    return v && std::string(v) == "1";
  }());
  return p;
}

bool gd_env_enabled() {
  static const bool e = [] {
    const char* v = std::getenv("MLX_ROCM_GRAPH_DECODE");
    return v && std::string(v) == "1";
  }();
  return e;
}

size_t gd_arena_cap() {
  static const size_t c = [] {
    const char* e = std::getenv("MLX_ROCM_GRAPH_DECODE_ARENA_MB");
    return static_cast<size_t>(e ? std::max<long>(64, std::atol(e)) : 2048) *
        1024 * 1024;
  }();
  return c;
}

bool gd_is_default_stream(Stream s) {
  auto d = default_device();
  if (d.type != Device::gpu) {
    return false;
  }
  auto ds = default_stream(d);
  return s.device == ds.device && s.index == ds.index;
}

// Invalidate every class' armed replay (T=1 + all verify keys): their
// cached execs reference the old arena base (freed by the reallocation, or
// stale after a session reset that re-allocates the slot region at new
// VAs). The next step of each class re-captures (end_record overwrites the
// exec and re-records the slot H2D at the new VAs).
void gd_invalidate_all_replays(GraphDecodePilot& p) {
  p.replay_armed = false;
  p.replay_slot = -1;
  for (auto& [sb, k] : p.verify_keys) {
    (void)sb;
    k.replay_armed = false;
    k.replay_slot = -1;
  }
}

void gd_tear_down(GraphDecodePilot& p) {
  // Back to eager: mode off. The arena is ended and the captured execs
  // destroyed DEFERRED (at the next gd_begin_capture): the just-launched
  // graph may still be in flight, and destroying its exec / freeing its
  // arena base while it runs would read freed memory.
  rocm::set_graph_decode_mode(false);
  rocm::set_gd_idx_persistent(false);
  p.arena_realloc = true;  // also ends an idle arena from a prior capture
}

// Shared arena setup for capture AND replay steps: deferred arena
// teardown, arena begin/reset, per-key floor reset (or first-capture start
// above everything live), decode mode on.
// Returns false when the step must run eager (arena setup failed).
bool gd_step_prepare(GraphDecodePilot& p, Stream s) {
  auto& enc = rocm::get_command_encoder(s);
  auto stream = static_cast<hipStream_t>(enc.stream());
  if (p.active) {
    // The previous captured step's launch may still be in flight on this stream, and its input/idx buffers live in the decode arena. The arena reset-to-floor and the step's re-allocations below must not run until the in-flight kernels have finished reading those slots (the input H2D happens outside the capture; replay depends on the slot content surviving). Synchronize before touching the arena.
    if (hipStreamQuery(stream) != hipSuccess) {
      (void)hipStreamSynchronize(stream);
      (void)hipGetLastError();
    }
  }
  if (p.arena_realloc) {
    // The previous capture's launch (if any) must be done before the old
    // arena base is freed. In the normal generate/serve flow the CPU has
    // already waited on the step event; hipStreamQuery makes it explicit.
    if (hipStreamQuery(stream) != hipSuccess) {
      (void)hipStreamSynchronize(stream);
      (void)hipGetLastError();
    }
    if (p.active) {
      rocm::allocator().decode_arena_end();
      p.active = false;
    }
    p.arena_realloc = false;
  }
  const void* base_before = rocm::allocator().decode_arena_base_ptr();
  if (!p.active) {
    if (p.arena_cap == 0) {
      p.arena_cap = gd_arena_cap();
    }
    if (!rocm::allocator().decode_arena_begin(
            p.arena_cap, s.device.index, static_cast<void*>(stream))) {
      p.log(
          "graph decode: arena begin failed (cap=%zu MB); staying eager",
          p.arena_cap >> 20);
      if (p.step_batch > 0 && p.verify) {
        p.cool_down();
      } else {
        p.arming = GraphDecodePilot::Arming::Cooldown;
        p.next_capture = false;
      }
      return false;
    }
    p.active = true;
    p.arena_incarnation++;
  }
  const void* base_after = rocm::allocator().decode_arena_base_ptr();
  if (base_before != base_after) {
    // The base moved (a capacity growth): every class' cached exec
    // references the freed base (all classes, not just this step's: a
    // per-S verify class armed independently would otherwise replay a
    // freed-base exec on its next interleaved step). Invalidate them
    // all; the allocator has already cleared the per-key floors for
    // the new base (each class' first step on the new base is a fresh
    // capture).
    gd_invalidate_all_replays(p);
  }
  // Per-key prefix floor: this step's class reclaims its own prefix only
  // (reset-to-floor). The other classes' live prefixes — whose VAs their
  // execs baked in — are never touched (a shared single-floor reset would
  // let this class' re-allocations alias them; the 2nd-capture RCA line).
  const long key = GdPilotLogic::slot_for_batch(p.step_batch);
  rocm::allocator().decode_arena_set_current_key(key);
  if (rocm::allocator().decode_arena_floor_frozen(key)) {
    rocm::allocator().decode_arena_reset_to_floor(key);
  } else {
    // First capture of this class (or a fresh base): start above everything
    // live (the shared slot region + the other classes' live prefixes), so
    // the classes' prefix regions are disjoint by construction.
    rocm::allocator().decode_arena_offset_to_high_water();
  }
  // Pre-allocate the slot region (6 wrappers: value slots 0-3 + zero slot +
  // token-id slot) device buffers (arena bump, no hip calls) and their
  // pinned host buffers BEFORE the capture window: hipHostMalloc during a
  // capture invalidates it on ROCm 10.1 (observed: first capture step died
  // at the first slot use, the next launch failing with
  // hipErrorStreamCaptureInvalidated). Cached slots (re-allocated with the
  // arena) are a no-op here, so capture and replay steps keep identical
  // layouts without the K3 double-reserve hack (the per-key floor makes the
  // fresh/cached distinction structural: a fresh key starts at 0 with the
  // slots allocated below its floor; a cached key starts at its own floor,
  // above the shared slot region).
  for (int i = 0; i < 4; ++i) {
    (void)rocm::allocator().decode_value_slot(i);
  }
  (void)rocm::allocator().decode_zero_slot();
  (void)rocm::allocator().decode_token_slot();
  // Freeze this class' prefix floor (the prefix start, after the shared
  // slots have settled). First capture only: a frozen floor is persistent
  // for the base's life and this is then a no-op.
  if (!rocm::allocator().decode_arena_floor_frozen(key)) {
    rocm::allocator().decode_arena_freeze_floor(key);
  }
  // GD-idx (t1099 R3): materialize the persistent idx slot BEFORE the window
  // too: its lazy hipMalloc/hipHostMalloc would otherwise run inside the
  // capture window on the first capture, and hip* during a capture
  // invalidates it on ROCm 10.1 (same failure class as above).
  (void)rocm::allocator().decode_idx_slot();
  // GD-idx (R4-fix v2): same pre-window materialization for the per-gather
  // indirect-idx pointer pairs (4 x 8 B device slots + their pinned host
  // shadows): the captured H2D nodes bake the slot VAs, and a lazy
  // hipMalloc inside the capture window would invalidate them (same
  // class).
  rocm::allocator().decode_idx_ptrs_materialize();
  rocm::set_graph_decode_mode(true);
  // GD-idx (R4): the persistent token-delivery flag (the Load small path gate):
  // the next step's token Load lands BEFORE this prepare (previous step's tail),
  // but every LATER step's Load must fire regardless of the window mode; the
  // arena is secured here so the flag is live for this and all following steps
  // until a teardown/retract clears it.
  rocm::set_gd_idx_persistent(true);
  if (std::getenv("MLX_G1Y_DEBUG") != nullptr) {
    auto& al = rocm::allocator();
    fprintf(stderr,
            "[g1] prepare active=%d base=%p cap=%zu off=%zu floor=%zu "
            "slot0=%p slot1=%p slot2=%p zero=%p\n",
            (int)al.decode_arena_active(), al.decode_arena_base_ptr(),
            al.decode_arena_capacity(), al.decode_arena_offset(),
            al.decode_arena_floor_offset(),
            rocm::allocator().decode_value_slot(0).data,
            rocm::allocator().decode_value_slot(1).data,
            rocm::allocator().decode_value_slot(2).data,
            rocm::allocator().decode_zero_slot().data);
    for (int i = 0; i < 4; ++i) {
      if (rocm::allocator().decode_value_slot(i).data !=
          p.capture_slot_data[i]) {
        fprintf(stderr,
                "[g1] prepare: slot %d moved (capture=%p now=%p)\n",
                i, p.capture_slot_data[i],
                rocm::allocator().decode_value_slot(i).data);
      }
    }
  }
  return true;
}

// First op of a step that is to be captured. The arena makes every token's allocations land at identical addresses, so the captured exec's baked pointers stay valid for every later token.
void gd_begin_capture(GraphDecodePilot& p, Stream s) {
  p.capture_names.clear();
  if (!gd_step_prepare(p, s)) {
    return;
  }
  // GD-idx (R4-fix v2): a fresh capture records FRESH H2D + indirect-gather
  // nodes in this window; there is no per-incarnation state to reset (the
  // pointer pairs are persistent and their pinned host shadows are
  // rewritten in place by every step's gather op).
  auto& enc = rocm::get_command_encoder(s);
  if (sl_class(p.step_batch)) {
    rocm::allocator().sl_layout_arm();
  }
  if (!enc.decode_capture_begin(
          (int)GdPilotLogic::slot_for_batch(p.step_batch))) {
    p.log("graph decode: capture begin failed; staying eager");
    gd_tear_down(p);
    if (p.step_batch > 0 && p.verify) {
      p.cool_down();
    } else {
      p.next_capture = false;
    }
  }
}

// First op of a replay step: same arena setup as a capture step, but no stream capture — the cached exec is launched at step end and the step's per-op launches are suppressed (the graph nodes recorded at the initial capture re-run them; per-step values ride the persistent value slots, rewritten from the host before the graph launch).
void gd_begin_replay(GraphDecodePilot& p, Stream s) {
  if (!gd_step_prepare(p, s)) {
    p.step_kind = GraphDecodePilot::Kind::Eager;
    return;
  }
  if (sl_class(p.step_batch)) {
    rocm::allocator().sl_layout_arm();
  }
  rocm::get_command_encoder(s).set_decode_replay_suppress(true);
  p.cpu_t0 = std::chrono::steady_clock::now();
}

// Step-class detection on a step's first op: a verify (batched) step's token indices are [1, S] with S > 1 — the class is S (the batch size, the only shape dimension that varies across steps of a class); a T=1 AR decode step's are [1, 1]. Weight inputs are [V, D] (shape(0) != 1). With verify off, the caller takes the pre-verify path (a T>1 step runs eager and clears the T=1 arming).
long gd_step_batch(const array& arr) {
  if (std::getenv("MLX_G1Y_DEBUG") != nullptr) {
    static int n = 0;
    if (n < 6) {
      n++;
      fprintf(stderr, "[g1] first-op %s inputs:", arr.primitive().name());
      for (auto& in : arr.inputs()) {
        fprintf(stderr, " [ndim=%ld", in.ndim());
        for (size_t i = 0; i < in.ndim() && i < 4; ++i) {
          fprintf(stderr, ":%ld", in.shape(i));
        }
        fprintf(stderr, "]");
      }
      fprintf(stderr, "\n");
    }
  }
  for (auto& in : arr.inputs()) {
    if (in.ndim() == 2 && in.shape(0) == 1 && in.shape(1) > 1) {
      return in.shape(1);
    }
  }
  return 1;
}

// Last op of a step (the "Synchronize" primitive of every eval burst).
// Ends the capture (if this step was captured), validates the shape, and advances the arming state machine for the next step.
void gd_step_end(GraphDecodePilot& p, Stream s, long ops) {
  auto& enc = rocm::get_command_encoder(s);
  const bool big = ops >= p.big_ops;
  const bool vkey = p.step_batch > 0 && p.verify;
  const long eslot = GdPilotLogic::slot_for_batch(p.step_batch);
  // Class-aware cool-down (the legacy path pokes the T=1 fields directly;
  // with verify on, this step's class is its S key and the T=1 fields
  // must not be touched).
  auto class_cool = [&]() {
    gd_tear_down(p);
    if (vkey) {
      p.cool_down();
    } else {
      p.arming = GraphDecodePilot::Arming::Cooldown;
      p.small_streak = 0;
      p.prev_small_ops = -1;
    }
  };
  p.step_seq++;
  if (sl_class(p.step_batch) &&
      p.step_kind != GdPilotLogic::Kind::Eager &&
      rocm::allocator().decode_arena_overflowed()) {
    // STATIC LAYOUT divergence: the malloc order differs from the trace -
    // the captured/replayed exec's slots are stale. Cooldown + re-trace;
    // this step's launch is best-effort (the fail-safe is exactly today's
    // eager behavior on the next step).
    p.log("static layout: slot divergence (kind=%d); cooldown + re-trace",
          (int)p.step_kind);
    rocm::allocator().sl_layout_reset();
    rocm::allocator().sl_layout_release();
    class_cool();
    return;
  }
  if (p.active && p.step_kind == GdPilotLogic::Kind::Replay) {
    // This step replayed the cached exec (per-op launches were suppressed). Time the CPU side (first op -> graph launch).
    double dt = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - p.cpu_t0)
                    .count();
    p.cpu_total_ms += dt;
    p.cpu_n++;
    p.cpu_max_ms = std::max(p.cpu_max_ms, dt);
    const auto end =
        p.replay_end(ops, rocm::allocator().decode_arena_overflowed());
    if (end == GdPilotLogic::ReplayEnd::GrowArena) {
      // Some allocations escaped the arena: same treatment as the capture-time overflow — this step's launch is best-effort, the next step of this class re-captures with a bigger arena.
      if (p.arena_cap < 8ULL * 1024 * 1024 * 1024) {
        p.log(
            "graph decode: replay arena overflowed (cap=%zu MB); "
            "doubling and re-capturing",
            p.arena_cap >> 20);
        p.arena_cap <<= 1;
        p.arena_realloc = true;
      } else {
        p.log("graph decode: replay arena overflowed at cap; cooling down");
        class_cool();
      }
      if (vkey) {
        p.rearm_capture();
      } else {
        p.next_capture = true;
        p.replay_armed = false;
      }
      (void)enc.decode_capture_replay((int)p.cur_replay_slot());
    } else if (end == GdPilotLogic::ReplayEnd::Launch) {
      if (std::getenv("MLX_G1Y_DEBUG") != nullptr && p.cpu_n < 4) {
        auto rstream = static_cast<hipStream_t>(enc.stream());
        for (int i = 0; i < 4; ++i) {
          auto sl = rocm::allocator().decode_value_slot(i);
          int64_t dv = -12345;
          if (sl.data) {
            (void)hipMemcpy(&dv, sl.data, 8, hipMemcpyDeviceToHost);
            (void)hipStreamSynchronize(rstream);
          }
          fprintf(stderr,
                  "[g1] slot %d host=%lld dev=%lld\n",
                  i,
                  sl.host ? (long long)*sl.host : -1LL,
                  (long long)dv);
        }
      }
      if (enc.decode_capture_replay((int)p.cur_replay_slot())) {
        // Stay armed: the next step of this class replays too (the class-aware arm: with verify on, a verify step's success must not touch the T=1 fields).
        if (vkey) {
          p.arm_replay(eslot);
        } else {
          p.replay_armed = true;
        }
        if (std::getenv("MLX_G1Y_DEBUG") != nullptr && p.cpu_n < 4) {
          // POST-LAUNCH readback: did the recorded H2D nodes deliver this step's host values to the slot VAs the exec baked in?
          auto rstream = static_cast<hipStream_t>(enc.stream());
          (void)hipStreamSynchronize(rstream);
          (void)hipGetLastError();
          for (int i = 0; i < 4; ++i) {
            auto sl = rocm::allocator().decode_value_slot(i);
            int64_t dv = -12345;
            if (sl.data) {
              (void)hipMemcpy(&dv, sl.data, 8, hipMemcpyDeviceToHost);
            }
            fprintf(stderr,
                    "[g1] POST slot %d host=%lld dev=%lld\n",
                    i, sl.host ? (long long)*sl.host : -1LL, (long long)dv);
          }
        }
        if (p.cpu_n % 256 == 0) {
          p.log(
              "[g1] replay cpu/step mean=%.2f max=%.2f ms (n=%ld)",
              p.cpu_total_ms / (double)p.cpu_n,
              p.cpu_max_ms,
              p.cpu_n);
        }
      } else {
        p.log(
            "graph decode: replay launch failed (ops=%ld); re-arming",
            ops);
        class_cool();
      }
    } else {
      // ReplayEnd::Discard: diverged or big — do NOT launch the cached exec (see GdPilotLogic::ReplayEnd in graph_decode_pilot_logic.h for the full argument: its node sequence is the capture step's, not this step's, so a launch would re-run a stale sequence — on divergence, its suffix nodes re-write the same persistent state buffers (KV rows, hidden state, identical arena VAs) after the eager suffix, which itself ran on the suppressed prefix's stale arena intermediates; on a big step, the step's real outputs would never be computed). Discard: this step's token is lost, the state is not clobbered by a stale-sequence launch, and the re-arm makes the next small step a fresh capture (a new reference) that overwrites the exec.
      p.log(
          "graph decode: replay step discarded (ops=%ld, big=%d, "
          "div=%d); token lost, re-capturing",
          ops,
          (int)big,
          (int)p.step_diverged);
      p.discard_rearm();
    }
    p.step_done();
    enc.set_decode_replay_suppress(false);
    return;
  }
  if (p.active && p.step_kind == GdPilotLogic::Kind::Capture) {
    // This step was captured: end the capture, refresh (ExecUpdate) or re-instantiate the slot's exec, and launch it (the only real execution of this step's kernels).
    bool ok = enc.decode_capture_end_record((int)eslot);
    if (!ok) {
      p.log(
          "graph decode: capture end_record failed (ops=%ld); staying eager",
          ops);
      class_cool();
      return;
    }
    p.log(
        "graph decode: step captured+launched (ops=%ld, slot=%ld, active)",
        ops,
        eslot);
    if (big) {
      // A large step was captured (a prefill slipped in): the launch is correct for this step, but the exec is the wrong shape for decode.
      p.log("graph decode: large step captured (ops=%ld); re-arming", ops);
      gd_tear_down(p);
      if (vkey) {
        p.cool_down();
      } else {
        p.arming = GraphDecodePilot::Arming::PrefillSeen;
        p.small_streak = 0;
        p.prev_small_ops = -1;
      }
      p.next_capture = false;
      return;
    }
    if (p.capture_end(ops) == GdPilotLogic::CaptureEnd::MicroLaunch) {
      // A micro step started as a capture candidate: launch its recorded (1-op) graph — that is exactly this step — and keep the capture armed: the next real step re-captures.
      p.log("graph decode: micro step (ops=%ld); launched, re-capturing next", ops);
      (void)enc.decode_capture_replay((int)eslot);
      p.step_done();
      return;
    }
    if (p.capture_end(ops) == GdPilotLogic::CaptureEnd::Cooldown) {
      p.log(
          "graph decode: shape mismatch (ops=%ld ref=%ld); cooling down",
          ops,
          vkey ? p.verify_keys[p.step_batch].capture_ref_ops
              : p.capture_ref_ops);
      class_cool();
      p.step_done();
      return;
    }
    if (rocm::allocator().decode_arena_overflowed()) {
      // Some allocations escaped the arena: this token's launch is still correct, but re-capture the next step with a bigger arena. The reallocation is DEFERRED: the just-launched graph still references the old base.
      if (p.arena_cap < 8ULL * 1024 * 1024 * 1024) {
        p.log(
            "graph decode: arena overflowed (cap=%zu MB); doubling and "
            "re-capturing",
            p.arena_cap >> 20);
        p.arena_cap <<= 1;
        p.arena_realloc = true;
      } else {
        p.log("graph decode: arena overflowed at cap; cooling down");
        class_cool();
      }
      if (vkey) {
        p.rearm_capture();
      } else {
        p.next_capture = true;
        p.replay_armed = false;
      }
      return;
    }
    // Arm the exec cache: from the next step of this class on, replay this
    // exec (hipGraphLaunch) instead of re-capturing. The exec lives in the
    // slot end_record just wrote (the step class' exec slot).
    p.arm_replay(eslot);
    for (int i = 0; i < 4; ++i) {
      p.capture_slot_data[i] = rocm::allocator().decode_value_slot(i).data;
    }
    p.capture_slot_data[4] = rocm::allocator().decode_zero_slot().data;
    if (vkey) {
      p.verify_keys[p.step_batch].ref_names = std::move(p.capture_names);
    } else {
      p.ref_names = std::move(p.capture_names);
    }
    p.log(
        "graph decode: exec cache armed (ops=%ld, slot=%ld, %zu ref names)",
        ops,
        p.cur_replay_slot(),
        vkey ? p.verify_keys[p.step_batch].ref_names.size()
            : p.ref_names.size());
    p.step_done();
    return;
  }
  // Eager step: advance the arming state machine (the logic lives in the unit-tested GdPilotLogic base: the candidate update, the big reset, the micro no-op, the two-consecutive-small-steps arming).
  if (p.eager_end(ops)) {
    p.log(
        "graph decode: armed (small steps %ld/%ld ops); capturing next",
        vkey ? p.verify_keys[p.step_batch].prev_small_ops
            : p.prev_small_ops,
        ops);
    // GD-idx (t1099 R3): pre-activate the staging mode BEFORE the next
    // step's token Load: that load is evaluated before the step's first
    // op (i.e. before gd_begin_capture), so only a mode that is already
    // set routes it through the persistent idx slot. The pre-window H2D
    // lands eagerly, the gather (in-window) reads the slot via the arm,
    // and no per-step idx buffer is allocated whose VA the capture would
    // bake (the R2 value-staging gap). The slot's lazy hip* calls happen
    // here, outside the capture window (a hip* during a capture
    // invalidates it on ROCm 10.1). The materialization also covers the
    // fallback where the next step's first op is not the embedding
    // gather. If the next step turns out to be big/micro (Eager kind),
    // gd_on_op retracts the mode (it is reset there).
    rocm::set_graph_decode_mode(true);
    rocm::set_gd_idx_persistent(true);
    {
      auto iss = rocm::allocator().decode_idx_slot();
      // GD-idx (R4-fix v2): the per-gather indirect-idx pointer pairs too —
      // the gather ops of every later step stream the current per-step idx
      // buffer's VA through them, and the capture's H2D nodes bake the
      // slot VAs; both need the pairs outside any capture window.
      rocm::allocator().decode_idx_ptrs_materialize();
      fprintf(stderr, "[gdidx] arm: mode set; slot dev=%p host=%p\n",
              iss.data, iss.host);
    }
  }
  if (sl_class(p.step_batch) && p.step_kind == GdPilotLogic::Kind::Eager) {
    rocm::allocator().sl_trace_end();
  }
  p.step_done();
}

// A decode step's first op is an embedding-lookup Gather, but a micro-step's first op is also a Gather, while its first input is 1-D (the lm-head weights) — matching on the first op NAME alone mis-arms a replay on the micro-step: the 2-op step then launches the 1,740-op exec at step end, the suppressed first op's output is never written, and the step's token comes out NaN (observed: "replay diverged at op 1 (Squeeze)" on the micro-step, the next token l0=nan). Require the 2-D first input so only real decode (and 1-token prefill) steps replay; any other step runs eager without disturbing arming.
bool gd_step_is_embedding_lookup(const array& arr) {
  const auto& ins = arr.inputs();
  return ins.size() > 0 && ins[0].ndim() == 2;
}

// Each op of a step (non-Synchronize evals on the default stream). The
// first op of a step starts the capture (or the replay, where the step's
// per-op launches are suppressed and the cached exec is launched at step end); every op of a replay step is validated against the captured op-name sequence (a KVCache resize inserts extra ops). next_capture stays true for the whole step (it is only cleared at step end / on a begin failure), so guard on step_ops: re-beginning per op would discard the partial capture on every op (decode_capture_begin's defensive end+discard) and the recorded step would end up 0 nodes.
void gd_on_op(GraphDecodePilot& p, const array& arr, Stream s) {
  const std::string name = arr.primitive().name();
  // G1OP (DEFAULT OFF): per-op sequence dump for the decode pilot. Tags the
  // step sequence, the op index, the step kind (E/C/R) and the op name so a
  // capture step and a diverged replay step can be diffed to find the op
  // that appears in one but not the other.
  if (std::getenv("MLX_G1_OPDUMP") != nullptr) {
    const char* kind = p.step_kind == GdPilotLogic::Kind::Capture ? "C"
                        : p.step_kind == GdPilotLogic::Kind::Replay ? "R" : "E";
    auto shp = arr.shape();
    char sbuf[128];
    int off = snprintf(sbuf, sizeof(sbuf), "");
    for (size_t d = 0; d < shp.size() && off < 100; ++d)
      off += snprintf(sbuf + off, sizeof(sbuf) - off, "%s%ld",
                     d ? "x" : "", (long)shp[d]);
    fprintf(stderr, "[g1o] seq %ld %s op %ld %s [%s]\n",
            (long)p.step_seq, kind, (long)p.step_ops, name.c_str(), sbuf);
  }
  if (p.step_ops == 0) {
    // Choose the step kind (the logic lives in the unit-tested GdPilotLogic base: the per-class arming, the replay arm with the embedding-lookup gate, the capture candidate match) and start the per-op tracking. Re-beginning per op would discard the partial capture on every op (decode_capture_begin's defensive end+discard) and the recorded step would end up 0 nodes.
    p.first_op(name, gd_step_batch(arr),
               gd_step_is_embedding_lookup(arr));
    if (p.step_kind == GdPilotLogic::Kind::Eager && rocm::graph_decode_mode()
        && !p.active) {
      // GD-idx (t1099 R3): big/micro step after an arming: retract the
      // arm-time mode pre-activation (it was only meant for the next
      // capture's token load, which this step is not).
      rocm::set_graph_decode_mode(false);
      rocm::set_gd_idx_persistent(false);
    }
    if (sl_class(p.step_batch)) {
      // STATIC LAYOUT: eager steps trace the pass's malloc/free sequence;
      // the capture step computes the liveness layout from the last eager
      // step's trace (and grows the arena base if the peak needs it); the
      // replay step re-arms the same slots (no exec refresh: fixed VAs).
      auto& al = rocm::allocator();
      if (p.step_kind == GdPilotLogic::Kind::Eager) {
        al.sl_trace_begin();
      } else if (p.step_kind == GdPilotLogic::Kind::Capture) {
        if (!al.sl_layout_compute()) {
          p.log("static layout: no usable trace; staying eager");
          p.step_kind = GdPilotLogic::Kind::Eager;
          al.sl_trace_begin();
          if (p.step_batch > 0 && p.verify) {
            p.cool_down();
          } else {
            p.arming = GdPilotLogic::Arming::Cooldown;
            p.next_capture = false;
          }
        } else if (al.sl_peak() > al.decode_arena_capacity()) {
          p.arena_cap = al.sl_peak() + (al.sl_peak() >> 2);
          p.arena_realloc = true;
          p.log("static layout: arena grow %zu MB -> %zu MB",
                al.decode_arena_capacity() >> 20, p.arena_cap >> 20);
        }
      }
    }
    if (p.step_kind == GdPilotLogic::Kind::Replay) {
      gd_begin_replay(p, s);
    } else if (p.step_kind == GdPilotLogic::Kind::Capture) {
      gd_begin_capture(p, s);
    }
  } else if (p.op(name)) {
    // The first divergence (strict name sequence vs the captured reference; a KVCache resize inserts extra ops): run the rest of the step eagerly. The diverged op is the previous one (op() already counted it); the step-end discards the stale exec instead of launching it.
    const long at = p.step_ops - 1;
    const auto& rn = p.cur_ref_names();
    if (at < (long)rn.size())
      p.log(
          "graph decode: replay diverged at op %ld (replay=%s, "
          "captured=%s)",
          at,
          name.c_str(),
          rn[at].c_str());
    else
      p.log(
          "graph decode: replay diverged at op %ld (%s, past the "
          "captured %zu ops)",
          at,
          name.c_str(),
          rn.size());
    rocm::get_command_encoder(s).set_decode_replay_suppress(false);
  }
  if (p.step_kind == GdPilotLogic::Kind::Capture) {
    p.capture_names.push_back(name);
  }
}

void graph_decode_pilot(array& arr) {
  if (!gd_env_enabled()) {
    return;
  }
  auto s = arr.primitive().stream();
  if (!gd_is_default_stream(s)) {
    return;
  }
  auto& p = pilot();
  std::lock_guard<std::mutex> lock(p.mu);
  const bool sync = std::strcmp(arr.primitive().name(), "Synchronize") == 0;
  if (sync) {
    gd_step_end(p, s, p.step_ops);
    p.step_ops = 0;
  } else {
    gd_on_op(p, arr, s);
  }
}

} // namespace

void init() {
  // Initialize the SELECTED default GPU's primary context — not device 0. On a multi-GPU host, creating a context/queue on the other GPU (the APU) too is what differs from HIP_VISIBLE_DEVICES, and that cross-device queue coexistence is what wedges the discrete GPU's command queue over a TB5 link. Touch only the chosen device so the runtime behaves as if it were the only one.
  auto d = mlx::core::default_device();
  if (d.type == mlx::core::Device::gpu) {
    (void)hipSetDevice(d.index);
  }
  (void)hipFree(nullptr);}

void new_stream(Stream s) {
  // Bind the stream's device FIRST (creates/selects its Device + context), then warm the event pool on that device — creating the HipEvent before binding would put it (and its queue interaction) on whatever device is current.
  rocm::get_command_encoder(s);
  rocm::HipEvent(hipEventDefault);
}

void new_thread_unsafe_stream(Stream s) {
  rocm::get_command_encoder(s);
  rocm::HipEvent(hipEventDefault);
}

// Ops whose kernels corrupt when batched into a multi-node HIP graph with neighbors (a ROCm CLR kernarg-pool interaction; found by per-op force-execute bisection). Isolate them: flush the graph before AND after so they run alone.
static bool is_graph_split_op(const char* name) {
  static const bool no_split = std::getenv("MLX_NO_CONCAT_SPLIT") != nullptr;
  // Decode-mode keeps the whole forward in one graph, so Concatenate must be a graph node (validated bit-identical via ExecUpdate), never a split point.
  if (no_split || rocm::graph_decode_mode())
    return false;
  return std::strcmp(name, "Concatenate") == 0;
}

void eval(array& arr) {
  graph_decode_pilot(arr);
  auto outputs = arr.outputs();
  auto& encoder = rocm::get_command_encoder(arr.primitive().stream());
  const bool split =
      rocm::use_hip_graphs() && is_graph_split_op(arr.primitive().name());
  if (split) {
    encoder.commit(); // flush ops accumulated before this one
  }
  // Bind the stream's device before eval_gpu so output buffers allocate on the same device the kernels run on. Otherwise (multi-GPU) outputs land on whatever device is current (often device 0) while kernels run on the stream's device, stranding the model on the wrong GPU.
  encoder.device().make_current();
  if (rocm::use_hip_graphs()) {
    rocm::set_current_prim(arr.primitive().name());
  }
  // G1 trace: print the op name BEFORE eval_gpu so the throwing op is named.
  if (g1_trace_on() && rocm::g_decode_capturing.load(std::memory_order_relaxed)) {
    // 843 v5-diag: capture status + last-error at pre-op (bisect the
    // op6-901 invalidation: where between op5-clean and the repack 901).
    hipStreamCaptureStatus v5st = hipStreamCaptureStatusNone;
    (void)hipStreamIsCapturing(static_cast<hipStream_t>(encoder.stream()),
                               &v5st);
    fprintf(stderr,
            "[g1t] pre op %ld %s stream=%p st=%d le=%d\n",
            rocm::g1_trace_n + 1,
            arr.primitive().name(),
            static_cast<void*>(encoder.stream()),
            (int)v5st, (int)hipGetLastError());
  }
  {
    std::vector<array> inputs;
    if (arr.is_tracer()) {
      inputs = arr.inputs();
    }
    arr.primitive().eval_gpu(arr.inputs(), outputs);
  }

  // G1 first-error: after each op, probe the stream's last error. An unchecked failed hip call inside eval_gpu (or a cross-thread free on the capture stream) sets the last error without being checked; this names the op that contains the first failure. (Per-thread error state: a worker-thread error is named by the direct check at the free site.)
  if (rocm::g_decode_capturing.load(std::memory_order_relaxed)) {
    hipError_t le = hipGetLastError();
    rocm::g1_check_hip("in-op (after eval_gpu)", le);
    if (true) {
      auto dataptr = [](const allocator::Buffer& b) -> void* {
        if (!b.ptr()) {
          return nullptr;
        }
        auto* rb =
            static_cast<rocm::RocmBuffer*>(const_cast<void*>(b.ptr()));
        return rb->data;
      };
      for (auto& o : outputs) {
        void* dp = dataptr(o.buffer());
        fprintf(stderr, "[g1t]   out %p sz=%zu %s\n",
                dp, o.data_size(),
                dp && rocm::allocator().in_decode_arena(dp) ? "ARENA" : "");
      }
      for (auto& i : arr.inputs()) {
        void* dp = dataptr(i.buffer());
        fprintf(stderr, "[g1t]   in  %p sz=%zu %s\n",
                dp, i.data_size(),
                dp && rocm::allocator().in_decode_arena(dp) ? "ARENA" : "");
      }
    }
  }

  // G1 trace: while capturing, watch the capture status per op. Optionally
  // end the capture early at MLX_G1_TRACE_OPS to count recorded nodes.
  if (g1_trace_on() && rocm::g_decode_capturing.load(std::memory_order_relaxed)) {
    rocm::g1_trace_n++;
    if (rocm::g1_trace_n <= 500 || rocm::g1_trace_n % 100 == 0) {
      hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
      hipError_t ic = hipStreamIsCapturing(
          static_cast<hipStream_t>(encoder.stream()), &st);
      rocm::g1_check_hip("hipStreamIsCapturing (per-op trace)", ic);
      fprintf(stderr,
              "[g1t] op %ld %s stream=%p status=%d\n",
              rocm::g1_trace_n,
              arr.primitive().name(),
              static_cast<void*>(encoder.stream()),
              static_cast<int>(st));
    }
    const long lim = g1_trace_ops_limit();
    if (lim > 0 && rocm::g1_trace_n >= lim) {
      hipGraph_t g = nullptr;
      hipError_t ee = hipStreamEndCapture(
          static_cast<hipStream_t>(encoder.stream()), &g);
      rocm::g1_check_hip("hipStreamEndCapture (early-end trace)", ee);
      size_t nn = 0;
      if (ee == hipSuccess && g) {
        hipError_t gn = hipGraphGetNodes(g, nullptr, &nn);
        rocm::g1_check_hip("hipGraphGetNodes (early-end trace)", gn);
      }
      fprintf(stderr,
              "[g1t] early-end at op %ld: end=%s nodes=%zu\n",
              rocm::g1_trace_n,
              hipGetErrorString(ee),
              nn);
      if (g) {
        (void)hipGraphDestroy(g);
      }
      rocm::g_decode_capturing.store(false, std::memory_order_relaxed);
      (void)hipGetLastError();
    }
  }

  for (auto& in : arr.inputs()) {
    if (in.data_shared_ptr() != arr.data_shared_ptr()) {
      encoder.add_temporary(in);
    }
  }
  for (auto& s : arr.siblings()) {
    encoder.add_temporary(s);
  }

  if (rocm::use_hip_graphs()) {
    auto& stream = arr.primitive().stream();
    if (split || encoder.needs_commit()) {
      scheduler::notify_new_task(stream);
      encoder.add_completed_handler(
          [stream]() { scheduler::notify_task_completion(stream); });
      encoder.commit();
    }
  } else {
    encoder.maybe_commit();
  }
}

void finalize(Stream s) {
  rocm::get_command_encoder(s).commit();
}

void synchronize(Stream s) {
  rocm::get_command_encoder(s).synchronize();
}

void clear_streams() {
  rocm::clear_all_encoders();
}

} // namespace mlx::core::gpu

// --- GPU memcpy for direct KV cache writes ---
extern "C" void mlx_gpu_memcpy_async(void* dst, const void* src, size_t bytes) {
  // Use the SELECTED default device's stream, not Device::gpu (which is the device TYPE = gpu index 0). On a multi-GPU box, --device 1 would otherwise memcpy KV data on device 0's stream while the data lives on device 1.
  auto& enc = mlx::core::rocm::get_command_encoder(
      mlx::core::default_stream(mlx::core::default_device()));
  enc.launch_kernel([=](hipStream_t stream) {
    hipError_t mc =
        hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, stream);
    mlx::core::rocm::g1_check_hip("hipMemcpyAsync D2D (mlx_gpu_memcpy_async)", mc);
    (void)mc;
  });
}

// --- Arena + Graph wrappers (called from engine code without HIP headers) ---
namespace mlx::core {

void gpu_set_graph_decode_mode(bool v) {
  rocm::set_graph_decode_mode(v);
}

} // namespace mlx::core
