// Copyright © 2025 Apple Inc.

#include "mlx/backend/rocm/allocator.h"
#include "mlx/backend/rocm/device.h"
#include "mlx/backend/rocm/event.h"
#include "mlx/event.h"
#include "mlx/scheduler.h"

#include <map>
#include <mutex>
#include <chrono>
#include <ctime>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <immintrin.h>

#include <hip/hip_runtime.h>

namespace mlx::core {

namespace rocm {

// Defined in device.cpp. True during a full decode-step stream capture.
// (the round-4 instrument: the [evwait] lines print the capture state)
extern std::atomic<bool> g_decode_capturing;

///////////////////////////////////////////////////////////////////////////////
// HipEvent implementations
///////////////////////////////////////////////////////////////////////////////

namespace {

// Manage cached hipEvent_t objects. Keyed by (device, flags): a hipEvent is
// bound to the device current when it was created, and recording it on another
// device's stream is invalid (hangs the queue on a multi-GPU host). So pool and
// hand back events per device, creating new ones on the CURRENT device.
struct HipEventPool {
  static HipEventHandle create(int flags) {
    int dev = 0;
    (void)hipGetDevice(&dev);
    auto& cache = cache_for(dev, flags);
    if (cache.empty()) {
      return HipEventHandle(flags); // created on the current device
    } else {
      HipEventHandle ret = std::move(cache.back());
      cache.pop_back();
      return ret;
    }
  }

  static void release(HipEventHandle event) {
    cache_for(event.device, event.flags).push_back(std::move(event));
  }

  static std::vector<HipEventHandle>& cache_for(int device, int flags) {
    static std::map<std::pair<int, int>, std::vector<HipEventHandle>> cache;
    return cache[{device, flags}];
  }
};

} // namespace

HipEventHandle::HipEventHandle(int flags) : flags(flags) {
  CHECK_HIP_ERROR(hipEventCreateWithFlags(&handle_, flags));
  assert(handle_ != nullptr);
  (void)hipGetDevice(&device); // event is bound to the current device
}

HipEvent::HipEvent(int flags) : event_(HipEventPool::create(flags)) {}

HipEvent::~HipEvent() {
  HipEventPool::release(std::move(event_));
}

void HipEvent::wait() {
  // MLX_EVENT_BLOCKING: block (hipEventSynchronize) instead of CPU spin-polling.
  // The device is created with hipDeviceScheduleBlockingSync, so this sleeps the
  // thread rather than busy-waiting. On a bandwidth-bound APU decode the spin
  // poll steals shared-memory-controller bandwidth from the GPU, so blocking can
  // be a net win despite the wakeup latency. Default keeps the legacy spin.
  static const bool blocking = std::getenv("MLX_EVENT_BLOCKING") != nullptr;
  static const bool dbg = std::getenv("MLX_PURE_DEBUG") != nullptr;
  auto dbg_ts = [](const char* tag) {
    auto now = std::chrono::system_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
    auto t = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
    gmtime_r(&t, &tm);
    fprintf(stderr, "%02d:%02d:%02d.%03d %s", tm.tm_hour, tm.tm_min, tm.tm_sec, (int)ms.count(), tag);
  };
  if (dbg) {
    dbg_ts("[evwait] enter (blocking=");
    fprintf(stderr, "%d, g_decode_capturing=%d)\n", (int)blocking,
        (int)g_decode_capturing.load(std::memory_order_relaxed));
  }
  // The (d) fix (the cloudy 17:43Z ruling, the round 5 build): under a full
  // decode-step stream capture the Synchronizer event is recorded on the
  // capturing stream (the hipEventRecord, deferred to graph execution), so
  // hipEventQuery never returns hipSuccess while the capture is open and the
  // legacy spin loops forever (the r4a1 spin site: 1.093B spins in 146 s).
  // The eval's completion under capture is the graph execution (the replay),
  // not this wait - skip it while g_decode_capturing (the worker's inline
  // signal, worker.cpp:52-56, carries the completion accounting under
  // capture; the record eval's B7 line is the gate). The skip applies to the
  // blocking path too (the hipEventSynchronize class would block the same
  // way under an open capture).
  if (g_decode_capturing.load(std::memory_order_relaxed)) {
    if (dbg) {
      dbg_ts("[evwait] skipped (g_decode_capturing=1; the event completes at graph execution, the replay)");
      fprintf(stderr, "\n");
    }
    return;
  }
  if (blocking) {
    (void)hipEventSynchronize(event_);
    return;
  }
  // Spin-wait with hipEventQuery instead of hipEventSynchronize.
  // Use progressive backoff to reduce hipEventQuery call overhead.
  // THE ROUND-4 INSTRUMENT (the C-shape spin-site bracket): the event recorded
  // on a capturing stream is deferred to graph execution, so hipEventQuery
  // never returns hipSuccess while the capture is open - the first spin line
  // + the periodic probe name the spin; the "returned" line is the negative.
  int spins = 0;
  for (; hipEventQuery(event_) != hipSuccess; spins++) {
    // The bounded-spin assertion (the same round 5 build, the regression
    // guard): the normal completion returns in < 2000 spins (the r4a1 class
    // 690-1123); a bound of 100M spins (~13 s at the measured 7.5M/s) fails
    // loudly with a throw instead of spinning to the run timeout.
    if (spins >= 100000000) {
      throw std::runtime_error(
          "[HipEvent::wait] spin bound exceeded (100M spins; the completion "
          "did not arrive; g_decode_capturing=" +
          std::to_string((int)g_decode_capturing.load(std::memory_order_relaxed)) +
          ")");
    }
    if (dbg && spins == 0) {
      dbg_ts("[evwait] spin-start (hipEventQuery != hipSuccess; under an open capture the event never completes, this loop spins)");
      fprintf(stderr, "\n");
    } else if (dbg && spins > 0 && spins % 1000000 == 0) {
      dbg_ts("[evwait] still-spinning spins=");
      fprintf(stderr, "%d\n", spins);
    }
    if (spins < 100) {
      // Tight spin for fast completions
    } else if (spins < 1000) {
      _mm_pause(); // x86 pause hint (reduces power, avoids pipeline stall)
    } else {
      std::this_thread::yield();
    }
  }
  if (dbg) {
    dbg_ts("[evwait] returned after spins=");
    fprintf(stderr, "%d\n", spins);
  }
}

void HipEvent::wait(hipStream_t stream) {
  (void)hipStreamWaitEvent(stream, event_, 0);
}

void HipEvent::record(hipStream_t stream) {
  if (std::getenv("MLX_PURE_DEBUG") != nullptr &&
      g_decode_capturing.load(std::memory_order_relaxed)) {
    std::fprintf(stderr, "[evrec-cap] hipEventRecord under capture\n");
  }
  (void)hipEventRecord(event_, stream);
}

bool HipEvent::completed() const {
  hipError_t e = hipEventQuery(event_);
  if (std::getenv("MLX_PURE_DEBUG") != nullptr &&
      g_decode_capturing.load(std::memory_order_relaxed)) {
    std::fprintf(
        stderr,
        "[evcomp-cap] hipEventQuery rc=%d (%s) under capture\n",
        (int)e,
        hipGetErrorString(e));
  }
  return e == hipSuccess;
}

// Wraps HipEvent with a few features:
// 1. The class can be copied.
// 2. Make wait/record work with CPU streams.
// 3. Add checks for waiting on un-recorded event.
class CopyableHipEvent {
 public:
  CopyableHipEvent()
      : event_(std::make_shared<HipEvent>(
            hipEventDisableTiming)) {}
            // Note: hipEventBlockingSync removed — on iGPU the blocking wait
            // contends with GPU for CPU resources. Polling is cheaper.

  void wait() {
    event_->wait();
  }

  void wait(Stream s) {
    if (s.device == mlx::core::Device::cpu) {
      scheduler::enqueue(s, [*this]() mutable {
        check_recorded();
        event_->wait();
      });
    } else {
      check_recorded();
      auto& encoder = rocm::get_command_encoder(s);
      encoder.commit();
      event_->wait(encoder.stream());
    }
  }

  void record(Stream s) {
    if (s.device == mlx::core::Device::cpu) {
      throw std::runtime_error("HipEvent can not wait on CPU stream.");
    } else {
      auto& encoder = rocm::get_command_encoder(s);
      encoder.commit();
      event_->record(encoder.stream());
      recorded_ = true;
    }
  }

  bool is_signaled() const {
    return recorded_ && event_->completed();
  }

 private:
  void check_recorded() const {
    if (!recorded_) {
      throw std::runtime_error(
          "Should not wait on a HipEvent before recording.");
    }
  }

  std::shared_ptr<HipEvent> event_;
  bool recorded_{false};
};

///////////////////////////////////////////////////////////////////////////////
// AtomicEvent implementations
///////////////////////////////////////////////////////////////////////////////

namespace {

void signal_atomic_callback(void* data) {
  auto* pair = static_cast<std::pair<std::atomic<uint64_t>*, uint64_t>*>(data);
  pair->first->store(pair->second);
  delete pair;
}

// Pool of 8-byte SIGNAL-MEMORY counters for AtomicEvent. The counter is used two
// ways: the GPU waits on it via hipStreamWaitValue64 (cross-stream Fence) and
// signals it via hipStreamWriteValue64, AND the CPU polls it (host wait()). HIP
// REQUIRES the pointer passed to hipStreamWaitValue64/WriteValue64 to be
// allocated with the hipMallocSignalMemory flag — plain hipHostMalloc memory is
// accepted by the call (returns success) but the GPU-side wait never observes the
// value, so on a discrete GPU the stream spins forever (busy 100%, mem-ctrl 0%).
// Signal memory is host-accessible, so the CPU poll works too. Recycle the blocks
// (hipFree blocks on a discrete GPU); intentionally leaked at process exit.
struct PinnedCounterPool {
  std::mutex m;
  std::vector<void*> free_list;

  void* acquire() {
    {
      std::lock_guard<std::mutex> lk(m);
      if (!free_list.empty()) {
        void* p = free_list.back();
        free_list.pop_back();
        return p;
      }
    }
    void* p = nullptr;
    CHECK_HIP_ERROR(hipHostMalloc(
        &p, sizeof(std::atomic<uint64_t>),
        hipHostMallocMapped | hipHostMallocCoherent));
    return p;
  }

  void release(void* p) {
    std::lock_guard<std::mutex> lk(m);
    free_list.push_back(p);
  }
};

PinnedCounterPool& counter_pool() {
  static PinnedCounterPool* pool = new PinnedCounterPool;
  return *pool;
}

} // namespace

AtomicEvent::AtomicEvent() {
  // Completion counter in pinned, device-mapped host memory: the GPU signals it
  // (hipStreamWriteValue64) and the CPU polls it (wait()). On a discrete GPU over
  // a non-coherent link (TB5 eGPU) device memory is NOT CPU-visible, so the
  // counter must live in host memory or the host poll spins forever. Drawn from a
  // recycling pool — see PinnedCounterPool (hipHostFree blocks on a discrete GPU).
  void* p = counter_pool().acquire();
  atomic_ = static_cast<std::atomic<uint64_t>*>(p);
  atomic_->store(0, std::memory_order_release);
  mem_ = std::shared_ptr<void>(p, [](void* q) { counter_pool().release(q); });
}

void AtomicEvent::wait(uint64_t value) {
  auto* ac = atomic();
  static const bool blocking = std::getenv("MLX_EVENT_BLOCKING") != nullptr;
  while (ac->load(std::memory_order_acquire) < value) {
    if (blocking) {
      // Sleep briefly instead of hot-yielding so the host poll of this pinned
      // counter doesn't contend with the GPU on the APU memory controller.
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    } else {
      std::this_thread::yield();
    }
  }
}

void AtomicEvent::wait(hipStream_t stream, uint64_t value) {
  // Do NOT use hipStreamWaitValue64 on the host counter: it requires
  // hipMallocSignalMemory and silently never observes a plain pinned-host value,
  // wedging the queue. The counter is signaled by a host callback when the
  // producer stream reaches the signal point, so block the host here until the
  // value lands; subsequent work on this stream is correctly ordered after it.
  wait(value);
}

void AtomicEvent::wait(Stream s, uint64_t value) {
  if (s.device == mlx::core::Device::cpu) {
    scheduler::enqueue(s, [*this, value]() mutable { wait(value); });
  } else {
    auto& encoder = get_command_encoder(s);
    encoder.commit();
    wait(encoder.stream(), value);
    // Keep the buffer alive until the wait is finished
    encoder.add_completed_handler([buf = mem_]() {});
  }
}

void AtomicEvent::signal(uint64_t value) {
  atomic()->store(value, std::memory_order_release);
}

void AtomicEvent::signal(hipStream_t stream, uint64_t value) {
  // Signal the host-resident counter from the stream via a host callback that
  // fires when the stream reaches this point. We do NOT use hipStreamWriteValue64
  // here: it REQUIRES a hipMallocSignalMemory pointer, but returns success on a
  // plain pinned-host counter while never actually landing the write — so the
  // host poll (wait()) spins forever and the discrete-GPU queue wedges (busy
  // 100%, mem-ctrl 0%). The host callback always delivers the value correctly.
  auto* data = new std::pair<std::atomic<uint64_t>*, uint64_t>(atomic(), value);
  CHECK_HIP_ERROR(hipLaunchHostFunc(stream, signal_atomic_callback, data));
}

void AtomicEvent::signal(Stream s, uint64_t value) {
  if (s.device == mlx::core::Device::cpu) {
    scheduler::enqueue(s, [*this, value]() mutable { signal(value); });
  } else {
    auto& encoder = get_command_encoder(s);
    encoder.commit();
    signal(encoder.stream(), value);
    // Keep the buffer alive until it's signaled
    encoder.add_completed_handler([buf = mem_]() {});
  }
}

bool AtomicEvent::is_signaled(uint64_t value) const {
  return atomic()->load() >= value;
}

uint64_t AtomicEvent::value() const {
  return atomic()->load();
}

} // namespace rocm

///////////////////////////////////////////////////////////////////////////////
// Event implementations
///////////////////////////////////////////////////////////////////////////////

namespace {

struct EventImpl {
  std::unique_ptr<rocm::CopyableHipEvent> hip;
  std::unique_ptr<rocm::AtomicEvent> atomic;
  // Error slot for the upstream Event::set_error/check_error path.
  std::atomic<Error*> error{nullptr};
  // Set when the event is "signaled" purely on the host because it was created
  // during HIP graph capture: recording a real completion event onto the
  // captured stream would bake it into the graph (never fires under capture),
  // so we skip the device record and treat the event as already satisfied. The
  // recorded compute kernels still execute on replay; completion is handled by
  // an explicit stream sync after hipGraphLaunch.
  bool host_signaled{false};

  bool is_created() const {
    return hip || atomic;
  }

  void ensure_created(Stream s, uint64_t signal_value) {
    if (is_created()) {
      return;
    }
    if (s.device == mlx::core::Device::cpu || signal_value > 1) {
      atomic = std::make_unique<rocm::AtomicEvent>();
    } else {
      // Bind the stream's device current before creating the hipEvent — it is
      // bound to whatever device is current at creation, and recording it on a
      // different device's stream hangs the queue on a multi-GPU host.
      (void)rocm::get_command_encoder(s);
      hip = std::make_unique<rocm::CopyableHipEvent>();
    }
  }
};

} // namespace

Event::Event(Stream s) : stream_(s) {
  event_ = std::shared_ptr<void>(
      new EventImpl(), [](void* ptr) { delete static_cast<EventImpl*>(ptr); });
}

void Event::wait() {
  auto* event = static_cast<EventImpl*>(event_.get());
  // Capture-created event: nothing to wait for on the host (see EventImpl).
  if (event->host_signaled) {
    return;
  }
  assert(event->is_created());
  if (event->hip) {
    assert(value() == 1);
    event->hip->wait();
  } else {
    event->atomic->wait(value());
  }
}

void Event::wait(Stream s) {
  auto* event = static_cast<EventImpl*>(event_.get());
  if (event->host_signaled) {
    return;
  }
  assert(event->is_created());
  if (event->hip) {
    assert(value() == 1);
    event->hip->wait(s);
  } else {
    event->atomic->wait(s, value());
  }
}

void Event::signal(Stream s) {
  auto* event = static_cast<EventImpl*>(event_.get());
  event->ensure_created(s, value());
  if (event->hip) {
    assert(value() == 1);
    event->hip->record(s);
  } else {
    event->atomic->signal(s, value());
  }
}

bool Event::is_signaled() const {
  auto* event = static_cast<EventImpl*>(event_.get());
  if (event->host_signaled) {
    return true;
  }
  if (!event->is_created()) {
    return false;
  }
  // The (e) fix (the r5a5 taint): the event recorded on the capturing stream
  // can never complete while the capture is open - the hipEventQuery returns
  // 907 (the hipErrorCapturedEvent class: 'operation not permitted on an
  // event which was last recorded in a capturing stream') and poisons the
  // capture (the EndCapture 901, the hipErrorStreamCaptureInvalidated class).
  // The taint source: the array::is_available() check (array.cpp:137) runs
  // BEFORE the wait (the (d) fix's skip is in the wait, too late). Under
  // g_decode_capturing the work is recorded, not executed - report
  // not-signaled (the wait's skip is the completion path, the graph
  // execution does the work on the replay).
  if (rocm::g_decode_capturing.load(std::memory_order_relaxed)) {
    return false;
  }
  if (event->hip) {
    assert(value() == 1);
    return event->hip->is_signaled();
  } else {
    return event->atomic->is_signaled(value());
  }
}

std::atomic<Error*>& Event::error() {
  return static_cast<EventImpl*>(event_.get())->error;
}

} // namespace mlx::core
