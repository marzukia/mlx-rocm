// Copyright © 2025 Apple Inc.
//
// ROCm allocator — mirrors mlx/backend/cuda/allocator.h exactly.
// Device free/alloc: BufferCache recycle, hipMallocAsync / hipFreeAsync
// (or hipMalloc / hipFree when no stream/pool). Only ROCm-specific extras
// are host_shadow (discrete GPU CPU access) and optional decode arena /
// graph deferred free.

#pragma once

#include "mlx/allocator.h"
#include "mlx/backend/common/buffer_cache.h"

#include <deque>
#include <unordered_map>
#include <mutex>
#include <unordered_set>
#include <utility>
#include <vector>

namespace mlx::core::rocm {

using allocator::Buffer;

// Matches CudaBuffer + fields required for discrete-GPU host access and
// stream-ordered free (CUDA uses move_to_unified_memory instead of shadow).
// Field order is ABI-stable for brace-init sites outside this file
// (e.g. gemms/naive_gemm.hip): data, size, is_managed, device, ...
struct RocmBuffer {
  void* data;
  size_t size;
  bool is_managed;
  int device; // -1 for unified / non-pool
  void* host_shadow;
  bool host_dirty;
  void* alloc_stream; // stream used for hipMallocAsync / hipFreeAsync
  // True when `data` is CPU-visible without a copy: a pinned host
  // (hipHostMalloc) allocation, or a decode-arena wrapper whose arena base
  // is host memory. Set at allocation. In-capture, raw_ptr() returns `data`
  // directly for host-backed buffers (a blocking legacy-stream D2H 906s).
  bool host_backed;
  // B97-HBMFIX: set when `data` came from the synchronous hipMalloc
  // fallback (async pool failed to extend); free must use hipFree,
  // not hipFreeAsync (pool-memory-only).
  bool sync_alloc;
  // STATIC LAYOUT: the pass-trace malloc index this buffer belongs to
  // (-1 = not traced). Set at handout (pool + arena paths), read at free.
  int64_t sl_idx{-1};
};

// ---------------------------------------------------------------------------
// SmallSizePool — identical to CUDA (8-byte scalar freelist only).
// ---------------------------------------------------------------------------

class SmallSizePool {
 private:
  union Block {
    Block* next;
    RocmBuffer buf;
    // RocmBuffer carries an NSDMI (sl_idx); without a user-provided ctor
    // the implicit default ctor is deleted and new Block[N] fails.
    Block() : next(nullptr) {}
  };

  Block* buffer_{nullptr};
  void* data_{nullptr};
  bool data_managed_{true};
  Block* next_free_{nullptr};

 public:
  SmallSizePool();
  ~SmallSizePool();

  SmallSizePool(const SmallSizePool&) = delete;
  SmallSizePool& operator=(const SmallSizePool&) = delete;

  RocmBuffer* malloc();
  void free(RocmBuffer* buf);
  bool in_pool(RocmBuffer* buf);
};

// ---------------------------------------------------------------------------
// DecodeArena — optional bump allocator for HIP-graph decode (not in CUDA).
// Training does not use this; only the graph-decode engine does.
// ---------------------------------------------------------------------------
struct DecodeArena {
  void* base{nullptr};
  size_t capacity{0};
  // True when base is host memory (the hipHostMalloc fallback).
  bool base_host{false};
  size_t offset{0};
  bool active{false};
  // 843 R3b (12-03): true inside the BeginCapture..EndCapture window.
  // In-capture mallocs carve even when untraced (a raw pool hipMalloc
  // in-capture is the 900 class).
  bool capture_active{false};
  // 843 R3b (12-03): retired arena bases. Re-allocation RETIRES the old
  // base (it may hold live carve-outs) instead of freeing it; freed at
  // the next reallocation or process exit (hipFinalize).
  std::vector<std::pair<void*, size_t>> retired;
  bool overflowed{false};
  int device{-1};
  std::deque<RocmBuffer> wrappers;
  size_t next_wrapper{0};
  size_t high_water{0};
  size_t floor_offset{0};
  size_t floor_wrapper{0};
  // Per-exec-slot prefix floors (graph-decode multi-class): each step class
  // (T=1 AR, S=3 verify, S=4 verify, other) owns a DISJOINT prefix region
  // of the shared arena. A step resets to its own key's floor (the prefix
  // start), so its re-allocations reclaim only its own prefix and never
  // touch another class' live prefix (a shared single-floor reset would
  // let the second class' prefix reallocate over the first class' live
  // buffers, whose VAs the first class' exec baked in). A first capture for
  // an unfrozen key starts above everything live (the shared slot region +
  // the other keys' prefixes) so the regions are disjoint by construction.
  static constexpr int kNumKeys = 4;
  size_t key_floor[kNumKeys]{0, 0, 0, 0};
  size_t key_floor_wrapper[kNumKeys]{0, 0, 0, 0};
  bool key_floor_frozen[kNumKeys]{false, false, false, false};
  int current_key{-1};  // the class whose step is allocating (the cross-key boundary guard)
  bool slots_allocated{false};  // the shared slot region (6 wrappers: value 0-3 + zero + token) has been allocated in this base's history

  // STATIC LAYOUT (B-substrate in-pass reclaim, ruling bjZGS08rUHEB):
  // MLX_ROCM_STATIC_LAYOUT=1. Eager steps of the prefill classes trace the
  // pass's malloc/free sequence (Trace); the capture step interval-allocates
  // it into fixed arena slots and capture/replay force the Nth malloc to
  // slot N (Layout) - residency = max liveness, no address drift, no exec
  // refresh. A slot miss (malloc-order divergence) sets overflowed -> the
  // pilot's cooldown + re-trace fail-safe.
  enum class LayoutMode { Off, Trace, Layout };
  LayoutMode layout_mode{LayoutMode::Off};
  bool trace_open{false};
  std::vector<int> t_alloc;    // global event seq per malloc (Trace)
  int t_global_seq{0};         // global event counter (malloc + free)
  std::vector<size_t> t_sizes; // malloc order (Trace)
  std::vector<int> t_free;     // free global-seq per malloc, -1 = alive at pass end (Trace)
  std::vector<size_t> layout_offsets;  // pass malloc index -> arena offset (Layout)
  std::vector<size_t> layout_aligned;  // pass malloc index -> aligned size (Layout)
  size_t layout_prefix{0};    // arena offset where the layout slots start (after the slot region) (Layout)
  size_t layout_slot_base{0}; // next_wrapper value at arm time (the slot-region malloc count) (Layout)
  size_t layout_peak{0};      // computed layout high-water (the arena need)
  bool layout_valid{false};   // an offsets table is ready for the next capture

  bool contains(const void* p) const {
    return base && p >= base && p < static_cast<const char*>(base) + capacity;
  }
};

// ---------------------------------------------------------------------------
// RocmAllocator — same control flow as CudaAllocator.
// ---------------------------------------------------------------------------

class RocmAllocator : public allocator::Allocator {
 public:
  Buffer malloc(size_t size) override;
  Buffer malloc_async(size_t size, int device, void* stream);
  // STATIC LAYOUT: the malloc body; sl_idx = the pass-trace index for
  // this malloc (-1 = not traced; the caller passes the trace result).
  Buffer malloc_impl(size_t size, int device, void* stream, int64_t sl_idx);
  void free(Buffer buffer) override {
    free(buffer, /*force=*/false);
  }
  void free(Buffer buffer, bool force);
  size_t size(Buffer buffer) const override;

  Buffer make_buffer(void* ptr, size_t size) override;
  void release(Buffer buffer) override;

  // Free device storage only (CUDA free_async).
  void free_async(RocmBuffer& buf, void* stream = nullptr);
  // Free device + delete shell (CUDA free_cuda_buffer).
  void free_rocm_buffer(RocmBuffer* buf);

  void ensure_host_shadow(RocmBuffer& buf);
  void flush_host_shadow(RocmBuffer& buf);
  // Flush all host shadows that have been written from the CPU back to VRAM.
  // Called before GPU kernel execution to ensure device buffers are current.
  void flush_all_dirty_shadows();
  void mark_dirty_shadow(RocmBuffer* buf);

  void* decode_arena_base_ptr() const {
    return decode_arena_.base;
  }
  // G1V: ownership-map accessors for fault-VA attribution (diagnostic).
  const std::deque<RocmBuffer>& decode_arena_wrappers() const {
    return decode_arena_.wrappers;
  }
  size_t decode_arena_floor_offset() const {
    return decode_arena_.floor_offset;
  }
  size_t decode_arena_floor_wrapper() const {
    return decode_arena_.floor_wrapper;
  }

    bool in_decode_arena(void* p) const {
    return decode_arena_.contains(p);
  }
  bool decode_arena_begin(size_t capacity, int device, void* stream);
  void decode_arena_capture_set(bool on);  // 843 R3b: capture window flag
  // STATIC LAYOUT (see DecodeArena::LayoutMode).
  int64_t sl_trace_malloc(size_t size);   // record a pass malloc (pool or arena); -1 if not tracing
  void sl_trace_begin();                  // open the trace window for an eager step (resets the buffers)
  void sl_trace_end();                    // close the window (keeps the buffers)
  bool sl_layout_compute();               // Trace -> offsets + peak (host-side first-fit); sets layout_valid
  void sl_layout_arm();                   // Layout mode live: slots start after the slot region
  void sl_layout_release();               // Layout mode off (the next step re-arms or traces)
  void sl_layout_reset();                 // clear offsets (a divergence: re-trace, recompute)
  size_t sl_peak() const {
    return decode_arena_.layout_peak;
  }
  void decode_arena_reset();
  void decode_arena_freeze_floor();
  void decode_arena_reset_to_floor();
  void decode_arena_end();
  // Per-exec-slot (key) prefix floors: see DecodeArena::key_floor. reset_to_floor(key) moves the offset to the key's prefix start (its own prefix is reclaimable; the other keys' live prefixes are not); freeze_floor(key) records the key's prefix start (called after the shared slots have been settled, before the step's prefix allocates); offset_to_high_water starts an unfrozen key's first capture above everything live.
  void decode_arena_reset_to_floor(int key);
  void decode_arena_freeze_floor(int key);
  bool decode_arena_floor_frozen(int key) const;
  void decode_arena_offset_to_high_water();
  // The class whose step is currently allocating (arena_alloc's cross-key boundary guard: a step that grows past the next class' live prefix floor marks the step overflowed — the pilot then grows the arena and re-captures instead of clobbering the other class' prefix).
  void decode_arena_set_current_key(int key);
  // Whether the shared slot region has been allocated (the slot wrappers are a no-op re-use once allocated).
  bool decode_slots_allocated() const {
    return decode_arena_.slots_allocated;
  }
  bool decode_arena_active() const {
    return decode_arena_.active;
  }
  size_t decode_arena_high_water() const {
    return decode_arena_.high_water;
  }
  size_t decode_arena_offset() const {
    return decode_arena_.offset;
  }
  size_t decode_arena_capacity() const {
    return decode_arena_.capacity;
  }
  bool decode_arena_overflowed() const {
    return decode_arena_.overflowed;
  }

  // A persistent per-step value slot for decode exec-cache replay: a small stable arena buffer + a pinned host buffer. The initial capture records an H2D memcpy (host->device) and the kernel reads the device buffer; the CPU re-writes the host value each replay step before the graph launch, so per-step values (the KV write offset, the SDPA K length) reach the replayed graph. host==nullptr when the decode arena is inactive (legacy by-value path).
  struct DecodeValueSlot {
    Buffer buf{nullptr};  // persistent (never freed), valid iff host != nullptr
    int64_t* host{nullptr};  // pinned
    void* data{nullptr};  // device data pointer (buf wraps the RocmBuffer; ptr() is the wrapper, data is the kernel-facing VA)
  };
  DecodeValueSlot decode_value_slot(int index);
  void decode_slots_prewarm();  // 843 R3c: pre-arm slots before BeginCapture
  void decode_arena_reserve_wrappers(size_t n);
  // A persistent 8-byte device buffer holding 0, for the dynamic-copy "missing offset" case in decode mode: a per-step malloc + memset would shift the arena layout (and add a node), breaking the replay step's stable addresses. Zeroed once per arena incarnation.
  DecodeValueSlot decode_zero_slot();
  // K3 (t1082): per-step cursor into the 4 KB value slot 3 (gather out). Each small gather's row is placed at a distinct 256 B aligned offset so rows do not clobber each other in-graph (a decode step has several fast_rows gathers). Returns the row's offset, or the 4 KB capacity if it does not fit (the caller falls back to a stable-arena buffer). Reset with the arena.
  size_t decode_value_slot3_cursor(size_t size);
  // GD-idx (t1099 R3): the per-step token-idx staging slot. A 4 KB device buffer on its OWN hipMalloc (not arena: the token array is evaluated when its python object is created — before the step's first op, when a fresh capture's arena is not yet active) + a 16 B pinned host. Its device VA is stable across steps AND arena incarnations, so the capture can bake it into the embedding gather; the token H2D re-executes before every graph launch (eval-time copy + pre-launch re-delivery, both sourced from the persistent pinned buffer, which the neutralized in-graph node pattern keeps current). The per-step re-allocation of the old per-step pinned path moved the out VA under the baked pointer, so the replayed graph read the capture step's value (the R2 collapse).
  DecodeValueSlot decode_idx_slot();
  // Arm is set by the token staging (Load small path, previous step's tail); consumed by the first single-row fast_rows gather of the step (the embedding). NOT cleared with the arena reset or by any per-capture reset (it must survive to the step's first gather, which comes after both).
  void decode_idx_slot_arm();
  bool decode_idx_slot_take();
  // GD-idx (R4-fix v2): per-gather indirect-idx delivery. The per-step idx
  // buffer (the bench makes a FRESH per-step mx.array; its device VA is
  // never stable and the Load path does not see it in MTP=0 decode) is
  // reached by the gather kernel through an INDIRECTION. Each in-step
  // single-row gather k (the in-step ordinal resets with the arena, so
  // capture and replay steps map identically) owns: an 8 B PINNED host
  // buffer holding the current per-step idx buffer's device VA (the
  // gather op rewrites it IN PLACE every step — no hip call) plus an 8 B
  // persistent device pointer slot. The slot is written by an async H2D
  // (pinned source, no allocation, no blocking copy) which is
  // capture-safe and, when recorded, re-executes at every graph launch
  // re-reading the CURRENT pinned host contents (the persistent
  // re-delivery pattern). The gather kernel dereferences the slot and
  // reads the live per-step idx buffer — neither the token nor its
  // buffer's VA is baked into the recorded kernel, a recorded node only
  // ever reads a STABLE VA, and NO blocking hip* exists on this path (the
  // R4 first-capture crash class is out by construction). Count bounded by
  // the 4-pair array (the K=4 value-slot convention); >4 in-step
  // single-row gathers fall back to the direct per-step idx read. Pairs
  // materialized at arm / prepare (decode_idx_ptrs_materialize, BEFORE the
  // capture window — a hip* during a capture invalidates it on ROCm
  // 10.1) and NEVER freed (each VA is baked into every exec that
  // references it, the same never-free rule as the slot's device buffer).
  void decode_idx_ptrs_materialize();
  void* decode_idx_ptr_slot(int i);
  uint64_t* decode_idx_ptr_host(int i);
  int decode_idx_stage_next();
  bool decode_idx_slot_locked_materialize();  // caller holds mutex_ + outside the capture window
  // True iff p is one of the persistent staging host buffers (value slots 0-3 or the idx slot). Pre-launch re-delivery of a recorded in-graph H2D must skip any other (per-step) source: it is freed at step end, and copying from it is a UAF read of the stale capture-step value.
  bool is_persistent_staging_host(const void* p) const;

  // The per-step token-id slot for the S>1 verify subgraph: a small stable arena buffer + a pinned host buffer (up to 64 x int64 token ids). A verify step’s [1, S] token-id H2D must not be a captured memcpy (kernel pointers are recorded by value — a recorded H2D re-delivers the captured host value, or reads freed staging, on replay). Instead the verify gather’s eval fills the pinned buffer (a CPU side effect each step), H2Ds it to the fixed VA (the node is recorded at capture, neutralized at end_record, re-delivered pre-launch), and the kernel reads the fixed VA.
  DecodeValueSlot decode_token_slot();

  bool train_arena_begin(size_t capacity, int device, void* stream) {
    return decode_arena_begin(capacity, device, stream);
  }
  void train_arena_reset() {
    decode_arena_reset();
  }
  void train_arena_freeze_floor() {
    decode_arena_freeze_floor();
  }
  void train_arena_reset_to_floor() {
    decode_arena_reset_to_floor();
  }
  void train_arena_end() {
    decode_arena_end();
  }
  bool train_arena_active() const {
    return decode_arena_active();
  }
  size_t train_arena_high_water() const {
    return decode_arena_high_water();
  }
  bool train_arena_overflowed() const {
    return decode_arena_overflowed();
  }

  size_t get_active_memory() const;
  size_t get_peak_memory() const;
  void reset_peak_memory();
  size_t get_memory_limit();
  size_t set_memory_limit(size_t limit);
  size_t get_cache_memory() const;
  size_t set_cache_limit(size_t limit);
  void clear_cache();

 private:
  RocmAllocator();
  friend RocmAllocator& allocator();

  RocmBuffer* arena_alloc(size_t size, int64_t sl_idx = -1,
                          bool slot_carve = false);
  // A new arena session (see the implementation note in allocator.cpp); the
  // caller holds mutex_.
  void decode_arena_session_reset(bool base_reallocated);

  std::mutex mutex_;
  size_t memory_limit_;
  size_t free_limit_;
  size_t total_memory_{0};
  size_t max_pool_size_;
  BufferCache<RocmBuffer> buffer_cache_;
  size_t active_memory_{0};
  size_t peak_memory_{0};
  std::vector<void*> free_streams_;
  std::vector<void*> mem_pools_;
  SmallSizePool scalar_pool_;
  // Track buffers with dirty host shadows (CPU wrote, needs flush to VRAM).
  std::unordered_set<RocmBuffer*> dirty_shadows_;
  DecodeArena decode_arena_;
  struct DecodeValueSlotState {
    Buffer buf{nullptr};
    int64_t* host{nullptr};
    void* data{nullptr};  // device data pointer (see DecodeValueSlot::data)
    void* base{nullptr};  // arena base at allocation time
  };
  DecodeValueSlotState decode_value_slot_state_[4];
  DecodeValueSlotState decode_zero_state_;
  DecodeValueSlotState decode_token_state_;
  struct DecodeIdxSlotState {
    Buffer buf{nullptr};
    int64_t* host{nullptr};  // pinned, 4 KB, persistent: word 0 = the token shadow (the Load path's host source), words 1..4 = the per-gather pointer shadows (the H2D host sources, rewritten in place by the gather op every step)
    void* data{nullptr};  // device, 4 KB, persistent: word 0 = the token slot, words 1..4 = the per-gather pointer slots
  };
  DecodeIdxSlotState decode_idx_state_;
  bool idx_slot_armed_{false};  // set by the token Load (previous step's tail, before the arm/prepare), consumed by the step's first single-row gather; NOT cleared by the arena reset, so it survives to the step's first gather
  int decode_idx_stage_seq_{0};  // in-step gather ordinal (reset with the arena)
  void decode_idx_ptrs_init_locked();  // materialize the 4 pointer pairs (caller holds mutex_)
  size_t decode_slot3_cursor_{0};
};

RocmAllocator& allocator();

class CommandEncoder;
Buffer malloc_async(size_t size, CommandEncoder& encoder);

} // namespace mlx::core::rocm
