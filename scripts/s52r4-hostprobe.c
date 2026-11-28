// scripts/s52r4-hostprobe.c — S5-2 run 4: the host-side counter shim.
//
// The chosen surface (named in step 1): an LD_PRELOAD pure-logging
// interposer on the host-side HIP API of the model process, paired with
// c7run-r4 per-step CLOCK_MONOTONIC boundary markers. The w1probe
// note_* census class (the run-2 RCA allocator probe) was considered and
// rejected for this run: it tracks allocator block reuse + pool-block API
// membership, it does NOT separate the delivery H2D copy from the
// stream-sync class, and reusing it would require recompiling the wheel
// (this run is NO-BUILD).
//
// Enabled only when MLX_HOSTPROBE=1 (default OFF: every wrapper just
// forwards to the real symbol, one dlsym cache lookup per symbol).
// Log path: MLX_HOSTPROBE_LOG (default /tmp/hostprobe.log). One line per
// intercepted call, CLOCK_MONOTONIC timestamps (the same clock domain as
// Python time.monotonic_ns), format:
//   ts_ns|name|kind|nbytes|rc|dur_ns|extra|nested
// kind: H2D / D2H / DD / HH / - ; extra = the stream pointer (for the
// async copy + the stream/device sync lines) or "-"; nested = 1 when the
// call happened inside a blocking hipMemcpy (the runtime may implement
// the blocking copy via an async + sync pair; the attributor excludes
// nested lines from the totals — the outer blocking call's duration
// covers them — and uses them only for the stream-pair attribution).
//
// No behavior change: every call is forwarded to the RTLD_NEXT symbol; no
// GPU state is touched; the only ctor side effect is the log fopen.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <stddef.h>

static FILE *g_log = NULL;
static int g_on = 0;

__attribute__((constructor))
static void hp_ctor(void) {
  const char *e = getenv("MLX_HOSTPROBE");
  g_on = (e && e[0] == '1') ? 1 : 0;
  if (!g_on)
    return;
  const char *p = getenv("MLX_HOSTPROBE_LOG");
  if (!p)
    p = "/tmp/hostprobe.log";
  g_log = fopen(p, "a");
  if (g_log)
    setvbuf(g_log, NULL, _IOLBF, 0);
  if (g_log)
    fprintf(g_log, "HP-START pid=%d\n", (int)getpid());
}

static __inline long long hp_now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static __thread int t_in_blocking = 0;

// Resolve the real implementation. During the runtime's own init some hip
// entry points are called before RTLD_NEXT has bound them; the dlopen
// fallback both loads the runtime library if needed and resolves the symbol.
static void *resolve(const char *name) {
  void *r = dlsym(RTLD_NEXT, name);
  if (r)
    return r;
  void *h = dlopen("libamdhip64.so.7", RTLD_LAZY | RTLD_LOCAL);
  if (h)
    r = dlsym(h, name);
  return r;
}

static void hp_rec(const char *name, const char *kind, unsigned long long n,
                   int rc, long long dur, const char *extra, int nested) {
  if (!g_on || !g_log)
    return;
  fprintf(g_log, "%lld|%s|%s|%llu|%d|%lld|%s|%d\n", hp_now(), name, kind, n,
          rc, dur, extra ? extra : "-", nested);
}

static const char *kmap(int kind) {
  switch (kind) {
  case 0:
    return "HH"; // hipMemcpyHostToHost = 0 (the hip enum is offset by one
  case 1:            // vs the cuda one: hipMemcpyHostToDevice = 1)
    return "H2D"; // hipMemcpyHostToDevice = 1
  case 2:
    return "D2H"; // hipMemcpyDeviceToHost = 2
  case 3:
    return "DD"; // hipMemcpyDeviceToDevice = 3
  case 4:
    return "DEF"; // hipMemcpyDefault = 4
  default:
    return "UNK";
  }
}

// ---- the blocking copy: the small-copy flush path (<= 100 MB)
typedef int (*fn_mcpy)(void *, const void *, size_t, int);
int hipMemcpy(void *dst, const void *src, size_t n, int kind) {
  static fn_mcpy real = NULL;
  if (!real)
    real = (fn_mcpy)resolve("hipMemcpy");
  if (!real)
    return -1;
  if (!g_on)
    return real(dst, src, n, kind);
  long long t0 = hp_now();
  t_in_blocking = 1;
  int rc = real(dst, src, n, kind);
  long long t1 = hp_now();
  t_in_blocking = 0;
  hp_rec("hipMemcpy", kmap(kind), (unsigned long long)n, rc, t1 - t0, NULL, 0);
  return rc;
}

// ---- the async copy: the large-copy flush path (per 100 MB chunk) + the
// in-capture recorded flush
typedef int (*fn_mcpy_async)(void *, const void *, size_t, int, void *);
int hipMemcpyAsync(void *dst, const void *src, size_t n, int kind,
                   void *stream) {
  static fn_mcpy_async real = NULL;
  if (!real)
    real = (fn_mcpy_async)resolve("hipMemcpyAsync");
  if (!real)
    return -1;
  if (!g_on)
    return real(dst, src, n, kind, stream);
  char ex[32];
  snprintf(ex, sizeof ex, "%p", stream);
  long long t0 = hp_now();
  int rc = real(dst, src, n, kind, stream);
  hp_rec("hipMemcpyAsync", kmap(kind), (unsigned long long)n, rc,
         hp_now() - t0, ex, t_in_blocking);
  return rc;
}

// ---- the sync class: the per-chunk flush wait + the eval/worker syncs
typedef int (*fn_sync)(void *);
int hipStreamSynchronize(void *stream) {
  static fn_sync real = NULL;
  if (!real)
    real = (fn_sync)resolve("hipStreamSynchronize");
  if (!real)
    return -1;
  if (!g_on)
    return real(stream);
  char ex[32];
  snprintf(ex, sizeof ex, "%p", stream);
  long long t0 = hp_now();
  int rc = real(stream);
  hp_rec("hipStreamSynchronize", "-", 0, rc, hp_now() - t0, ex,
         t_in_blocking);
  return rc;
}

int hipDeviceSynchronize(void) {
  static int (*real)(void) = NULL;
  if (!real)
    real = (int (*)(void))resolve("hipDeviceSynchronize");
  if (!real)
    return -1;
  if (!g_on)
    return real();
  long long t0 = hp_now();
  int rc = real();
  hp_rec("hipDeviceSynchronize", "-", 0, rc, hp_now() - t0, NULL,
         t_in_blocking);
  return rc;
}

// ---- the pinned-host shadow lifecycle (the RELEASE_SHADOW lever class)
typedef int (*fn_hostmalloc)(void **, size_t, unsigned int);
int hipHostMalloc(void **ptr, size_t size, unsigned int flags) {
  static fn_hostmalloc real = NULL;
  if (!real)
    real = (fn_hostmalloc)resolve("hipHostMalloc");
  if (!real)
    return -1;
  if (!g_on)
    return real(ptr, size, flags);
  long long t0 = hp_now();
  int rc = real(ptr, size, flags);
  hp_rec("hipHostMalloc", "-", (unsigned long long)size, rc, hp_now() - t0,
         NULL, 0);
  return rc;
}

typedef int (*fn_hostfree)(void *);
int hipHostFree(void *ptr) {
  static fn_hostfree real = NULL;
  if (!real)
    real = (fn_hostfree)resolve("hipHostFree");
  if (!real)
    return -1;
  if (!g_on)
    return real(ptr);
  long long t0 = hp_now();
  int rc = real(ptr);
  hp_rec("hipHostFree", "-", 0, rc, hp_now() - t0, NULL, 0);
  return rc;
}

// ---- the per-chunk stream-create (the flush's hang-avoidance class)
typedef int (*fn_streamcreate)(void **, unsigned int);
int hipStreamCreate(void **ps, unsigned int flags) {
  static fn_streamcreate real = NULL;
  if (!real)
    real = (fn_streamcreate)resolve("hipStreamCreate");
  if (!real)
    return -1;
  if (!g_on)
    return real(ps, flags);
  long long t0 = hp_now();
  int rc = real(ps, flags);
  hp_rec("hipStreamCreate", "-", 0, rc, hp_now() - t0, NULL, 0);
  return rc;
}
