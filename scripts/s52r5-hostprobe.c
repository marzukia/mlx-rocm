// scripts/s52r5-hostprobe.c — S5-2 run 5: the run-4 host-side counter shim,
// extended with per-stream state census at each hipDeviceSynchronize.
//
// Everything in the run-4 shim is preserved unchanged (same line format,
// same nested/extra fields — the run-4 attributor keeps working). The
// extension: a ring of the most recent 512 created streams (the run-515
// per-chunk copy streams are created and intentionally not destroyed, so
// the ring tracks the live set). At each hipDeviceSynchronize, BEFORE the
// real call, every tracked stream plus the default (nullptr) stream is
// hipStreamQuery'd; one extra line is emitted:
//   ts_ns|dqs|default_state|n_pending|n_tracked|dur_ns
// where default_state is the hipStreamQuery(nullptr) result (0 = no work
// pending on the default stream, 46 = hipErrorNotYetReady) and n_pending
// counts the tracked streams that report hipErrorNotYetReady.
//
// Classification the run-5 mechanism read needs:
//   n_pending = 0 with a long dur   -> the sync waits on work the ring
//                                      cannot see (untracked streams) or
//                                      on non-stream device state
//   n_pending > 0, default idle     -> the wait carries one of the
//                                      per-chunk copy streams (or the
//                                      model stream if it is tracked)
//   default pending                -> the wait carries default-stream work
//
// Enabled only when MLX_HOSTPROBE=1; log path MLX_HOSTPROBE_LOG.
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
static int g_nested = 0;

// the stream ring
#define HP_RING 512
static void *g_streams[HP_RING];
static int g_nstreams = 0;
static int g_ring_head = 0;
static int g_stream_live[HP_RING];

static long long hp_now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

// the run-4 resolve with the dlopen fallback: during the runtime's own
// init some hip entry points are called before RTLD_NEXT has bound them
static void *resolve(const char *name) {
  void *r = dlsym(RTLD_NEXT, name);
  if (r)
    return r;
  void *h = dlopen("libamdhip64.so.7", RTLD_LAZY | RTLD_LOCAL);
  if (h)
    r = dlsym(h, name);
  return r;
}

static void ring_add(void *s) {
  if (!s)
    return;
  for (int i = 0; i < g_nstreams; i++)
    if (g_streams[i] == s)
      return;
  if (g_nstreams < HP_RING) {
    g_streams[g_nstreams] = s;
    g_stream_live[g_nstreams] = 1;
    g_nstreams++;
  } else {
    int idx = g_ring_head;
    g_ring_head = (g_ring_head + 1) % HP_RING;
    g_streams[idx] = s;
    g_stream_live[idx] = 1;
  }
}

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
}

static const char *kmap(int k) {
  // the run-4 label table (the HIP enum is 0=HH,1=H2D,2=D2H,3=DD;
  // the run-4 labels are the shifted ones the attributor expects)
  switch (k) {
  case 0: return "H2D";
  case 1: return "D2H";
  case 2: return "DD";
  case 3: return "HH";
  default: return "?";
  }
}

static void hp_rec(const char *name, const char *kind, unsigned long long n,
                  int rc, long long dur, void *ex, int nested) {
  if (!g_on || !g_log)
    return;
  fprintf(g_log, "%lld|%s|%s|%llu|%d|%lld|%s|%d\n", hp_now(), name, kind,
          n, rc, dur, ex ? (char *)"s" : "-", nested);
}

typedef int (*fn_mcpy)(void *, const void *, size_t, int);
int hipMemcpy(void *dst, const void *src, size_t n, int kind) {
  fn_mcpy real = (fn_mcpy)resolve("hipMemcpy");
  if (!real)
    return 1;
  if (!g_on)
    return real(dst, src, n, kind);
  long long t0 = hp_now();
  g_nested++;
  int rc = real(dst, src, n, kind);
  g_nested--;
  hp_rec("hipMemcpy", kmap(kind), n, rc, hp_now() - t0, NULL, 0);
  return rc;
}

typedef int (*fn_mcpy_async)(void *, const void *, size_t, int, void *);
int hipMemcpyAsync(void *dst, const void *src, size_t n, int kind,
                  void *stream) {
  fn_mcpy_async real = (fn_mcpy_async)resolve("hipMemcpyAsync");
  if (!real)
    return 1;
  if (!g_on)
    return real(dst, src, n, kind, stream);
  long long t0 = hp_now();
  int rc = real(dst, src, n, kind, stream);
  hp_rec("hipMemcpyAsync", kmap(kind), n, rc, hp_now() - t0, stream,
         g_nested > 0);
  return rc;
}

typedef int (*fn_sync)(void *);
int hipStreamSynchronize(void *stream) {
  fn_sync real = (fn_sync)resolve("hipStreamSynchronize");
  if (!real)
    return 1;
  if (!g_on)
    return real(stream);
  long long t0 = hp_now();
  int rc = real(stream);
  hp_rec("hipStreamSynchronize", "-", 0, rc, hp_now() - t0, stream,
         g_nested > 0);
  return rc;
}

// the run-5 extension: the per-stream state census at device sync
int hipDeviceSynchronize(void) {
  int (*real)(void) = (int (*)(void))resolve("hipDeviceSynchronize");
  if (!real)
    return 1;
  if (!g_on)
    return real();
  long long t0 = hp_now();
  int dq = 0, npend = 0;
  char ids[160] = "";
  if (g_log) {
    typedef int (*fn_q)(void *);
    static fn_q rq = NULL;
    if (!rq)
      rq = (fn_q)resolve("hipStreamQuery");
    if (rq) {
      if (rq(NULL) != 0)
        dq = 1;
      for (int i = 0; i < g_nstreams && npend < 4; i++)
        if (g_stream_live[i] && rq(g_streams[i]) != 0) {
          npend++;
          char tmp[48];
          int tl = snprintf(tmp, sizeof(tmp), "%p ", g_streams[i]);
          if ((size_t)tl < sizeof(ids) - strlen(ids) - 1) {
            memcpy(ids + strlen(ids), tmp, (size_t)tl);
            ids[strlen(ids) + (size_t)tl] = 0;
          }
        }
    }
  }
  int rc = real();
  long long dur = hp_now() - t0;
  if (g_log)
    fprintf(g_log, "%lld|dqs|%d|%d|%d|%lld|%s|0\n", t0, dq, npend,
            g_nstreams, dur, ids[0] ? ids : "-");
  return rc;
}

typedef int (*fn_streamcreate)(void **, unsigned int);
int hipStreamCreate(void **ps, unsigned int flags) {
  int rc;
  fn_streamcreate real = (fn_streamcreate)resolve("hipStreamCreate");
  if (!real)
    return 1;
  if (!g_on)
    return real(ps, flags);
  rc = real(ps, flags);
  if (rc == 0 && ps && *ps)
    ring_add(*ps);
  hp_rec("hipStreamCreate", "-", 0, rc, 0, *ps ? *ps : NULL, 0);
  return rc;
}
int hipStreamCreateWithFlags(void **ps, unsigned int flags) {
  int rc;
  fn_streamcreate real = (fn_streamcreate)resolve("hipStreamCreateWithFlags");
  if (!real)
    return 1;
  if (!g_on)
    return real(ps, flags);
  rc = real(ps, flags);
  if (rc == 0 && ps && *ps)
    ring_add(*ps);
  hp_rec("hipStreamCreateWithFlags", "-", 0, rc, 0, *ps ? *ps : NULL, 0);
  return rc;
}
int hipStreamCreateWithPriority(void **ps, unsigned int flags, int prio) {
  int (*real)(void **, unsigned int, int) =
      (int (*)(void **, unsigned int, int))resolve("hipStreamCreateWithPriority");
  if (!real)
    return 1;
  if (!g_on)
    return real(ps, flags, prio);
  int rc = real(ps, flags, prio);
  if (rc == 0 && ps && *ps)
    ring_add(*ps);
  hp_rec("hipStreamCreateWithPriority", "-", 0, rc, 0, *ps ? *ps : NULL, 0);
  return rc;
}

int hipStreamDestroy(void *stream) {
  int (*real)(void *) = (int (*)(void *))resolve("hipStreamDestroy");
  if (!real)
    return 1;
  if (!g_on)
    return real(stream);
  for (int i = 0; i < g_nstreams; i++)
    if (g_streams[i] == stream)
      g_stream_live[i] = 0;
  hp_rec("hipStreamDestroy", "-", 0, 0, 0, stream, 0);
  return real(stream);
}

typedef int (*fn_hostalloc)(void **, size_t, unsigned int);
int hipHostMalloc(void **p, size_t size, unsigned int flags) {
  fn_hostalloc real = (fn_hostalloc)resolve("hipHostMalloc");
  if (!real)
    return 1;
  if (!g_on)
    return real(p, size, flags);
  long long t0 = hp_now();
  int rc = real(p, size, flags);
  hp_rec("hipHostMalloc", "-", size, rc, hp_now() - t0, NULL, 0);
  return rc;
}
int hipFreeHost(void *p) {
  int (*real)(void *) = (int (*)(void *))resolve("hipFreeHost");
  if (!real)
    return 1;
  if (!g_on)
    return real(p);
  long long t0 = hp_now();
  int rc = real(p);
  hp_rec("hipFreeHost", "-", 0, rc, hp_now() - t0, NULL, 0);
  return rc;
}
