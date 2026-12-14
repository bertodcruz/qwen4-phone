// CPU-side driver for the hand-written cDSP skel. Uses the vendor
// /vendor/lib64/libcdsprpc.so via dlopen (no Hexagon SDK, no QAIC stub).
//   qhost hello
//   qhost power <flags> <busMBps> <coreCorner> <busCorner>
//   qhost bench <mode 0|1|2|5|6> <MB> <iters> <K> <pf> <nthreads> [powerflags]
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef uint64_t remote_handle64;
typedef struct { void *pv; size_t nLen; } remote_buf;
typedef struct { int fd; uint32_t offset; } remote_dma_handle;
typedef union { remote_buf buf; uint32_t h; remote_handle64 h64; remote_dma_handle dma; } remote_arg;
#define SC_MAKE(m, i, o) ((((uint32_t)(m) & 0x1f) << 24) | (((uint32_t)(i) & 0xff) << 16) | (((uint32_t)(o) & 0xff) << 8))

struct ctl_unsigned { int domain; int enable; };

static int (*p_session_control)(uint32_t, void *, uint32_t);
static int (*p_open)(const char *, remote_handle64 *);
static int (*p_invoke)(remote_handle64, uint32_t, remote_arg *);
static int (*p_close)(remote_handle64);
static void *(*p_rpcmem_alloc)(int, uint32_t, int);
static void (*p_rpcmem_free)(void *);
static int (*p_rpcmem_to_fd)(void *);

static double now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}

#define SYM(p, n)                                                   \
  do {                                                              \
    *(void **)&p = dlsym(lib, n);                                   \
    if (!p) { fprintf(stderr, "missing %s\n", n); exit(1); }        \
  } while (0)

static remote_handle64 H;

static void open_dsp(void) {
  void *lib = dlopen("libcdsprpc.so", RTLD_NOW);
  if (!lib) lib = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
  if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); exit(1); }
  SYM(p_session_control, "remote_session_control");
  SYM(p_open, "remote_handle64_open");
  SYM(p_invoke, "remote_handle64_invoke");
  SYM(p_close, "remote_handle64_close");
  SYM(p_rpcmem_alloc, "rpcmem_alloc");
  SYM(p_rpcmem_free, "rpcmem_free");
  SYM(p_rpcmem_to_fd, "rpcmem_to_fd");
  struct ctl_unsigned u = {3, 1};
  int e = p_session_control(2 /*DSPRPC_CONTROL_UNSIGNED_MODULE*/, &u, sizeof u);
  printf("session_control(UNSIGNED_MODULE) = 0x%x\n", e);
  const char *uri = "file:///libqdsp_skel.so?qdsp_skel_handle_invoke&_modver=1.0&_dom=cdsp";
  double t0 = now();
  e = p_open(uri, &H);
  printf("remote_handle64_open = 0x%x handle=0x%llx (%.1f ms)\n", e, (unsigned long long)H,
         (now() - t0) * 1e3);
  if (e) exit(2);
}

static int do_power(uint32_t flags, uint32_t busmbps, uint32_t core, uint32_t bus) {
  uint32_t p[16] = {flags, busmbps, core, bus};
  int32_t r[16] = {0};
  remote_arg a[2];
  a[0].buf.pv = p; a[0].buf.nLen = sizeof p;
  a[1].buf.pv = r; a[1].buf.nLen = sizeof r;
  int e = p_invoke(H, SC_MAKE(4, 1, 1), a);
  printf("power: invoke=0x%x hvx_on=%d apptype=%d mips_bw=%d dcvs_v3=%d\n", e, r[0], r[1], r[2], r[3]);
  return e;
}

struct job {
  uint32_t p[16];
  uint8_t *data;
  size_t len;
  uint64_t r[16];
  int err;
  double wall;
};

static void *run_job(void *arg) {
  struct job *j = arg;
  remote_arg a[3];
  a[0].buf.pv = j->p; a[0].buf.nLen = sizeof j->p;
  a[1].buf.pv = j->data; a[1].buf.nLen = j->len;
  a[2].buf.pv = j->r; a[2].buf.nLen = sizeof j->r;
  double t0 = now();
  j->err = p_invoke(H, SC_MAKE(3, 2, 1), a);
  j->wall = now() - t0;
  return 0;
}

struct sjob { uint32_t *ctl; uint8_t *arena; size_t alen; uint64_t r[16]; int err; };
static void *srv(void *a) { struct sjob *s = a; remote_arg ra[3];
  ra[0].buf.pv = s->ctl; ra[0].buf.nLen = 4096; ra[1].buf.pv = s->arena; ra[1].buf.nLen = s->alen;
  ra[2].buf.pv = s->r; ra[2].buf.nLen = sizeof s->r; s->err = p_invoke(H, SC_MAKE(5, 2, 1), ra); return 0; }
static int cmp(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static double lat[100000];

int main(int argc, char **argv) {
  setvbuf(stdout, 0, _IONBF, 0);
  if (argc < 2) { fprintf(stderr, "usage\n"); return 1; }
  open_dsp();
  if (!strcmp(argv[1], "hello")) {
    int32_t x = 20, o[8] = {0};
    remote_arg a[2];
    a[0].buf.pv = &x; a[0].buf.nLen = 4;
    a[1].buf.pv = o; a[1].buf.nLen = sizeof o;
    double t0 = now();
    int e = p_invoke(H, SC_MAKE(2, 1, 1), a);
    double t1 = now();
    printf("hello: invoke=0x%x  f(20)=%d tag=0x%x dsp_time_us=%llu pcycles=%llu  rtt=%.1f us\n", e,
           o[0], o[1], (unsigned long long)((uint64_t)(uint32_t)o[3] << 32 | (uint32_t)o[2]),
           (unsigned long long)((uint64_t)(uint32_t)o[5] << 32 | (uint32_t)o[4]), (t1 - t0) * 1e6);
    // round-trip latency
    t0 = now();
    for (int i = 0; i < 1000; i++) p_invoke(H, SC_MAKE(2, 1, 1), a);
    printf("avg null-call rtt: %.1f us\n", (now() - t0) * 1e3);
  } else if (!strcmp(argv[1], "sync")) {   // qhost sync NJOBS [arenaMB]: polling-queue handoff latency
    int nj = atoi(argv[2]); size_t amb = argc > 3 ? atoi(argv[3]) : 1;
    uint32_t *ctl = p_rpcmem_alloc(25, 1, 4096);
    uint8_t *arena = p_rpcmem_alloc(25, 1, (int)(amb << 20));
    if (!ctl || !arena) { fprintf(stderr, "rpcmem_alloc failed\n"); return 3; }
    memset(ctl, 0, 4096);
    for (int i = 0; i < 4096; i += 64) __asm__ volatile("dc civac, %0" : : "r"((char *)ctl + i) : "memory");
    struct sjob sj = { ctl, arena, amb << 20, {0}, 0 };
    pthread_t th;
    pthread_create(&th, 0, srv, &sj);
    volatile uint32_t *c = ctl;
    int n = nj < 100000 ? nj : 100000;
    for (int i = 1; i <= n + 1; i++) {   // job 1 is the warm-up (waits for the worker to start)
      double t0 = now();
      c[1] = 0; __asm__ volatile("dmb ish" ::: "memory"); c[0] = i;
      __asm__ volatile("dc civac, %0; dsb ish" : : "r"(c) : "memory");
      for (;;) { __asm__ volatile("dc civac, %0; dsb ish" : : "r"(c + 32) : "memory"); if (c[32] == (uint32_t)i) break; }
      if (i > 1) lat[i - 2] = (now() - t0) * 1e6;
    }
    c[1] = 0xdead; __asm__ volatile("dmb ish" ::: "memory"); c[0] = n + 2;
    __asm__ volatile("dc civac, %0; dsb ish" : : "r"(c) : "memory");
    pthread_join(th, 0);
    double s = 0, mx = 0; for (int i = 0; i < n; i++) { s += lat[i]; if (lat[i] > mx) mx = lat[i]; }
    qsort(lat, n, sizeof(double), cmp);
    printf("sync: err=0x%x jobs=%llu spins=%llu dsp_us=%llu lock=%lld | handoff rtt us: mean %.1f p50 %.1f p90 %.1f p99 %.1f max %.1f\n",
           sj.err, (unsigned long long)sj.r[0], (unsigned long long)sj.r[1], (unsigned long long)sj.r[2], (long long)sj.r[3],
           s / n, lat[n / 2], lat[n * 9 / 10], lat[n * 99 / 100], mx);
  } else if (!strcmp(argv[1], "q4s")) {   // qhost q4s N JOBS NW PF: qkv-shaped Q4S job (M 12288, K 2048) on NW polling workers
    int N = atoi(argv[2]), nj = atoi(argv[3]), nwk = atoi(argv[4]), pf = atoi(argv[5]);
    const int M = 12288, K = 2048, nb = K / 256; int op = getenv("QOP") ? atoi(getenv("QOP")) : 1; size_t bs = op == 2 ? 2432 : 4480;
    do_power(3, 20000, 255, 255);
    size_t wbytes = (size_t)(M / 32) * nb * bs, alen = wbytes + (1 << 20) + (size_t)16 * nb * M * 4 + 65536;
    uint8_t *arena = p_rpcmem_alloc(25, 1, (int)alen);
    if (!arena) { fprintf(stderr, "rpcmem_alloc failed\n"); return 3; }
    for (size_t i = 0; i < alen; i++) arena[i] = (uint8_t)(i * 2654435761u >> 13);
    for (size_t blk = 0; blk < wbytes / bs; blk++) { float *d = (float *)(arena + blk * bs); for (int i = 0; i < 32; i++) d[i] = 0.001f * (1 + (i & 7)); }
    uint32_t act = wbytes, xd = act + 16 * K, xs = xd + 16 * nb * 4, yo = (xs + 16 * (K / 32) * 4 + 127) & ~127u;
    for (int n = 0; n < 16 * nb; n++) ((float *)(arena + xd))[n] = 0.01f;
    for (size_t i = 0; i < alen; i += 64) __asm__ volatile("dc civac, %0" : : "r"(arena + i) : "memory");
    struct sjob sj[4]; pthread_t th[4]; uint32_t *ctl[4];
    for (int w = 0; w < nwk; w++) {
      ctl[w] = p_rpcmem_alloc(25, 1, 4096); memset(ctl[w], 0, 4096); ctl[w][64] = 2000000;
      for (int i = 0; i < 4096; i += 64) __asm__ volatile("dc civac, %0" : : "r"((char *)ctl[w] + i) : "memory");
      sj[w] = (struct sjob){ ctl[w], arena, alen, {0}, 0 };
      pthread_create(&th[w], 0, srv, &sj[w]);
    }
    float sc = 1.0f; uint32_t sb; memcpy(&sb, &sc, 4);
    int per = (M / 32 + nwk - 1) / nwk; double tot = 0, dsp = 0;
    for (int j = 0; j <= nj; j++) {
      double t0 = now();
      for (int w = 0; w < nwk; w++) {
        volatile uint32_t *c = ctl[w]; int a0 = w * per, a1 = a0 + per > M / 32 ? M / 32 : a0 + per;
        uint32_t a[14] = { 0, M, K, N, act, xd, xs, yo, (uint32_t)(j + 1), sb, a0, a1, (uint32_t)pf, (uint32_t)w };
        for (int k = 0; k < 14; k++) c[2 + k] = a[k];
        c[1] = op; __asm__ volatile("dmb ish" ::: "memory"); c[0] = j + 1;
        __asm__ volatile("dc civac, %0; dsb ish" : : "r"(c) : "memory");
      }
      uint32_t mx = 0;
      for (int w = 0; w < nwk; w++) {
        volatile uint32_t *c = ctl[w];
        for (;;) { __asm__ volatile("dc civac, %0; dsb ish" : : "r"(c + 32) : "memory"); if (c[32] == (uint32_t)(j + 1)) break; }
        if (c[33]) { printf("status 0x%x\n", c[33]); return 4; }
        if (c[34] > mx) mx = c[34];
      }
      if (j) { tot += now() - t0; dsp += mx; }
    }
    for (int w = 0; w < nwk; w++) { volatile uint32_t *c = ctl[w]; c[1] = 0xdead; __asm__ volatile("dmb ish" ::: "memory"); c[0] = nj + 2;
      __asm__ volatile("dc civac, %0; dsb ish" : : "r"(c) : "memory"); }
    for (int w = 0; w < nwk; w++) pthread_join(th[w], 0);
    double ms = tot * 1e3 / nj;
    printf("op%d", op); printf(" N=%d workers=%d pf=%d: %.3f ms/job wall (dsp %.3f ms) = %.1f GMAC/s, %.2f GB/s weights\n", N, nwk, pf, ms, dsp / 1e3 / nj,
           (double)M * K * N / (ms * 1e6), wbytes / (ms * 1e6));
  } else if (!strcmp(argv[1], "power")) {
    do_power(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), atoi(argv[5]));
  } else if (!strcmp(argv[1], "bench")) {
    uint32_t mode = atoi(argv[2]);
    size_t mb = atoi(argv[3]);
    uint32_t iters = atoi(argv[4]), K = atoi(argv[5]), pf = atoi(argv[6]);
    int nt = atoi(argv[7]);
    if (argc > 8) do_power(atoi(argv[8]), argc > 9 ? atoi(argv[9]) : 20000, argc > 10 ? atoi(argv[10]) : 255,
                          argc > 11 ? atoi(argv[11]) : 255);
    size_t len = mb << 20;
    double t0 = now();
    uint8_t *buf = p_rpcmem_alloc(25 /*SYSTEM heap*/, 1 /*cached*/, (int)len);
    if (!buf) { fprintf(stderr, "rpcmem_alloc failed\n"); return 3; }
    for (size_t i = 0; i < len; i++) buf[i] = (uint8_t)(i * 2654435761u >> 13);
    printf("rpcmem %zu MB fd=%d fill %.0f ms\n", mb, p_rpcmem_to_fd(buf), (now() - t0) * 1e3);
    struct job jobs[8];
    size_t slice;
    slice = (len / nt) / (1 << 20) * (1 << 20);
    pthread_t th[8];
    int nrounds = 1 + (getenv("QREP") ? atoi(getenv("QREP")) : 1);
    for (int round = 0; round < nrounds; round++) {  // round 0 = warm-up (maps buffer)
      double w0 = now();
      for (int t = 0; t < nt; t++) {
        memset(&jobs[t], 0, sizeof jobs[t]);
        jobs[t].p[0] = mode; jobs[t].p[1] = round ? iters : 1; jobs[t].p[2] = K;
        jobs[t].p[3] = pf; jobs[t].p[4] = 1;
        jobs[t].p[5] = getenv("QN") ? atoi(getenv("QN")) : 1; jobs[t].p[6] = getenv("QVTCM") ? atoi(getenv("QVTCM")) : 0;
        jobs[t].data = buf + t * slice;
        jobs[t].len = slice;
        pthread_create(&th[t], 0, run_job, &jobs[t]);
      }
      for (int t = 0; t < nt; t++) pthread_join(th[t], 0);
      double wall = now() - w0;
      double bytes = 0, maxus = 0;
      for (int t = 0; t < nt; t++) {
        struct job *j = &jobs[t];
        double us = j->r[1];
        double gbs = us > 0 ? (double)j->r[4] * j->p[1] / (us * 1e3) : 0;
        if (!getenv("QREP")) printf("  r%d t%d: err=0x%x lock=%lld dsp_us=%llu pcyc=%llu (%.0f MHz) cs=%lld %.2f GB/s wall=%.1f ms vtcm=0x%llx q=%lld pg=0x%llx\n",
               round, t, j->err, (long long)j->r[0], (unsigned long long)j->r[1],
               (unsigned long long)j->r[2], us > 0 ? j->r[2] / us : 0, (long long)j->r[3], gbs,
               j->wall * 1e3, (unsigned long long)j->r[6], (long long)j->r[7], (unsigned long long)j->r[8]);
        bytes += (double)j->r[4] * j->p[1];
        if (us > maxus) maxus = us;
      }
      if (getenv("QREP")) { printf("T %.3f %.2f\n", now(), bytes / wall / 1e9); continue; }
      printf("ROUND %d mode=%u threads=%d: aggregate %.2f GB/s (dsp-timed), %.2f GB/s (wall incl. rpc)\n",
             round, mode, nt, maxus > 0 ? bytes / (maxus * 1e3) : 0, bytes / wall / 1e9);
    }
    p_rpcmem_free(buf);
  }
  p_close(H);
  return 0;
}
