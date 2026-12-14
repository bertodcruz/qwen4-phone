// cDSP (Hexagon HVX) offload glue, ../dsp skel. Verify passes with N >= NORD_HVX_NMIN send the last rows of
// selected Q4S matrices to persistent HVX worker threads on the cDSP; the CPU pool computes the rest.
//   NORD_HVX=1             enable (Android build only; anywhere else this is a no-op)
//   NORD_HVX_MATS=qkv      comma list of: qkv
//   NORD_HVX_FRAC=1        share of rows on the DSP (rounded to 32)
//   NORD_HVX_NMIN=1        smallest pass width that uses the DSP
//   NORD_HVX_THREADS=2     DSP worker threads (each holds one HVX context)
//   NORD_HVX_IDLE_MS=1000  a worker exits after this long without a job (restarted on the next job)
//   NORD_HVX_DIR           where libqdsp_skel.so lives (default /data/local/tmp/q4/dsp)
//   NORD_HVX_CHECK=1       also run each offloaded job on the CPU and report the largest difference
// Handoff: one 4 KB control buffer per worker in shared ION memory; the CPU writes args, bumps a sequence
// word and spins on the worker's done word (explicit cache clean/invalidate on both sides, no RPC per job).
//   NORD_HVX_PF=3          L2 prefetch distance in 4480 B weight blocks
//   NORD_HVX_PAUSE=1       idle DSP workers pause between polls (less DRAM traffic while the CPU works)
// Weights: the live Q4S bytes repacked at load into the HVX layout (same 4-bit codes, int8 sub-scales and
// f32 row scales), so the integer sums and the float accumulation order match the CPU kernel exactly.
#include "nord.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#if defined(NORD_GPU) && defined(__aarch64__)
#include <dlfcn.h>
#include <pthread.h>
#include <time.h>

typedef uint64_t remote_handle64;
typedef struct { void *pv; size_t nLen; } remote_buf;
typedef union { remote_buf buf; uint32_t h; remote_handle64 h64; } remote_arg;
#define SC_MAKE(m, i, o) ((((uint32_t)(m) & 0x1f) << 24) | (((uint32_t)(i) & 0xff) << 16) | (((uint32_t)(o) & 0xff) << 8))
static int (*p_session_control)(uint32_t, void *, uint32_t);
static int (*p_open)(const char *, remote_handle64 *);
static int (*p_invoke)(remote_handle64, uint32_t, remote_arg *);
static void *(*p_rpcmem_alloc)(int, uint32_t, int);
static remote_handle64 H;

#define NWMAX 4
typedef struct {
    volatile uint32_t *ctl; pthread_t th; volatile int alive; int started; uint64_t r[16]; int err;
} Worker;
static Worker wk[NWMAX];
static int nw = 2, hv_on, hv_nmin = 1, hv_check, hv_busy, hv_pf = 3, hv_pause = 1;
static uint8_t *arena; static size_t arena_len, arena_used;
static uint32_t act_off, xs_off, t_off; static int act_K, y_M;
static double hv_t_post, hv_t_wait; static long hv_jobs;

static inline void cl_clean(const volatile void *p, size_t n) {
    uintptr_t a = (uintptr_t)p & ~(uintptr_t)63, e = (uintptr_t)p + n;
    for (; a < e; a += 64) __asm__ volatile("dc cvac, %0" : : "r"(a) : "memory");
    __asm__ volatile("dsb ish" ::: "memory");
}
static inline void cl_civac(const volatile void *p, size_t n) {
    uintptr_t a = (uintptr_t)p & ~(uintptr_t)63, e = (uintptr_t)p + n;
    for (; a < e; a += 64) __asm__ volatile("dc civac, %0" : : "r"(a) : "memory");
    __asm__ volatile("dsb ish" ::: "memory");
}

static void *serve(void *arg) {
    Worker *w = arg; remote_arg ra[3];
    ra[0].buf.pv = (void *)w->ctl; ra[0].buf.nLen = 4096; ra[1].buf.pv = arena; ra[1].buf.nLen = arena_len;
    ra[2].buf.pv = w->r; ra[2].buf.nLen = sizeof w->r;
    w->err = p_invoke(H, SC_MAKE(5, 2, 1), ra);
    __atomic_store_n(&w->alive, 0, __ATOMIC_RELEASE);
    return 0;
}
static void wk_start(Worker *w) {
    if (w->started) pthread_join(w->th, 0);
    w->alive = 1; w->started = 1;
    pthread_create(&w->th, 0, serve, w);
}

static void *hv_alloc(size_t n) {
    n = (n + 127) & ~(size_t)127;
    if (arena_used + n > arena_len) return NULL;
    void *p = arena + arena_used; arena_used += n; return p;
}

// Q4S (4-row groups, 560 B per 256-block) -> HVX (32-row groups, 4480 B per 256-block)
static inline int q4s_w(const Mat *m, int r, int k) {
    const uint8_t *g = m->data + (size_t)(r / 4) * m->stride + (size_t)(k / 256) * 560;
    int kk = k % 256, ch = kk / 32, o = kk % 32, hi = o >= 16, c = (o % 16) / 4, j = o % 4;
    int8_t byte = (int8_t)g[48 + 64 * ch + 16 * c + 4 * (r % 4) + j];
    return hi ? (byte >> 4) : ((int8_t)(byte << 4) >> 4);
}
static int hv_reg(Mat *m, float frac, const char *name, int il) {
    if (!m->data || (m->fmt != NF_Q4S) || m->M % 32 || m->K % 256) {
        if (il == 0) fprintf(stderr, "hvx: %s fmt %d M %d not offloadable\n", name, m->fmt, m->M); return 0;
    }
    int ng = ((int)(m->M * frac) + 31) & ~31; if (ng > m->M) ng = m->M; if (ng <= 0) return 0;
    int r0 = m->M - ng, nb = m->K / 256;
    uint8_t *W = hv_alloc((size_t)(ng / 32) * nb * 4480);
    if (!W) { fprintf(stderr, "hvx: arena full at %s layer %d\n", name, il); return 0; }
    for (int rg = r0 / 32; rg < m->M / 32; rg++)
        for (int b = 0; b < nb; b++) {
            uint8_t *o = W + ((size_t)(rg - r0 / 32) * nb + b) * 4480;
            for (int i = 0; i < 32; i++) {
                int r = rg * 32 + i; const uint8_t *g = m->data + (size_t)(r / 4) * m->stride + (size_t)b * 560;
                memcpy(o + 4 * i, g + 4 * (r % 4), 4);
                for (int ch = 0; ch < 8; ch++) o[128 + 128 * (ch / 4) + 64 * ((ch % 4) / 2) + 2 * i + (ch & 1)] = (uint8_t)g[16 + 4 * ch + r % 4];
                for (int j = 0; j < 32; j++)
                    for (int kk = 0; kk < 4; kk++) {
                        int lo = q4s_w(m, r, 256 * b + 8 * j + kk) + 8, hi = q4s_w(m, r, 256 * b + 8 * j + 4 + kk) + 8;
                        o[384 + 128 * j + 4 * i + kk] = (uint8_t)(lo | hi << 4);
                    }
            }
        }
    m->dsp = W - (size_t)(r0 / 32) * nb * 4480;   // so that group rg sits at dsp + rg * nb * 4480
    m->dsp_r0 = r0;
    if (m->K > act_K) act_K = m->K;
    if (m->M > y_M) y_M = m->M;
    return 1;
}

static int hv_open(void) {
    void *lib = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!lib) lib = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
    if (!lib) { fprintf(stderr, "hvx: dlopen libcdsprpc: %s\n", dlerror()); return -1; }
    *(void **)&p_session_control = dlsym(lib, "remote_session_control");
    *(void **)&p_open = dlsym(lib, "remote_handle64_open");
    *(void **)&p_invoke = dlsym(lib, "remote_handle64_invoke");
    *(void **)&p_rpcmem_alloc = dlsym(lib, "rpcmem_alloc");
    if (!p_session_control || !p_open || !p_invoke || !p_rpcmem_alloc) { fprintf(stderr, "hvx: missing fastrpc symbols\n"); return -1; }
    struct { int domain, enable; } u = { 3, 1 };
    p_session_control(2, &u, sizeof u);   // unsigned PD
    int e = p_open("file:///libqdsp_skel.so?qdsp_skel_handle_invoke&_modver=1.0&_dom=cdsp", &H);
    if (e) { fprintf(stderr, "hvx: open skel = 0x%x (ADSP_LIBRARY_PATH?)\n", e); return -1; }
    uint32_t p[16] = { 3, 20000, 255, 255 }; int32_t r[16] = { 0 };   // HVX on, compute apptype, mips/bw vote, DCVS pinned
    remote_arg a[2]; a[0].buf.pv = p; a[0].buf.nLen = sizeof p; a[1].buf.pv = r; a[1].buf.nLen = sizeof r;
    e = p_invoke(H, SC_MAKE(4, 1, 1), a);
    fprintf(stderr, "hvx: power vote 0x%x (%d %d %d %d)\n", e, r[0], r[1], r[2], r[3]);
    return 0;
}

void nord_dsp_setup(Model *m) {
    if (!getenv("NORD_HVX") || !atoi(getenv("NORD_HVX"))) return;
    if (!getenv("ADSP_LIBRARY_PATH")) {
        char b[512]; snprintf(b, sizeof b, "%s;/vendor/dsp/cdsp", getenv("NORD_HVX_DIR") ? getenv("NORD_HVX_DIR") : "/data/local/tmp/q4/dsp");
        setenv("ADSP_LIBRARY_PATH", b, 1);
    }
    if (hv_open()) { fprintf(stderr, "hvx: off\n"); return; }
    float frac = getenv("NORD_HVX_FRAC") ? atof(getenv("NORD_HVX_FRAC")) : 1.0f;
    hv_nmin = getenv("NORD_HVX_NMIN") ? atoi(getenv("NORD_HVX_NMIN")) : 1;
    hv_pause = getenv("NORD_HVX_PAUSE") ? atoi(getenv("NORD_HVX_PAUSE")) : 1;
    hv_pf = getenv("NORD_HVX_PF") ? atoi(getenv("NORD_HVX_PF")) : 3;
    hv_check = getenv("NORD_HVX_CHECK") ? atoi(getenv("NORD_HVX_CHECK")) : 0;
    nw = getenv("NORD_HVX_THREADS") ? atoi(getenv("NORD_HVX_THREADS")) : 2; if (nw < 1) nw = 1; if (nw > NWMAX) nw = NWMAX;
    const char *ms = getenv("NORD_HVX_MATS") ? getenv("NORD_HVX_MATS") : "qkv";
    size_t need = 0;
    for (int il = 0; il < m->n_layer; il++) {
        Mat *q = &m->L[il].qkvz;
        if (strstr(ms, "qkv") && q->data && q->fmt == NF_Q4S) need += (size_t)(q->M / 32) * (q->K / 256) * 4480 + 128;
    }
    need += (size_t)NORD_MAXV * 16384 * 2 + (size_t)NORD_MAXV * 64 * 16384 * 4 + (1 << 20);   // activations (q, sums) and int block sums
    arena_len = (need + 4095) & ~(size_t)4095;
    arena = p_rpcmem_alloc(25, 1, (int)arena_len);
    if (!arena) { fprintf(stderr, "hvx: rpcmem_alloc %.0f MB failed\n", arena_len / 1e6); return; }
    int n = 0;
    for (int il = 0; il < m->n_layer; il++)
        if (strstr(ms, "qkv")) n += hv_reg(&m->L[il].qkvz, frac, "qkv", il);
    if (!n) return;
    act_off = (uint32_t)((uint8_t *)hv_alloc((size_t)NORD_MAXV * act_K) - arena);
    xs_off = (uint32_t)((uint8_t *)hv_alloc((size_t)NORD_MAXV * (act_K / 32) * 4) - arena);
    t_off = (uint32_t)((uint8_t *)hv_alloc((size_t)NORD_MAXV * (act_K / 256) * y_M * 4) - arena);
    cl_clean(arena, arena_used);
    uint32_t idle = (getenv("NORD_HVX_IDLE_MS") ? atoi(getenv("NORD_HVX_IDLE_MS")) : 1000) * 1000u;
    for (int i = 0; i < nw; i++) {
        uint32_t *c = p_rpcmem_alloc(25, 1, 4096);
        if (!c) { fprintf(stderr, "hvx: ctl alloc failed\n"); return; }
        memset(c, 0, 4096); c[64] = idle; c[65] = hv_pause; cl_civac(c, 4096);
        wk[i].ctl = c; wk_start(&wk[i]);
    }
    hv_on = 1;
    fprintf(stderr, "hvx: %d matrices (%s), %.0f%% of rows on %d HVX workers at N >= %d, arena %.0f MB%s\n", n, ms, 100 * frac, nw,
            hv_nmin, arena_used / 1e6, hv_check ? ", checking against the CPU" : "");
}

typedef struct { const Mat *w; const Act *x; float *y; int ldy; float scale; int g[NWMAX][2]; uint32_t seq[NWMAX]; } HvJob;
static HvJob hj;

int nord_dsp_start(const Mat *w, const Act *x, float *y, int ldy, float scale, int *r_cpu) {
    if (!hv_on || !w->dsp || hv_busy || x->N < hv_nmin || x->type != ACT_Q8K || x->N > NORD_MAXV) return -1;
    struct timespec t0; clock_gettime(CLOCK_MONOTONIC, &t0);
    int K = w->K, N = x->N;
    int8_t *aq = (int8_t *)(arena + act_off); int32_t *as = (int32_t *)(arena + xs_off);
    for (int n = 0; n < N; n++) {
        memcpy(aq + (size_t)n * K, x->q[n], K);
        for (int c = 0; c < K / 32; c++) { int s = 0; const int8_t *q = x->q[n] + 32 * c; for (int k = 0; k < 32; k++) s += q[k]; as[(size_t)n * (K / 32) + c] = 8 * s; }
    }
    cl_clean(aq, (size_t)N * K); cl_clean(as, (size_t)N * (K / 32) * 4);
    int g0 = w->dsp_r0 / 32, g1 = w->M / 32, per = (g1 - g0 + nw - 1) / nw;
    for (int i = 0; i < nw; i++) {
        volatile uint32_t *c = wk[i].ctl;
        int a0 = g0 + i * per, a1 = a0 + per > g1 ? g1 : a0 + per;
        if (a0 >= a1) { a0 = a1 = g1; }
        uint32_t seq = c[0] + 1;
        uint32_t a[14] = { (uint32_t)((uint8_t *)w->dsp - arena), w->M, K, N, act_off, 0, xs_off, t_off, seq, 0, a0, a1, (uint32_t)hv_pf, (uint32_t)i };
        for (int k = 0; k < 14; k++) c[2 + k] = a[k];
        c[1] = a0 < a1 ? 1 : 0;
        __asm__ volatile("dmb ish" ::: "memory");
        c[0] = seq;
        cl_clean(c, 128);
        hj.g[i][0] = a0; hj.g[i][1] = a1; hj.seq[i] = seq;
        if (!__atomic_load_n(&wk[i].alive, __ATOMIC_ACQUIRE)) wk_start(&wk[i]);
    }
    hj.w = w; hj.x = x; hj.y = y; hj.ldy = ldy; hj.scale = scale; hv_busy = 1;
    *r_cpu = w->dsp_r0;
    struct timespec t1; clock_gettime(CLOCK_MONOTONIC, &t1);
    hv_t_post += (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    return 1000;
}

// f32 scales for one 32-row group, same arithmetic as the CPU Q4S kernel: acc = fma(acc, float(s), d * xd) over the
// 256-blocks in order, then * scale (the CPU's sums carry the nibbles as w * 16 and its scale as d / 16: same products)
#include <arm_neon.h>
static void hv_epilogue(int rg) {
    const Mat *w = hj.w; int N = hj.x->N, nb = w->K / 256;
    const int32_t *T = (const int32_t *)(arena + t_off) + (size_t)rg * nb * N * 32;
    const uint8_t *g0 = (const uint8_t *)w->dsp + (size_t)rg * nb * 4480;
    cl_civac(T, (size_t)nb * N * 128);
    for (int n = 0; n < N; n++) {
        float32x4_t acc[8]; for (int k = 0; k < 8; k++) acc[k] = vdupq_n_f32(0);
        const float *xd = hj.x->d[n];
        for (int b = 0; b < nb; b++) {
            const float *d = (const float *)(g0 + (size_t)b * 4480); const int32_t *t = T + ((size_t)b * N + n) * 32;
            for (int k = 0; k < 8; k++)
                acc[k] = vfmaq_f32(acc[k], vcvtq_f32_s32(vld1q_s32(t + 4 * k)), vmulq_n_f32(vld1q_f32(d + 4 * k), xd[b]));
        }
        float *yo = hj.y + (size_t)n * hj.ldy + rg * 32;
        for (int k = 0; k < 8; k++) vst1q_f32(yo + 4 * k, vmulq_n_f32(acc[k], hj.scale));
    }
}

void nord_dsp_wait(int t) {
    if (t != 1000 || !hv_busy) return;
    struct timespec t0; clock_gettime(CLOCK_MONOTONIC, &t0);
    int next[NWMAX], left = 0;
    for (int i = 0; i < nw; i++) { next[i] = hj.g[i][0]; left += hj.g[i][1] - hj.g[i][0]; }
    long spin = 0;
    while (left > 0) {
        int got = 0;
        for (int i = 0; i < nw; i++) {
            if (next[i] >= hj.g[i][1]) continue;
            volatile uint32_t *c = wk[i].ctl;
            cl_civac(c + 32, 32);
            uint32_t v = c[35];
            if (v >> 16 != (hj.seq[i] & 0xffff)) continue;
            while (next[i] < hj.g[i][0] + (int)(v & 0xffff)) { hv_epilogue(next[i]++); left--; got = 1; }
        }
        if (!got && (++spin & 1023) == 0)
            for (int i = 0; i < nw; i++)
                if (next[i] < hj.g[i][1] && !__atomic_load_n(&wk[i].alive, __ATOMIC_ACQUIRE)) {   // idled out before seeing the job
                    volatile uint32_t *c = wk[i].ctl; cl_civac(c + 32, 32);
                    if (wk[i].err || c[33]) { fprintf(stderr, "hvx: worker %d failed 0x%x status 0x%x\n", i, wk[i].err, c[33]); exit(1); }
                    wk_start(&wk[i]);
                }
    }
    for (int i = 0; i < nw; i++) {   // the done word follows the last progress word; also picks up job status
        volatile uint32_t *c = wk[i].ctl;
        for (;;) { cl_civac(c + 32, 32); if (c[32] == hj.seq[i]) break; }
        if (c[33]) { fprintf(stderr, "hvx: worker %d job status 0x%x\n", i, c[33]); exit(1); }
    }
    if (hv_check) {
        static int calls; static double worst;
        const Mat *w = hj.w; int N = hj.x->N, r0 = w->dsp_r0;
        float *ref = malloc((size_t)N * w->M * 4);
        mat_mul_rows(w, hj.x, ref, w->M, hj.scale, r0, w->M);
        double md = 0, mx = 0;
        for (int n = 0; n < N; n++) for (int r = r0; r < w->M; r++) {
            double a = ref[(size_t)n * w->M + r], b = hj.y[(size_t)n * hj.ldy + r];
            if (fabs(a - b) > md) md = fabs(a - b);
            if (fabs(a) > mx) mx = fabs(a);
        }
        free(ref);
        if (md > worst || calls < 3) fprintf(stderr, "hvx check: call %d N=%d max |cpu-hvx| %.3g (max |y| %.3g)\n", calls, N, md, mx);
        if (md > worst) worst = md;
        calls++;
    }
    hv_busy = 0; hv_jobs++;
    struct timespec t1; clock_gettime(CLOCK_MONOTONIC, &t1);
    hv_t_wait += (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
}
void nord_dsp_report(void) {
    if (hv_on && hv_jobs) fprintf(stderr, "hvx: %ld jobs, post %.3f ms/job, wait %.3f ms/job\n", hv_jobs, hv_t_post * 1e3 / hv_jobs, hv_t_wait * 1e3 / hv_jobs);
    hv_jobs = 0; hv_t_post = hv_t_wait = 0;
}
#else
void nord_dsp_setup(Model *m) { (void)m; if (getenv("NORD_HVX") && atoi(getenv("NORD_HVX"))) fprintf(stderr, "hvx: not in this build\n"); }
int nord_dsp_start(const Mat *w, const Act *x, float *y, int ldy, float scale, int *r_cpu) { (void)x; (void)y; (void)ldy; (void)scale; *r_cpu = w->M; return -1; }
void nord_dsp_wait(int t) { (void)t; }
void nord_dsp_report(void) {}
#endif
