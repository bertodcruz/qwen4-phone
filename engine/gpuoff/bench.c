// gpuoff bench: correctness, GPU-alone tuning, CPU+GPU concurrent split sweeps, and an hc pass simulation.
// Links the engine's own kernels.c/pool.c (read-only) so the CPU side is exactly what nord runs.
//   bench check
//   bench gpu  <shape> <N> [reps]          shapes: di (260x8192) up (8192x256) qkv (12288x2048) o (2048x4096)
//   bench conc <shape> <N> [ion=1]         CPU alone vs CPU+GPU at several GPU row fractions
//   bench pass <N> <layers> <f_di> <f_up>  hc chain (di,up,di,up per layer), CPU alone vs split
#define _GNU_SOURCE
#include "gpuoff.h"
#include "nord.h"
#include <math.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint32_t rs = 1234567; static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static int ION = 1;
static void *xalloc(size_t n) { void *p = ION ? gpu_alloc(n) : NULL; if (!p) { if (posix_memalign(&p, 128, n)) exit(1); } return p; }

typedef struct { const char *name; int M, K, q4; } Shape;
// engine shapes: hc down|inject and hc up (Q8_0), linear-attn qkvz / out (Q4_0), and a 32k-row slice of the Q4_0 output head
static const Shape SH[] = { { "di", 260, 8192, 0 }, { "up", 8192, 256, 0 }, { "qkv", 12288, 2048, 1 }, { "o", 2048, 4096, 1 },
                            { "head", 32768, 2048, 1 }, { "qkv8", 12288, 2048, 0 } };
enum { NSH = 6 };
static Shape shape(const char *s) { for (int i = 0; i < NSH; i++) if (!strcmp(SH[i].name, s)) return SH[i]; fprintf(stderr, "shape?\n"); exit(1); }

static Mat mkmat(int M, int K, int q4) {
    Mat m = { 0 }; m.fmt = q4 ? NF_Q4X4 : NF_Q8X4; m.M = M; m.K = K; const int bb = q4 ? 72 : 136; m.stride = (size_t)(K / 32) * bb;
    m.data = xalloc(m.stride * (M / 4));
    for (int g = 0; g < M / 4; g++) for (int b = 0; b < K / 32; b++) {
        uint8_t *o = m.data + (size_t)g * m.stride + (size_t)b * bb;
        for (int r = 0; r < 4; r++) { uint16_t h = f32_to_fp16(0.002f + 0.0001f * (rnd() % 100)); memcpy(o + 2 * r, &h, 2); }
        for (int i = 0; i < bb - 8; i++) o[8 + i] = q4 ? (uint8_t)rnd() : (uint8_t)((int)(rnd() % 255) - 127);
    }
    return m;
}
static GpuMat *gmat(const Mat *m, int row0) { return gpu_mat_x4(m->fmt == NF_Q4X4 ? GPU_Q4X4 : GPU_Q8X4, m->data, m->M, m->K, m->stride, row0); }
typedef struct { int8_t *q[16]; float *d[16]; Act a; } XS;
static void mkx(XS *x, int K, int N) {
    memset(x, 0, sizeof *x); x->a.type = ACT_Q8; x->a.K = K; x->a.N = N;
    for (int n = 0; n < 16; n++) {
        x->q[n] = xalloc(K); x->d[n] = xalloc(K / 32 * 4);
        for (int k = 0; k < K; k++) x->q[n][k] = (int8_t)((int)(rnd() % 255) - 127);
        for (int b = 0; b < K / 32; b++) x->d[n][b] = 0.01f + 0.001f * (rnd() % 10);
        x->a.q[n] = x->q[n]; x->a.d[n] = x->d[n]; x->a.s[n] = x->d[n];
    }
}
static double ref(const Mat *m, const XS *x, int r, int n) {
    const int q4 = m->fmt == NF_Q4X4, bb = q4 ? 72 : 136; const uint8_t *g = m->data + (size_t)(r / 4) * m->stride; double s = 0;
    for (int b = 0; b < m->K / 32; b++) { const uint8_t *o = g + (size_t)b * bb; uint16_t h; memcpy(&h, o + 2 * (r & 3), 2); long t = 0;
        for (int k = 0; k < 32; k++) {
            int w;
            if (q4) { uint8_t v = o[8 + 16 * ((k & 15) >> 2) + 4 * (r & 3) + (k & 3)]; w = k < 16 ? (int8_t)(uint8_t)(v << 4) >> 4 : (int8_t)v >> 4; }
            else w = (int8_t)o[8 + 16 * (k >> 2) + 4 * (r & 3) + (k & 3)];
            t += (long)w * x->q[n][32 * b + k]; }
        s += (double)fp16_to_f32(h) * x->d[n][b] * t; }
    return s;
}

// ---- CPU side: the engine's own mat_mul_rows over the pool (same unit sizing as forward.c run_mm)
typedef struct { const Mat *m; const Act *x; float *y; int ldy; int rpu, r1; } CJ;
static void cunit(void *c, int u, int tid) { (void)tid; CJ *j = c; int r0 = u * j->rpu, r1 = r0 + j->rpu; if (r1 > j->r1) r1 = j->r1; mat_mul_rows(j->m, j->x, j->y, j->ldy, 1.0f, r0, r1); }
static void cpu_rows(const Mat *m, const Act *x, float *y, int ldy, int r1) {
    if (r1 <= 0) return;
    size_t rb = m->stride / 4; int rpu = (int)(32768 / rb); rpu = rpu < 4 ? 4 : rpu & ~3;
    int minu = 2 * pool_nthreads(), cap = ((r1 / minu) + 3) & ~3; if (cap < 4) cap = 4; if (rpu > cap) rpu = cap;
    CJ j = { m, x, y, ldy, rpu, r1 }; pool_run(cunit, &j, (r1 + rpu - 1) / rpu);
}

static int CPUS[] = { 7, 6, 0, 1, 2, 3 };

static void check(void) {
    int Ns[] = { 1, 3, 4, 8, 13, 16 }; int fails = 0;
    for (int si = 0; si < NSH; si++) {
        Shape s = SH[si]; if (!strcmp(s.name, "head")) continue; Mat m = mkmat(s.M, s.K, s.q4); XS x; mkx(&x, s.K, 16);
        float *y = xalloc((size_t)16 * s.M * 4); float *y2 = malloc((size_t)16 * s.M * 4);
        int r0 = (s.M / 3) & ~15; GpuMat *gm = gmat(&m, r0);
        int cfg[][2] = { { 0, 0 }, { 1, 0 }, { 4, 0 }, { 8, 0 }, { 16, 0 }, { 4, 8 }, { 8, 32 }, { 16, 16 }, { 8, 128 } };
        const int ncfg = getenv("QUICK") ? 1 : 9; for (int ci = 0; ci < ncfg; ci++) for (int ni = 0; ni < 6; ni++) {
            int N = Ns[ni]; gpu_force_kernel(cfg[ci][0], cfg[ci][1]);
            for (int pass = 0; pass < 2; pass++) {   // pass 0: y in gpu memory (in place); pass 1: staged
                float *yy = pass ? y2 : y; memset(yy, 0, (size_t)16 * s.M * 4);
                int t = gpu_gemm_async(gm, r0, s.M, (const int8_t *const *)x.q, (const float *const *)x.d, N, yy, s.M, 1.0f); gpu_wait(t);
                double md = 0, ss = 0; int cnt = 0; for (int n = 0; n < N; n++) for (int r = r0; r < s.M; r += 7) {
                    double rf = ref(&m, &x, r, n), e = fabs(yy[(size_t)n * s.M + r] - rf); ss += rf * rf; cnt++; if (e > md) md = e; }
                double me = md / sqrt(ss / cnt);   // max abs error relative to the rms output
                if (getenv("VERB") && me > 1e-4) { int shown = 0; for (int n = 0; n < N && shown < 6; n++) for (int r = r0; r < s.M && shown < 6; r++) { double rf = ref(&m, &x, r, n); if (fabs(yy[(size_t)n * s.M + r] - rf) > 1e-3 * sqrt(ss / cnt)) { printf("    n=%d r=%d got %g want %g\n", n, r, yy[(size_t)n * s.M + r], rf); shown++; } } }
                double z = 0; for (int n = 0; n < N; n++) for (int r = 0; r < r0; r++) z += fabs(yy[(size_t)n * s.M + r]);
                if (getenv("VERB") && !pass && N == 8) printf("  %s nt=%d sk=%d N=%d err %.2e\n", s.name, cfg[ci][0], cfg[ci][1], N, me);
                if (me > 1e-4 || z != 0) { fails++; printf("FAIL %s nt=%d sk=%d N=%d %s: relerr %.2e, rows outside range touched %g\n", s.name, cfg[ci][0], cfg[ci][1], N, pass ? "staged" : "inplace", me, z); }
            }
        }
        if (!strcmp(s.name, "up")) {   // row repeats: rows [r, r+64) of each of the 4 streams (rstride 2048)
            for (int pass = 0; pass < 2; pass++) { float *yy = pass ? y2 : y; memset(yy, 0, (size_t)16 * s.M * 4); int N = 8;
                int t = gpu_gemm_async_rep(gm, 2048 + 64 + 1024, 2048 + 128 + 1024, 3, 2048, (const int8_t *const *)x.q, (const float *const *)x.d, N, yy, s.M, 0.5f); gpu_wait(t);
                double md = 0, ss = 0; int bad = 0;
                for (int n = 0; n < N; n++) for (int r = 0; r < s.M; r++) { int in = r >= 2048 && (r % 2048) >= 64 + 1024 && (r % 2048) < 128 + 1024;
                    double rf = in ? 0.5 * ref(&m, &x, r, n) : 0; if (!in && yy[(size_t)n * s.M + r] != 0) bad++; if (in) { ss += rf * rf; if (fabs(yy[(size_t)n * s.M + r] - rf) > md) md = fabs(yy[(size_t)n * s.M + r] - rf); } }
                double me = md / sqrt(ss / (N * 3 * 64)); if (me > 1e-4 || bad) { fails++; printf("FAIL rep %s: err %.2e, %d stray writes\n", pass ? "staged" : "inplace", me, bad); } } }
        // cpu kernel vs reference too (sanity for the comparison)
        Act a = x.a; a.N = 8; mat_mul_rows(&m, &a, y2, s.M, 1.0f, 0, 16); double me = 0;
        for (int n = 0; n < 8; n++) for (int r = 0; r < 16; r++) { double rf = ref(&m, &x, r, n), e = fabs(y2[(size_t)n * s.M + r] - rf) / (fabs(rf) + 1e-3); if (e > me) me = e; }
        printf("%s %dx%d checked (cpu kernel relerr %.1e)\n", s.name, s.M, s.K, me);
    }
    gpu_force_kernel(0, 0);
    printf(fails ? "check: %d FAILURES\n" : "check: all ok\n", fails);
}

enum { NM = 12 };   // distinct matrices cycled so weights come from DRAM, not cache
static void gpu_alone(Shape s, int N, int reps) {
    Mat m[NM]; GpuMat *gm[NM]; XS x; mkx(&x, s.K, N);
    for (int i = 0; i < NM; i++) { m[i] = mkmat(s.M, s.K, s.q4); gm[i] = gmat(&m[i], 0); }
    float *y = xalloc((size_t)16 * s.M * 4);
    int nts[] = { 1, 2, 4, 8, 16 }, sks[] = { 0, 4, 8, 16, 32, 64, 128 };
    for (int a = 0; a < 5; a++) for (int b = 0; b < 7; b++) {
        int nt = nts[a], sk = sks[b]; if (nt > N && nt > 1 && nts[a - 1] >= N) continue; if (sk > s.K / 32) continue;
        if (getenv("ONLY_NT") && !strstr(getenv("ONLY_NT"), (char[]){ "0124816"[0], 0 }) && 0) continue;
        if (getenv("ONLY_NT")) { char b2[8]; snprintf(b2, sizeof b2, ",%d,", nt); char l[64]; snprintf(l, sizeof l, ",%s,", getenv("ONLY_NT")); if (!strstr(l, b2)) continue; }
        if (getenv("ONLY_SK")) { char b2[8]; snprintf(b2, sizeof b2, ",%d,", sk); char l[64]; snprintf(l, sizeof l, ",%s,", getenv("ONLY_SK")); if (!strstr(l, b2)) continue; }
        gpu_force_kernel(nt, sk);
        for (int i = 0; i < 4; i++) gpu_wait(gpu_gemm_async(gm[i % NM], 0, s.M, (const int8_t *const *)x.q, (const float *const *)x.d, N, y, s.M, 1.0f));
        double t0 = now(); GpuStats st; gpu_stats(NULL, 1);
        for (int i = 0; i < reps; i++) gpu_wait(gpu_gemm_async(gm[i % NM], 0, s.M, (const int8_t *const *)x.q, (const float *const *)x.d, N, y, s.M, 1.0f));
        double us = (now() - t0) / reps * 1e6; gpu_stats(&st, 1);
        double ops = 2.0 * s.M * s.K * N;
        printf("gpu %-3s N=%2d nt=%2d sk=%3d  %7.1f us/call  %6.1f GOP/s  (post->submitted %.1f us, kernel %.1f us)\n", s.name, N, nt, sk, us, ops / us * 1e-3, st.submit_us / st.jobs, st.kernel_us / st.jobs);
        fflush(stdout);
    }
    gpu_force_kernel(0, 0);
}

static void conc(Shape s, int N) {
    Mat m[NM]; GpuMat *gm[NM]; XS x; mkx(&x, s.K, N); x.a.N = N;
    for (int i = 0; i < NM; i++) { m[i] = mkmat(s.M, s.K, s.q4); gm[i] = gmat(&m[i], 0); }
    float *y = xalloc((size_t)16 * s.M * 4);
    double fr[] = { 0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6 }; double base = 0;
    int reps = (int)(0.25 / (2.0 * s.M * s.K * N / 100e9)); if (reps < 24) reps = 24; if (reps > 2000) reps = 2000;
    for (int fi = 0; fi < 11; fi++) {
        int c = (int)(s.M * (1 - fr[fi])) & ~15; if (fr[fi] == 0) c = s.M;
        for (int i = 0; i < 6; i++) { int t = c < s.M ? gpu_gemm_async(gm[i % NM], c, s.M, (const int8_t *const *)x.q, (const float *const *)x.d, N, y, s.M, 1.0f) : 0; cpu_rows(&m[i % NM], &x.a, y, s.M, c); gpu_wait(t); }
        double tc = 0, tg = 0; GpuStats st; gpu_stats(NULL, 1); double t0 = now();
        for (int i = 0; i < reps; i++) {
            double a = now();
            int t = c < s.M ? gpu_gemm_async(gm[i % NM], c, s.M, (const int8_t *const *)x.q, (const float *const *)x.d, N, y, s.M, 1.0f) : 0;
            cpu_rows(&m[i % NM], &x.a, y, s.M, c); double b = now(); gpu_wait(t); double e = now(); tc += b - a; tg += e - b;
        }
        double us = (now() - t0) / reps * 1e6; gpu_stats(&st, 1); if (fi == 0) base = us;
        printf("conc %-3s N=%2d gpu rows %5d (%4.0f%%)  %8.1f us/matmul  (%+.1f%% vs cpu)  cpu part %7.1f us, extra wait %6.1f us, gpu post->sub %5.1f us\n",
               s.name, N, s.M - c, 100.0 * (s.M - c) / s.M, us, 100 * (us / base - 1), tc / reps * 1e6, tg / reps * 1e6, st.jobs ? st.submit_us / st.jobs : 0);
        fflush(stdout);
    }
}

// hc chain: per layer di, up, di, up (distinct weights), CPU-only vs split with GPU fractions f_di, f_up
static void pass_sim(int N, int L, double fdi, double fup, int reps) {
    Shape sd = shape("di"), su = shape("up"); int nm = 4 * L;
    Mat *m = malloc(sizeof(Mat) * nm); GpuMat **gm = malloc(sizeof(void *) * nm);
    XS xd, xu; mkx(&xd, sd.K, N); mkx(&xu, su.K, N); xd.a.N = N; xu.a.N = N;
    for (int i = 0; i < nm; i++) { Shape s = (i & 1) ? su : sd; m[i] = mkmat(s.M, s.K, s.q4); gm[i] = gmat(&m[i], 0); }
    float *y = xalloc((size_t)16 * 8192 * 4);
    for (int mode = 0; mode < 2; mode++) {
        double best = 1e9;
        for (int r = 0; r < reps; r++) {
            double t0 = now();
            for (int i = 0; i < nm; i++) {
                Shape s = (i & 1) ? su : sd; double f = mode ? ((i & 1) ? fup : fdi) : 0; XS *x = (i & 1) ? &xu : &xd;
                int c = f > 0 ? (int)(s.M * (1 - f)) & ~15 : s.M;
                int t = c < s.M ? gpu_gemm_async(gm[i], c, s.M, (const int8_t *const *)x->q, (const float *const *)x->d, N, y, s.M, 1.0f) : 0;
                cpu_rows(&m[i], &x->a, y, s.M, c); gpu_wait(t);
            }
            double dt = now() - t0; if (dt < best) best = dt;
        }
        printf("pass N=%2d L=%d %s: %.2f ms for %d hc matmuls -> %.2f ms per 40-layer pass\n", N, L, mode ? "cpu+gpu" : "cpu    ", best * 1e3, nm, best * 1e3 * 40 / L);
        fflush(stdout);
    }
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (argc < 2) { fprintf(stderr, "see header\n"); return 1; }
    int drv = getenv("DRV") ? atoi(getenv("DRV")) : 4; if (getenv("ION")) ION = atoi(getenv("ION"));
    if (gpu_init(drv)) { fprintf(stderr, "gpu_init failed\n"); return 1; }
    pool_init(6, CPUS);
    if (!strcmp(argv[1], "check")) check();
    else if (!strcmp(argv[1], "gpu")) gpu_alone(shape(argv[2]), atoi(argv[3]), argc > 4 ? atoi(argv[4]) : 100);
    else if (!strcmp(argv[1], "conc")) conc(shape(argv[2]), atoi(argv[3]));
    else if (!strcmp(argv[1], "pass")) pass_sim(atoi(argv[2]), atoi(argv[3]), atof(argv[4]), atof(argv[5]), argc > 6 ? atoi(argv[6]) : 5);
    gpu_shutdown();
    return 0;
}
