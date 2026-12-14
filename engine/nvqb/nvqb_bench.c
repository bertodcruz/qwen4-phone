// MoE expert-layer bench on the phone: NVQ2 batched (nvq2_rows_batch) vs the engine's NVQ2 (mm_nvq2) vs Q2R (mm_q2r),
// the engine's kernels linked unchanged from ../nord/kernels.c, the engine's pool (pool.c) and its job split (run_mm rpu rule).
// One "layer pass" = gate+up for every routed expert in one pool_run, then down in a second pool_run (as layer_ffn).
// Expert shapes Qwen4-35B-A3B: gate/up 512x2048, down 2048x512. Experts rotate through NSLOT distinct buffers (cold caches).
// usage: nvqb_bench MODE N... (MODE: uni = 8 experts each with all N tokens; moe = N tokens x top-8 of 256, random routing)
//        env SEC (seconds per config, default 0.5), FMTS (default "nvqb,nvq,q2r"), LANEMIN
#include "nvqb_kernel.c"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static int NSLOT = 48; enum { MAXSLOT = 48, EMB = 2048, FF = 512, NE = 256, KU = 8 };
enum { F_NVQB, F_NVQ, F_Q2R };
static size_t mbytes(const Mat *w) { return NF_IS_X4(w->fmt) ? w->stride * (w->M / 4) : w->stride * w->M; }
static Mat mk(int fmt, int M, int K, uint32_t *seed) {
    Mat w = { fmt == F_Q2R ? NF_Q2R : NF_NVQ2, M, K, 0, 0 };
    size_t tot;
    if (fmt == F_Q2R) { w.stride = (size_t)(K / 64) * 80; tot = w.stride * (M / 4); }
    else { w.stride = 2 + K / 64 + K / 4; tot = 512 + w.stride * M; }
    w.data = aligned_alloc(64, (tot + 63) & ~63ul);
    for (size_t i = 0; i < tot; i++) { *seed = *seed * 1664525u + 1013904223u; w.data[i] = *seed >> 24; }
    if (fmt == F_Q2R) { for (size_t g = 0; g < (size_t)M / 4; g++) for (int b = 0; b < K / 64; b++) { __fp16 *dm = (__fp16 *)(w.data + g * w.stride + b * 80 + 64); for (int i = 0; i < 8; i++) dm[i] = i & 1 ? -0.02f : 0.01f; } }
    else { for (int i = 0; i < 512; i++) w.data[i] = (uint8_t)((int)(w.data[i] % 61) - 30); for (int r = 0; r < M; r++) { __fp16 h = 0.001f; memcpy(w.data + 512 + (size_t)r * w.stride, &h, 2); } }
    return w;
}
typedef struct { const Mat *m; const Act *x; float *y; int ldy, rpu, u0, fmt; } J;
typedef struct { J *j; int nj; } C;
static void unit(void *vc, int u, int tid) {
    (void)tid; C *c = vc; int k = 0; while (k + 1 < c->nj && c->j[k + 1].u0 <= u) k++;
    J *j = &c->j[k]; int r0 = (u - j->u0) * j->rpu, r1 = r0 + j->rpu; if (r1 > j->m->M) r1 = j->m->M;
    if (j->fmt == F_NVQB) nvq2_rows_batch(j->m, j->x, j->y, j->ldy, 1.f, r0, r1); else mat_mul_rows(j->m, j->x, j->y, j->ldy, 1.f, r0, r1);
}
static double runj(J *j, int nj) {
    int u = 0; double bytes = 0;
    for (int i = 0; i < nj; i++) {
        size_t rb = mbytes(j[i].m) / j[i].m->M; int rpu = (int)(32768 / rb); rpu = rpu < 4 ? 4 : rpu & ~3;
        int minu = 2 * pool_nthreads(); int cap = ((j[i].m->M / minu) + 3) & ~3; if (cap < 4) cap = 4; if (rpu > cap) rpu = cap;
        j[i].rpu = rpu; j[i].u0 = u; u += (j[i].m->M + rpu - 1) / rpu; bytes += mbytes(j[i].m);
    }
    C c = { j, nj }; pool_run(unit, &c, u); return bytes;
}
static uint32_t rs = 12345; static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
int main(int argc, char **argv) {
    int cpus[8] = { 7, 6, 0, 1, 2, 3, 4, 5 }, nc = 8; if (getenv("CPUS")) { nc = 0; for (char *p = getenv("CPUS"); *p; ) { cpus[nc++] = strtol(p, &p, 10); if (*p == ',') p++; } } pool_init(nc, cpus);
    double SEC = getenv("SEC") ? atof(getenv("SEC")) : 0.5; const char *FM = getenv("FMTS") ? getenv("FMTS") : "nvqb,nvq,q2r";
    if (getenv("LANEMIN")) nvqb_lane_min = atoi(getenv("LANEMIN")); if (getenv("LANEV")) nvqb_lanev = atoi(getenv("LANEV")); if (getenv("SMALL")) nvqb_small = atoi(getenv("SMALL")); int pfd = getenv("PF") ? atoi(getenv("PF")) : 1;
    int moe = !strcmp(argv[1], "moe");
    static Mat W[3][MAXSLOT][3]; if (getenv("SLOTS")) NSLOT = atoi(getenv("SLOTS")); uint32_t seed = 99;
    int use[3] = { 1, 1, !!strstr(FM, "q2r") };
    for (int f = 0; f < 3; f++) if (use[f]) {
        if (f == F_NVQ && use[F_NVQB]) { memcpy(W[F_NVQ], W[F_NVQB], sizeof W[0]); continue; }
        for (int s = 0; s < NSLOT; s++) { W[f][s][0] = mk(f, FF, EMB, &seed); W[f][s][1] = mk(f, FF, EMB, &seed); W[f][s][2] = mk(f, EMB, FF, &seed); }
    }
    // activations: MAXT tokens, Q8K and Q8B64, for K = EMB and K = FF
    static ActBuf ab[2][2][NORD_MAXT];
    for (int t = 0; t < 2; t++) for (int kk = 0; kk < 2; kk++) for (int n = 0; n < NORD_MAXT; n++) {
        int K = kk ? FF : EMB; ActBuf *b = &ab[t][kk][n]; b->K = K; b->q = aligned_alloc(64, K); b->d = malloc(K / 32 * 4); b->s = malloc(K / 32 * 4); b->f = malloc(K * 4);
        float *xf = malloc(K * 4); for (int i = 0; i < K; i++) xf[i] = sinf(i * 0.37f + n) * (1 + (i % 97 == 0) * 4); act_quant(t ? ACT_Q8B64 : ACT_Q8K, xf, K, b); free(xf);
    }
    float *Y = malloc((size_t)KU * NORD_MAXT * NORD_MAXT * EMB * 4 * 3);
    printf("slots=%d ", NSLOT); printf("mode=%s threads=%d  (us/et = microseconds per expert-token: one token through one expert's gate+up+down; best of %d interleaved rounds)\n", argv[1], pool_nthreads(), 6);
    // variants: name, fmt, lane version (nvqb only), small-N path
    struct { const char *nm; int f, lv, sm; } V[] = { { "nvqb", F_NVQB, 3, 0 }, { "nvqb-l2", F_NVQB, 2, 0 }, { "nvqb-rq", F_NVQB, 3, 1 }, { "nvqb-np", F_NVQB, 3, 0 }, { "nvq", F_NVQ, 0, 0 }, { "q2r", F_Q2R, 0, 0 } };
    int nv = 0, vi[8]; { char buf[256]; snprintf(buf, sizeof buf, "%s", FM); for (char *t = strtok(buf, ","); t; t = strtok(NULL, ",")) for (int i = 0; i < 6; i++) if (!strcmp(t, V[i].nm)) vi[nv++] = i; }
    const int R = 6;
    for (int ai = 2; ai < argc; ai++) {
        int N = atoi(argv[ai]); double best[8], bgb[8], bpass[8], tpe[8]; for (int i = 0; i < nv; i++) best[i] = 1e30;
        for (int rd = -1; rd < R; rd++) for (int k = 0; k < nv; k++) {
            int f = V[vi[k]].f; nvqb_lanev = V[vi[k]].lv; nvqb_small = V[vi[k]].sm; nvqb_pf = strcmp(V[vi[k]].nm, "nvqb-np") ? pfd : 0;
            int at = f == F_Q2R ? 1 : 0; static int slot = 0; double tt = 0, bytes = 0, et = 0, uexp = 0; int it = 0;
            double t0 = now_sec();
            for (;;) {
                int U = 0, ue[KU * NORD_MAXT], un[KU * NORD_MAXT], ut[KU * NORD_MAXT][NORD_MAXT];
                if (!moe) { U = KU; for (int u = 0; u < U; u++) { un[u] = N; for (int n = 0; n < N; n++) ut[u][n] = n; } }
                else for (int n = 0; n < N; n++) { int sel[KU]; for (int kk = 0; kk < KU; kk++) { int e, dup; do { e = rnd() % NE; dup = 0; for (int q = 0; q < kk; q++) dup |= sel[q] == e; } while (dup); sel[kk] = e;
                        int u = 0; while (u < U && ue[u] != e) u++; if (u == U) { ue[U] = e; un[U] = 0; U++; } ut[u][un[u]++] = n; } }
                static Act ax[KU * NORD_MAXT], ah[KU * NORD_MAXT]; J jg[2 * KU * NORD_MAXT]; int nj = 0; int s0 = slot;
                double tb = now_sec();
                for (int u = 0; u < U; u++) {
                    Act *a = &ax[u], *h = &ah[u]; memset(a, 0, sizeof *a); memset(h, 0, sizeof *h);
                    a->type = h->type = at ? ACT_Q8B64 : ACT_Q8K; a->K = EMB; h->K = FF; a->N = h->N = un[u];
                    for (int i = 0; i < un[u]; i++) { int t = ut[u][i]; ActBuf *b = &ab[at][0][t], *c = &ab[at][1][t];
                        a->q[i] = b->q; a->d[i] = b->d; a->s[i] = b->s; h->q[i] = c->q; h->d[i] = c->d; h->s[i] = c->s; }
                    Mat *w = W[f][(s0 + u) % NSLOT];
                    jg[nj++] = (J){ &w[0], a, Y + (size_t)(2 * u) * NORD_MAXT * FF, FF, 0, 0, f };
                    jg[nj++] = (J){ &w[1], a, Y + (size_t)(2 * u + 1) * NORD_MAXT * FF, FF, 0, 0, f };
                }
                double by = runj(jg, nj); int nd = 0; J jd[KU * NORD_MAXT];
                for (int u = 0; u < U; u++) jd[nd++] = (J){ &W[f][(s0 + u) % NSLOT][2], &ah[u], Y + (size_t)(2 * KU * NORD_MAXT + u) * NORD_MAXT * EMB, EMB, 0, 0, f };
                by += runj(jd, nd); slot = (s0 + U) % NSLOT;
                double te = now_sec();
                tt += te - tb; bytes += by; for (int u = 0; u < U; u++) et += un[u]; uexp += U; it++;
                if (te - t0 > SEC / R) break;
            }
            if (rd >= 0 && tt / et < best[k]) { best[k] = tt / et; bgb[k] = bytes / tt / 1e9; bpass[k] = tt / it * 1e3; tpe[k] = et / uexp; }
        }
        for (int k = 0; k < nv; k++)
            printf("N=%2d %-8s %6.2f GB/s  %7.3f ms/pass  %6.1f us/et  (%.2f tok/expert)\n", N, V[vi[k]].nm, bgb[k], bpass[k], best[k] * 1e6, tpe[k]);
    }
    return 0;
}
