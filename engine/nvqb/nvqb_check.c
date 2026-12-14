// phone check: nvq2_rows_batch (and the engine's mm_nvq2 for reference) on a real expert vs nvq_ref_batch.py, every N <= file N.
#include "nvqb_kernel.c"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static double relerr(const float *y, const float *yr, int n) { double e = 0, s = 0; for (int i = 0; i < n; i++) { e += (double)(y[i] - yr[i]) * (y[i] - yr[i]); s += (double)yr[i] * yr[i]; } return sqrt(e / s); }
int main(int argc, char **argv) {
    // argv[2] == "single": file from quant/nvq_ref.py (M, K, blob, xq, xd, y for one token); else nvq_ref_batch.py (M, K, N, ...)
    int single = argc > 2 && !strcmp(argv[2], "single");
    FILE *f = fopen(argv[1], "rb"); unsigned M, K, N = 1; if (!f || fread(&M, 4, 1, f) != 1 || fread(&K, 4, 1, f) != 1 || (!single && fread(&N, 4, 1, f) != 1)) return 1;
    size_t stride = 2 + K / 64 + K / 4, bpe = 512 + (size_t)M * stride;
    uint8_t *blob = aligned_alloc(64, (bpe + 63) & ~63ul); if (fread(blob, 1, bpe, f) != bpe) return 1;
    int8_t *xq = malloc((size_t)N * K); float *xd = malloc((size_t)N * (K / 256) * 4), *yr = malloc((size_t)N * M * 4), *y = malloc((size_t)N * M * 4);
    if (fread(xq, 1, (size_t)N * K, f) != (size_t)N * K || fread(xd, 4, (size_t)N * (K / 256), f) != (size_t)N * (K / 256) || fread(yr, 4, (size_t)N * M, f) != (size_t)N * M) return 1;
    Mat m = { NF_NVQ2, (int)M, (int)K, blob, stride };
    double worst = 0;
    for (int vv = 0; vv < 5; vv++) {   // (lane v2 | lane v1 | per-row pairs | rowquad pairs | lane v3)
        int lm = vv < 2 ? 3 : 17; nvqb_lane_min = lm; nvqb_lanev = vv == 1 ? 1 : vv == 4 ? 3 : 2; if (vv == 4) lm = 3, nvqb_lane_min = 3; nvqb_small = vv == 3;
        for (unsigned n = 1; n <= N; n++) {
            Act a; memset(&a, 0, sizeof a); a.type = ACT_Q8K; a.K = K; a.N = n;
            for (unsigned i = 0; i < n; i++) { a.q[i] = xq + (size_t)i * K; a.d[i] = xd + (size_t)i * (K / 256); }
            memset(y, 0, (size_t)N * M * 4);
            // odd row split exercises the scalar tail / unaligned start
            nvq2_rows_batch(&m, &a, y, M, 1.f, 0, 8); nvq2_rows_batch(&m, &a, y, M, 1.f, 8, M - 4);
            nvq2_rows_batch(&m, &a, y, M, 1.f, M - 4, M - 1); nvq2_rows_batch(&m, &a, y, M, 1.f, M - 1, M);
            double e = relerr(y, yr, n * M); if (e > worst) worst = e;
            printf("v%d lane_min=%2d N=%2u M=%u K=%u  rel L2 err %.2e   y[n-1][0] %f vs %f\n", vv, lm, n, M, K, e, y[(n - 1) * M], yr[(n - 1) * M]);
        }
    }
    printf("WORST %.2e %s\n", worst, worst < 1e-5 ? "PASS" : "FAIL");
    return worst < 1e-5 ? 0 : 1;
}
