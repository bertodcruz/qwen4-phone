// GPU offload glue (Adreno, ../gpuoff): verify passes with N >= NORD_GPU_NMIN send the last rows of selected X4
// matrices to the GPU while the CPU pool computes the rest.
//   NORD_GPU=1            enable (Android build only; anywhere else this is a no-op)
//   NORD_GPU_FRAC=0.2     share of rows on the GPU (rounded to 4)
//   NORD_GPU_NMIN=8       smallest verify width that uses the GPU (gpuoff bench: qkv loses at N=4, -17% at N=8)
//   NORD_GPU_MATS=qkv     comma list of: qkv, hcup, ssmout, wq
//   NORD_GPU_CPU=5        CPU the gpuoff submit thread is pinned to (-1: submit from the caller)
// Formats: NF_Q8X4 and NF_Q4X4 are registered as they are; NF_IQ4X4 (IQ4_NL) rows are converted exactly to a Q8X4
// copy (same d, int8 = kvalues[nibble]). Other formats (Q4S, Q4_1, ...) stay on the CPU.
#include "nord.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef NORD_GPU
#include "../gpuoff/gpuoff.h"
static const int8_t gg_kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
static int gg_on, gg_nmin = 8;

static void gg_reg(Mat *w, float frac, const char *name, int il) {
    if (!w->data || w->M < 64) return;
    int ng = ((int)(w->M * frac) + 3) & ~3, r0 = w->M - ng; if (ng <= 0) return;
    GpuMat *g = NULL;
    if (w->fmt == NF_Q8X4) g = gpu_mat_x4(GPU_Q8X4 | GPU_REPACK, w->data, w->M, w->K, w->stride, r0);
    else if (w->fmt == NF_Q4X4) g = gpu_mat_x4(GPU_Q4X4 | GPU_REPACK, w->data, w->M, w->K, w->stride, r0);
    else if (w->fmt == NF_IQ4X4) {   // exact IQ4_NL -> Q8X4 for the GPU rows; rows below r0 are never read
        const int nb = w->K / 32; const size_t st8 = (size_t)nb * 136;
        uint8_t *q8 = malloc(st8 * (w->M / 4)); if (!q8) return;
        for (int G = r0 / 4; G < w->M / 4; G++)
            for (int b = 0; b < nb; b++) {
                const uint8_t *s = w->data + (size_t)G * w->stride + (size_t)b * 72; uint8_t *o = q8 + (size_t)G * st8 + (size_t)b * 136;
                memcpy(o, s, 8);
                for (int r = 0; r < 4; r++)
                    for (int k = 0; k < 32; k++) {
                        uint8_t v = s[8 + 16 * ((k & 15) >> 2) + 4 * r + (k & 3)];
                        o[8 + 16 * (k >> 2) + 4 * r + (k & 3)] = (uint8_t)gg_kv[k < 16 ? (v & 15) : (v >> 4)];
                    }
            }
        g = gpu_mat_x4(GPU_Q8X4 | GPU_REPACK, q8, w->M, w->K, st8, r0);
        free(q8);   // GPU_REPACK keeps its own copy of the GPU rows
    }
    if (!g) { if (il == 0) fprintf(stderr, "gpu: %s fmt %d not offloadable\n", name, w->fmt); return; }
    w->gpu = g; w->gpu_r0 = r0;
}

void nord_gpu_setup(Model *m) {
    if (!getenv("NORD_GPU") || !atoi(getenv("NORD_GPU"))) return;
    int cpu = getenv("NORD_GPU_CPU") ? atoi(getenv("NORD_GPU_CPU")) : 5;
    if (gpu_init(cpu)) { fprintf(stderr, "gpu: OpenCL init failed, CPU only\n"); return; }
    float frac = getenv("NORD_GPU_FRAC") ? atof(getenv("NORD_GPU_FRAC")) : 0.2f;
    gg_nmin = getenv("NORD_GPU_NMIN") ? atoi(getenv("NORD_GPU_NMIN")) : 8;
    const char *ms = getenv("NORD_GPU_MATS") ? getenv("NORD_GPU_MATS") : "qkv";
    int n = 0;
    for (int il = 0; il < m->n_layer; il++) {
        Layer *L = &m->L[il];
        if (strstr(ms, "qkv")) gg_reg(&L->qkvz, frac, "qkv", il);
        if (strstr(ms, "hcup")) { gg_reg(&L->hc_attn_up, frac, "hc_attn_up", il); gg_reg(&L->hc_ffn_up, frac, "hc_ffn_up", il); }
        if (strstr(ms, "ssmout")) gg_reg(&L->ssm_out, frac, "ssm_out", il);
        if (strstr(ms, "wq")) gg_reg(&L->wq, frac, "wq", il);
        n += (L->qkvz.gpu != NULL) + (L->hc_attn_up.gpu != NULL) + (L->hc_ffn_up.gpu != NULL) + (L->ssm_out.gpu != NULL) + (L->wq.gpu != NULL);
    }
    gg_on = n > 0;
    fprintf(stderr, "gpu: %d matrices with %.0f%% of rows on the GPU at N >= %d (%s)\n", n, 100 * frac, gg_nmin, ms);
}
// Start the GPU part of a job; returns a ticket (or -1) and sets *r_cpu to the rows the CPU must still do.
int nord_gpu_start(const Mat *w, const Act *x, float *y, int ldy, float scale, int *r_cpu) {
    *r_cpu = w->M;
    if (!gg_on || !w->gpu || x->N < gg_nmin || x->N > NORD_MAXV || x->type != ACT_Q8) return -1;   // gpuoff kernels: N <= 16
    *r_cpu = w->gpu_r0;
    return gpu_gemm_async((GpuMat *)w->gpu, w->gpu_r0, w->M, x->q, x->d, x->N, y, ldy, scale);
}
void nord_gpu_wait(int t) { if (t >= 0) gpu_wait(t); }
#else
void nord_gpu_setup(Model *m) { (void)m; if (getenv("NORD_GPU") && atoi(getenv("NORD_GPU"))) fprintf(stderr, "gpu: not in this build\n"); }
int nord_gpu_start(const Mat *w, const Act *x, float *y, int ldy, float scale, int *r_cpu) { (void)x; (void)y; (void)ldy; (void)scale; *r_cpu = w->M; return -1; }
void nord_gpu_wait(int t) { (void)t; }
#endif
