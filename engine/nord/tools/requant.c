// Requantize MoE experts from the Q8_0 source into nord's decode-cheap Q2R / Q3R layouts (imatrix-weighted).
//   requant SRC_Q8.gguf IMATRIX.gguf TARGET.gguf OUT.gguf GATEUP_BITS DOWN_BITS
// TARGET is the nord gguf whose experts we replace: its routers say which source experts it kept (matched row by row).
// OUT holds only blk.N.ffn_{gate,up,down}_exps.weight, already 4-row interleaved:
//   per (4-row group, 64-wide block): 4 x qbytes (Q2R 16 B, Q3R 24 B) then d0 m0 d1 m1 d2 m2 d3 m3 (fp16); w = d*q + m
#include "../nord.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

static const GTensor *TT(const GGUF *g, const char *fmt, int il) {
    char n[160]; snprintf(n, sizeof n, fmt, il); const GTensor *t = gguf_find(g, n);
    if (!t) { fprintf(stderr, "missing %s\n", n); exit(1); }
    return t;
}

// weighted affine fit of 64 values to [0, nq]: returns d, m, codes
static void fit_block(const float *x, const float *w, int nq, float *pd, float *pm, uint8_t *L) {
    float mn = x[0], mx = x[0];
    for (int i = 1; i < 64; i++) { mn = fminf(mn, x[i]); mx = fmaxf(mx, x[i]); }
    if (mx - mn < 1e-12f) { *pd = 0; *pm = mn; memset(L, 0, 64); return; }
    float best = INFINITY, bd = (mx - mn) / nq, bm = mn; uint8_t Lt[64];
    for (int is = 0; is <= 36; is++) {
        float iscale = (-0.9f + 0.05f * is + nq) / (mx - mn);
        double sw = 0, sx = 0, sl = 0, sl2 = 0, sxl = 0;
        for (int i = 0; i < 64; i++) {
            int l = (int)lrintf(iscale * (x[i] - mn)); l = l < 0 ? 0 : l > nq ? nq : l; Lt[i] = l;
            sw += w[i]; sx += w[i] * x[i]; sl += w[i] * l; sl2 += w[i] * l * l; sxl += w[i] * x[i] * l;
        }
        double D = sw * sl2 - sl * sl; if (D <= 0) continue;
        float d = (float)((sw * sxl - sx * sl) / D), m = (float)((sl2 * sx - sl * sxl) / D);
        // fp16 storage, then re-assign codes to the stored d, m
        d = fp16_to_f32(f32_to_fp16(d)); m = fp16_to_f32(f32_to_fp16(m));
        double err = 0;
        for (int i = 0; i < 64; i++) {
            int l = d ? (int)lrintf((x[i] - m) / d) : 0; l = l < 0 ? 0 : l > nq ? nq : l; Lt[i] = l;
            float e = d * l + m - x[i]; err += w[i] * e * e;
        }
        if (err < best) { best = err; bd = d; bm = m; memcpy(L, Lt, 64); }
    }
    *pd = bd; *pm = bm;
}

// quantize one expert matrix (M rows x K) into dst (interleaved)
static void quant_mat(const float *W, int M, int K, const float *imp, int bits, uint8_t *dst) {
    const int nq = (1 << bits) - 1, qb = bits == 2 ? 16 : 24, BB = 4 * qb + 16, nb = K / 64;
    for (int g = 0; g < M / 4; g++)
        for (int r = 0; r < 4; r++) {
            const float *x = W + (size_t)(4 * g + r) * K;
            double s2 = 0; for (int i = 0; i < K; i++) s2 += x[i] * x[i];
            float sigma2 = (float)(2 * s2 / K);
            for (int b = 0; b < nb; b++) {
                float w[64]; uint8_t L[64]; float d, m;
                for (int i = 0; i < 64; i++) { float xi = x[b * 64 + i]; w[i] = (imp ? imp[b * 64 + i] : 1.f) * sqrtf(sigma2 + xi * xi) + 1e-12f; }
                fit_block(x + b * 64, w, nq, &d, &m, L);
                uint8_t *o = dst + ((size_t)g * nb + b) * BB;
                uint8_t *q = o + r * qb;
                memset(q, 0, qb);
                for (int k = 0; k < 4; k++)
                    for (int j = 0; j < 16; j++) {
                        int v = L[k * 16 + j];
                        q[j] |= (v & 3) << (2 * k);
                        if (bits == 3) q[16 + (j & 7)] |= ((v >> 2) & 1) << (2 * k + (j >> 3));
                    }
                uint16_t hd = f32_to_fp16(d), hm = f32_to_fp16(m);
                memcpy(o + 4 * qb + 4 * r, &hd, 2); memcpy(o + 4 * qb + 4 * r + 2, &hm, 2);
            }
        }
}

int main(int argc, char **argv) {
    if (argc < 7) { fprintf(stderr, "usage: requant SRC IMATRIX TARGET OUT GATEUP_BITS DOWN_BITS\n"); return 1; }
    GGUF src, imx, tgt;
    if (gguf_open(&src, argv[1]) || gguf_open(&imx, argv[2]) || gguf_open(&tgt, argv[3])) return 1;
    int bits_gu = atoi(argv[5]), bits_dn = atoi(argv[6]);
    int n_layer = gguf_u32(&tgt, "qwen4exp.block_count", 40), l0 = getenv("REQ_L0") ? atoi(getenv("REQ_L0")) : 0;   // REQ_L0=40, REQ_L1=41: the MTP layer
    if (getenv("REQ_L1")) n_layer = atoi(getenv("REQ_L1"));
    FILE *f = fopen(argv[4], "wb");
    // header: we know all shapes up front
    const char *kinds_all[3] = { "gate", "up", "down" }, *kinds[3]; int nk = 0;
    const char *only = getenv("REQ_KINDS");   // e.g. "down": write only those matrices
    for (int k = 0; k < 3; k++) if (!only || strstr(only, kinds_all[k])) kinds[nk++] = kinds_all[k];
    int n_t = (n_layer - l0) * nk;
    typedef struct { char name[96]; int64_t ne[3]; int type; size_t nbytes; } OT;
    OT *ot = calloc(n_t, sizeof(OT));
    int *keep = malloc(sizeof(int) * 512 * n_layer); int n_keep = 0;
    for (int il = l0; il < n_layer; il++) {
        const GTensor *rt = TT(&tgt, "blk.%d.ffn_gate_inp.weight", il), *rs = TT(&src, "blk.%d.ffn_gate_inp.weight", il);
        int E = rt->ne[1], ES = rs->ne[1], K = rt->ne[0]; n_keep = E;
        for (int e = 0; e < E; e++) {   // nearest source router row
            const float *a = (const float *)rt->data + (size_t)e * K; int best = -1; double bd = 1e30;
            for (int s = 0; s < ES; s++) {
                const float *b = (const float *)rs->data + (size_t)s * K; double d = 0;
                for (int i = 0; i < K; i++) { double t = a[i] - b[i]; d += t * t; }
                if (d < bd) { bd = d; best = s; }
            }
            keep[il * 512 + e] = best;
            if (bd > 1e-6) fprintf(stderr, "layer %d expert %d: router match distance %g\n", il, e, bd);
        }
        for (int k = 0; k < nk; k++) {
            char n[96]; snprintf(n, sizeof n, "blk.%d.ffn_%s_exps.weight", il, kinds[k]);
            const GTensor *st = gguf_find(&src, n);
            OT *o = &ot[(il - l0) * nk + k]; strcpy(o->name, n);
            o->ne[0] = st->ne[0]; o->ne[1] = st->ne[1]; o->ne[2] = E;
            int bits = !strcmp(kinds[k], "down") ? bits_dn : bits_gu;
            o->type = bits == 2 ? GT_Q2R : GT_Q3R;
            o->nbytes = (size_t)E * st->ne[1] * (st->ne[0] / 64) * (bits == 2 ? 20 : 28);
        }
    }
    // write header
    uint32_t ver = 3; uint64_t nt = n_t, nkv = 1;
    fwrite("GGUF", 1, 4, f); fwrite(&ver, 4, 1, f); fwrite(&nt, 8, 1, f); fwrite(&nkv, 8, 1, f);
    { const char *k = "general.alignment"; uint64_t l = strlen(k); uint32_t t = 4, v = 32; fwrite(&l, 8, 1, f); fwrite(k, 1, l, f); fwrite(&t, 4, 1, f); fwrite(&v, 4, 1, f); }
    uint64_t off = 0;
    for (int i = 0; i < n_t; i++) {
        uint64_t l = strlen(ot[i].name); uint32_t nd = 3, ty = ot[i].type;
        fwrite(&l, 8, 1, f); fwrite(ot[i].name, 1, l, f); fwrite(&nd, 4, 1, f); fwrite(ot[i].ne, 8, 3, f); fwrite(&ty, 4, 1, f); fwrite(&off, 8, 1, f);
        off += (ot[i].nbytes + 31) & ~(size_t)31;
    }
    long pos = ftell(f); while (pos % 32) { fputc(0, f); pos++; }
    for (int il = l0; il < n_layer; il++)
        for (int k = 0; k < nk; k++) {
            OT *o = &ot[(il - l0) * nk + k]; const GTensor *st = gguf_find(&src, o->name);
            char in[128]; snprintf(in, sizeof in, "%s.in_sum2", o->name); const GTensor *is2 = gguf_find(&imx, in);
            snprintf(in, sizeof in, "%s.counts", o->name); const GTensor *cnt = gguf_find(&imx, in);
            int K = st->ne[0], M = st->ne[1], E = o->ne[2], bits = !strcmp(kinds[k], "down") ? bits_dn : bits_gu;
            size_t per_src = st->nbytes / st->ne[2], per_dst = o->nbytes / E;
            uint8_t *out = malloc(o->nbytes);
            #pragma omp parallel for schedule(dynamic, 1)
            for (int e = 0; e < E; e++) {
                int se = keep[il * 512 + e];
                float *Wf = malloc((size_t)M * K * 4), imp[4096]; const float *ip = NULL;
                dequant_row(st->type, st->data + per_src * se, Wf, (int64_t)M * K);
                if (is2 && cnt) {
                    float c = ((const float *)cnt->data)[se];
                    if (c > 0) { const float *s2 = (const float *)is2->data + (size_t)se * K; for (int i = 0; i < K; i++) imp[i] = s2[i] / c; ip = imp; }
                }
                quant_mat(Wf, M, K, ip, bits, out + per_dst * e);
                free(Wf);
            }
            fwrite(out, 1, o->nbytes, f);
            size_t pad = ((o->nbytes + 31) & ~(size_t)31) - o->nbytes; for (size_t i = 0; i < pad; i++) fputc(0, f);
            free(out);
            fprintf(stderr, "layer %d %s: %d experts, Q%dR, %.1f MB\n", il, kinds[k], E, bits, o->nbytes / 1e6);
        }
    fclose(f);
    return 0;
}
