// Requantize dense matrices from the source model into nord's int-accumulating layouts (imatrix-weighted).
//   dquant SRC.gguf IMATRIX.gguf OUT.gguf "pattern:fmt,pattern:fmt,..."
// fmt: q4s (4-bit, int8 sub-scale per 32, f32 scale per (row, 256))  or  q8s (8-bit, f32 scale per (row, 64)).
// A tensor is taken by the first pattern that is a substring of its name (2-D tensors only). OUT holds only those tensors,
// already 4-row interleaved; nord loads it with --dense OUT and uses it in place of the model's copies.
// Q4S per (4-row group, 256 block): 4 x f32 d | 8 chunks x 4 rows int8 sc | 8 chunks x 64 B codes   (560 B)
//   chunk code layout = Q4X4 lane layout: 16 B c (0..3), byte 4r+j: lo nibble w[r][32ch+4c+j], hi nibble w[r][32ch+16+4c+j];
//   nibbles signed 4-bit.  w = d[r] * sc[ch][r] * q
// Q8S (64) per (4-row group, 64 block): 4 x f32 d | 16 lane groups g: rows 0..3 x 4 int8 (k = 4g..4g+3)   (272 B)
#include "../nord.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

// best signed 4-bit scale for 32 values (weights w): codes in [-8, 7], weighted least-squares scale per candidate
static float fit32(const float *x, const float *w) {
    float amax = 0, mx = 0; for (int i = 0; i < 32; i++) if (fabsf(x[i]) > amax) { amax = fabsf(x[i]); mx = x[i]; }
    if (amax < 1e-20f) return 0;
    float best = INFINITY, bd = mx / -8;
    for (int is = -10; is <= 10; is++) {
        float id = (-8 + 0.1f * is) / mx; double sxl = 0, sll = 0;
        for (int i = 0; i < 32; i++) { int l = (int)lrintf(x[i] * id); l = l < -8 ? -8 : l > 7 ? 7 : l; sxl += w[i] * x[i] * l; sll += w[i] * l * l; }
        if (sll <= 0) continue;
        float d = (float)(sxl / sll); double err = 0;
        for (int i = 0; i < 32; i++) { int l = (int)lrintf(x[i] / d); l = l < -8 ? -8 : l > 7 ? 7 : l; float e = d * l - x[i]; err += w[i] * e * e; }
        if (err < best) { best = err; bd = d; }
    }
    return bd;
}

static int SCMAX = 63;   // q4s: 6-bit sub-scales; q4t: 4-bit (the kernel folds them into the int8 weights)
static void q4s_row(const float *x, const float *imp, int K, float *d_out, int8_t *sc_out, int8_t *q_out) {
    double s2 = 0; for (int i = 0; i < K; i++) s2 += x[i] * x[i]; float sigma2 = (float)(2 * s2 / K);
    for (int b = 0; b < K / 256; b++) {
        const float *xb = x + 256 * b; float w[256], s[8], smax = 0;
        for (int i = 0; i < 256; i++) w[i] = (imp ? imp[256 * b + i] : 1.f) * sqrtf(sigma2 + xb[i] * xb[i]) + 1e-12f;
        for (int c = 0; c < 8; c++) { s[c] = fit32(xb + 32 * c, w + 32 * c); if (fabsf(s[c]) > smax) smax = fabsf(s[c]); }
        float D = smax / SCMAX; int8_t sc[8]; int8_t q[256];
        for (int it = 0; it < 2; it++) {
            for (int c = 0; c < 8; c++) { int v = D ? (int)lrintf(s[c] / D) : 0; sc[c] = v < -SCMAX ? -SCMAX : v > SCMAX ? SCMAX : v; }
            for (int i = 0; i < 256; i++) { float e = D * sc[i / 32]; int l = e ? (int)lrintf(xb[i] / e) : 0; q[i] = l < -8 ? -8 : l > 7 ? 7 : l; }
            double num = 0, den = 0;   // refit D for these sub-scales and codes
            for (int i = 0; i < 256; i++) { float t = (float)sc[i / 32] * q[i]; num += w[i] * xb[i] * t; den += w[i] * t * t; }
            if (den > 0) D = (float)(num / den);
        }
        d_out[b] = D; memcpy(sc_out + 8 * b, sc, 8); memcpy(q_out + 256 * b, q, 256);
    }
}

static const char *fmt_of(const char *name, char **pats, char **fmts, int np) {
    for (int i = 0; i < np; i++) if (strstr(name, pats[i])) return fmts[i];
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: dquant SRC IMATRIX OUT pattern:fmt,...\n"); return 1; }
    GGUF src, imx; if (gguf_open(&src, argv[1]) || gguf_open(&imx, argv[2])) return 1;
    char *pats[64], *fmts[64]; int np = 0; char *spec = strdup(argv[4]);
    for (char *t = strtok(spec, ","); t && np < 64; t = strtok(NULL, ",")) { char *c = strchr(t, ':'); *c = 0; pats[np] = t; fmts[np++] = c + 1; }
    typedef struct { const GTensor *t; const char *fmt; int type; size_t nbytes; } OT;
    OT *ot = calloc(src.n_t, sizeof(OT)); int n = 0;
    for (int i = 0; i < src.n_t; i++) {
        const GTensor *t = &src.t[i]; if (t->ndim != 2 || t->ne[1] % 4) continue;
        const char *f = fmt_of(t->name, pats, fmts, np); if (!f) continue;
        int K = t->ne[0], M = t->ne[1];
        if ((!strcmp(f, "q4s") || !strcmp(f, "q4t")) && K % 256 == 0) { ot[n].type = !strcmp(f, "q4t") ? GT_Q4T : GT_Q4S; ot[n].nbytes = (size_t)M / 4 * (K / 256) * 560; }
        else if (!strcmp(f, "q8s") && K % 64 == 0) { ot[n].type = GT_Q8S; ot[n].nbytes = (size_t)M / 4 * (K / 64) * 272; }
        else continue;
        ot[n].t = t; ot[n].fmt = f; n++;
    }
    FILE *f = fopen(argv[3], "wb");
    uint32_t ver = 3; uint64_t nt = n, nkv = 1;
    fwrite("GGUF", 1, 4, f); fwrite(&ver, 4, 1, f); fwrite(&nt, 8, 1, f); fwrite(&nkv, 8, 1, f);
    { const char *k = "general.alignment"; uint64_t l = strlen(k); uint32_t t = 4, v = 32; fwrite(&l, 8, 1, f); fwrite(k, 1, l, f); fwrite(&t, 4, 1, f); fwrite(&v, 4, 1, f); }
    uint64_t off = 0;
    for (int i = 0; i < n; i++) {
        uint64_t l = ot[i].t->nlen; uint32_t nd = 2, ty = ot[i].type; int64_t ne[2] = { ot[i].t->ne[0], ot[i].t->ne[1] };
        fwrite(&l, 8, 1, f); fwrite(ot[i].t->name, 1, l, f); fwrite(&nd, 4, 1, f); fwrite(ne, 8, 2, f); fwrite(&ty, 4, 1, f); fwrite(&off, 8, 1, f);
        off += (ot[i].nbytes + 31) & ~(size_t)31;
    }
    long pos = ftell(f); while (pos % 32) { fputc(0, f); pos++; }
    double tot = 0;
    for (int i = 0; i < n; i++) {
        const GTensor *t = ot[i].t; int K = t->ne[0], M = t->ne[1]; size_t srb = gt_row_bytes(t->type, K);
        char nm[200]; snprintf(nm, sizeof nm, "%.*s.in_sum2", t->nlen, t->name); const GTensor *is2 = gguf_find(&imx, nm);
        snprintf(nm, sizeof nm, "%.*s.counts", t->nlen, t->name); const GTensor *cnt = gguf_find(&imx, nm);
        float *imp = NULL;
        if (is2 && cnt && ((const float *)cnt->data)[0] > 0) { imp = malloc(K * 4); float c = ((const float *)cnt->data)[0]; for (int k = 0; k < K; k++) imp[k] = ((const float *)is2->data)[k] / c; }
        uint8_t *out = calloc(1, ot[i].nbytes);
        if (ot[i].type == GT_Q4S || ot[i].type == GT_Q4T) {
            SCMAX = ot[i].type == GT_Q4T ? 15 : 63;
            const int nb = K / 256; const size_t gs = (size_t)nb * 560;
            #pragma omp parallel for schedule(dynamic, 16)
            for (int r = 0; r < M; r++) {
                float *x = malloc(K * 4), *d = malloc(nb * 4); int8_t *sc = malloc(nb * 8), *q = malloc(K);
                dequant_row(t->type, t->data + srb * r, x, K);
                q4s_row(x, imp, K, d, sc, q);
                for (int b = 0; b < nb; b++) {
                    uint8_t *o = out + (size_t)(r / 4) * gs + (size_t)b * 560; int rr = r & 3;
                    memcpy(o + 4 * rr, &d[b], 4);
                    for (int ch = 0; ch < 8; ch++) {
                        o[16 + 4 * ch + rr] = (uint8_t)sc[8 * b + ch];
                        const int8_t *qq = q + 256 * b + 32 * ch; uint8_t *cd = o + 48 + 64 * ch;
                        for (int c = 0; c < 4; c++) for (int j = 0; j < 4; j++)
                            cd[16 * c + 4 * rr + j] = (uint8_t)((qq[4 * c + j] & 15) | ((qq[16 + 4 * c + j] & 15) << 4));
                    }
                }
                free(x); free(d); free(sc); free(q);
            }
        } else {
            const int nb = K / 64; const size_t gs = (size_t)nb * 272;
            #pragma omp parallel for schedule(dynamic, 16)
            for (int r = 0; r < M; r++) {
                float *x = malloc(K * 4); dequant_row(t->type, t->data + srb * r, x, K);
                for (int b = 0; b < nb; b++) {
                    uint8_t *o = out + (size_t)(r / 4) * gs + (size_t)b * 272; int rr = r & 3; const float *xb = x + 64 * b;
                    float amax = 0; for (int j = 0; j < 64; j++) amax = fmaxf(amax, fabsf(xb[j]));
                    float d = amax / 127, id = d ? 1 / d : 0; memcpy(o + 4 * rr, &d, 4);
                    for (int j = 0; j < 64; j++) o[16 + 16 * (j >> 2) + 4 * rr + (j & 3)] = (uint8_t)(int8_t)lrintf(xb[j] * id);
                }
                free(x);
            }
        }
        fwrite(out, 1, ot[i].nbytes, f);
        size_t pad = ((ot[i].nbytes + 31) & ~(size_t)31) - ot[i].nbytes; for (size_t p = 0; p < pad; p++) fputc(0, f);
        free(out); free(imp); tot += ot[i].nbytes;
        fprintf(stderr, "%.*s %s %s -> %.1f MB%s\n", t->nlen, t->name, gt_name(t->type), ot[i].fmt, ot[i].nbytes / 1e6, imp ? "" : " (no imatrix)");
    }
    fclose(f); fprintf(stderr, "wrote %s: %d tensors, %.1f MB\n", argv[3], n, tot / 1e6);
    return 0;
}
