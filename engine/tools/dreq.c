// Dense tensors -> nord Q3R/Q2R (same fit as tools/requant, imatrix-weighted), for --dense.
//   dreq SRC_Q8.gguf OUT.gguf BITS REGEX [IMATRIX.gguf ...]
#define main requant_main_unused
#include "requant.c"
#undef main
#include <regex.h>
int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: dreq SRC OUT BITS REGEX [IMATRIX...]\n"); return 1; }
    GGUF src; if (gguf_open(&src, argv[1])) return 1;
    int bits = atoi(argv[3]); regex_t rx; if (regcomp(&rx, argv[4], REG_EXTENDED | REG_NOSUB)) return 1;
    int nim = argc - 5; GGUF *im = calloc(nim > 0 ? nim : 1, sizeof(GGUF));
    for (int i = 0; i < nim; i++) if (gguf_open(&im[i], argv[5 + i])) return 1;
    typedef struct { const GTensor *t; size_t nbytes; char name[160]; } OT; OT *ot = calloc(src.n_t, sizeof(OT)); int n = 0;
    for (int i = 0; i < src.n_t; i++) {
        const GTensor *t = &src.t[i];
        char tn[160]; snprintf(tn, sizeof tn, "%.*s", t->nlen, t->name);
        if (regexec(&rx, tn, 0, NULL, 0)) continue;
        if (t->ne[0] % 64 || t->ne[1] % 4) { fprintf(stderr, "skip %s (shape)\n", tn); continue; }
        ot[n].t = t; strcpy(ot[n].name, tn); ot[n].nbytes = (size_t)t->ne[1] * (t->ne[0] / 64) * (bits == 2 ? 20 : 28); n++;
    }
    FILE *f = fopen(argv[2], "wb"); uint32_t ver = 3; uint64_t nt = n, nkv = 1;
    fwrite("GGUF", 1, 4, f); fwrite(&ver, 4, 1, f); fwrite(&nt, 8, 1, f); fwrite(&nkv, 8, 1, f);
    { const char *k = "general.alignment"; uint64_t l = strlen(k); uint32_t ty = 4, v = 32; fwrite(&l, 8, 1, f); fwrite(k, 1, l, f); fwrite(&ty, 4, 1, f); fwrite(&v, 4, 1, f); }
    uint64_t off = 0;
    for (int i = 0; i < n; i++) {
        uint64_t l = strlen(ot[i].name); uint32_t nd = 2, ty = bits == 2 ? GT_Q2R : GT_Q3R; int64_t ne[2] = { ot[i].t->ne[0], ot[i].t->ne[1] };
        fwrite(&l, 8, 1, f); fwrite(ot[i].name, 1, l, f); fwrite(&nd, 4, 1, f); fwrite(ne, 8, 2, f); fwrite(&ty, 4, 1, f); fwrite(&off, 8, 1, f);
        off += (ot[i].nbytes + 31) & ~(size_t)31;
    }
    long pos = ftell(f); while (pos % 32) { fputc(0, f); pos++; }
    for (int i = 0; i < n; i++) {
        const GTensor *t = ot[i].t; int K = t->ne[0], M = t->ne[1];
        char nm[160]; const GTensor *s2 = NULL, *c = NULL;
        for (int j = 0; j < nim && !s2; j++) { snprintf(nm, sizeof nm, "%s.in_sum2", ot[i].name); s2 = gguf_find(&im[j], nm); snprintf(nm, sizeof nm, "%s.counts", ot[i].name); c = gguf_find(&im[j], nm); }
        float *imp = NULL;
        if (s2) { float cc = c ? ((const float *)c->data)[0] : 1; if (cc < 1) cc = 1; imp = malloc(K * 4); for (int k = 0; k < K; k++) imp[k] = ((const float *)s2->data)[k] / cc; }
        uint8_t *out = malloc(ot[i].nbytes); size_t rb4 = (size_t)(K / 64) * (bits == 2 ? 80 : 112);
        #pragma omp parallel for schedule(dynamic, 16)
        for (int g = 0; g < M / 4; g++) {
            float *W = malloc((size_t)4 * K * 4);
            dequant_row(t->type, (const uint8_t *)t->data + (size_t)4 * g * (t->nbytes / M), W, (int64_t)4 * K);
            quant_mat(W, 4, K, imp, bits, out + rb4 * g); free(W);
        }
        fwrite(out, 1, ot[i].nbytes, f); size_t pad = ((ot[i].nbytes + 31) & ~(size_t)31) - ot[i].nbytes; for (size_t k = 0; k < pad; k++) fputc(0, f);
        fprintf(stderr, "%s Q%dR %.1f MB imat %d\n", ot[i].name, bits, ot[i].nbytes / 1e6, imp != NULL); free(out); free(imp);
    }
    fclose(f); return 0;
}
