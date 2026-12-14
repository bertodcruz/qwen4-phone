// Copy tensors out of a gguf into a small side gguf (for nord --dense), raw bytes, no requantization.
//   gextract SRC.gguf OUT.gguf TYPES [EXCLUDE_SUBSTR,...]
// TYPES: comma list of gguf type names to take (e.g. "IQ4_NL,Q4_1"); a tensor is taken if its type is listed and its
// name contains none of the exclude substrings (experts are always skipped).
#include "../nord.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: gextract SRC OUT TYPES [EXCLUDES]\n"); return 1; }
    GGUF g; if (gguf_open(&g, argv[1])) return 1;
    char types[256]; snprintf(types, sizeof types, ",%s,", argv[3]);
    char ex[1024] = ""; if (argc > 4) snprintf(ex, sizeof ex, "%s", argv[4]);
    int *take = calloc(g.n_t, sizeof(int)); int nt = 0; size_t tot = 0;
    for (int i = 0; i < g.n_t; i++) {
        const GTensor *t = &g.t[i]; char nm[256]; snprintf(nm, sizeof nm, "%.*s", t->nlen, t->name);
        char tn[40]; snprintf(tn, sizeof tn, ",%s,", gt_name(t->type));
        if (!strstr(types, tn) || strstr(nm, "_exps.")) continue;
        if (getenv("GX_INC") && !strstr(nm, getenv("GX_INC"))) continue;   // only names containing GX_INC
        int skip = 0; char exc[1024]; strcpy(exc, ex);
        for (char *e = strtok(exc, ","); e; e = strtok(NULL, ",")) if (*e && strstr(nm, e)) skip = 1;
        if (skip) continue;
        take[i] = 1; nt++; tot += t->nbytes;
    }
    FILE *f = fopen(argv[2], "wb"); if (!f) { perror("out"); return 1; }
    uint32_t ver = 3; uint64_t n64 = nt, nkv = 1;
    fwrite("GGUF", 1, 4, f); fwrite(&ver, 4, 1, f); fwrite(&n64, 8, 1, f); fwrite(&nkv, 8, 1, f);
    { const char *k = "general.alignment"; uint64_t l = strlen(k); uint32_t ty = 4, v = 32; fwrite(&l, 8, 1, f); fwrite(k, 1, l, f); fwrite(&ty, 4, 1, f); fwrite(&v, 4, 1, f); }
    uint64_t off = 0;
    for (int i = 0; i < g.n_t; i++) if (take[i]) {
        const GTensor *t = &g.t[i];
        uint64_t l = t->nlen; uint32_t nd = t->ndim, ty = t->type;
        fwrite(&l, 8, 1, f); fwrite(t->name, 1, l, f); fwrite(&nd, 4, 1, f);
        for (uint32_t d = 0; d < nd; d++) { uint64_t ne = t->ne[d]; fwrite(&ne, 8, 1, f); }
        fwrite(&ty, 4, 1, f); fwrite(&off, 8, 1, f);
        off += (t->nbytes + 31) & ~(size_t)31;
    }
    long pos = ftell(f); while (pos % 32) { fputc(0, f); pos++; }
    for (int i = 0; i < g.n_t; i++) if (take[i]) {
        const GTensor *t = &g.t[i];
        fwrite(t->data, 1, t->nbytes, f);
        size_t pad = ((t->nbytes + 31) & ~(size_t)31) - t->nbytes; for (size_t p = 0; p < pad; p++) fputc(0, f);
        fprintf(stderr, "  %-44.*s %-7s %8.1f MB\n", t->nlen, t->name, gt_name(t->type), t->nbytes / 1e6);
    }
    fclose(f);
    fprintf(stderr, "wrote %s: %d tensors, %.1f MB\n", argv[2], nt, tot / 1e6);
    return 0;
}
