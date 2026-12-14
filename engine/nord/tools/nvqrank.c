// Per-layer expert rank file (hottest first) for nord --nvq-rank.
//   nvqrank IMATRIX.gguf OUT.bin                 rank from imatrix expert counts
//   nvqrank -c OUT.bin [-i IMATRIX.gguf] CNT...  rank from NORD_ROUTELOG router-pick logs (summed); the imatrix share,
//                                                weighted by env NVQ_PRIOR (default 0.2), breaks ties and covers unseen experts
//   nvqrank -e RANK.bin HOT CNT...               score a rank on held-out logs: share of picks outside the HOT hottest
// Rank file: int n_layer, int n_expert, then n_layer x n_expert expert ids.  Log file: int 64, int 512, then 64x512 uint32 counts.
#include "../nord.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define LMAX 64
#define EMAX 512
static const double *score_g;
static int cmp(const void *a, const void *b) { double x = score_g[*(const int *)a], y = score_g[*(const int *)b]; return x < y ? 1 : x > y ? -1 : *(const int *)a - *(const int *)b; }
static double cnt[LMAX][EMAX];
static int load_logs(int n, char **files) {   // sum logs into cnt; returns the number of layers with picks
    int L = 0;
    for (int i = 0; i < n; i++) {
        FILE *f = fopen(files[i], "rb"); int h[2]; static unsigned c[LMAX][EMAX];
        if (!f || fread(h, 4, 2, f) != 2 || h[0] != LMAX || h[1] != EMAX || fread(c, 4, LMAX * EMAX, f) != LMAX * EMAX) { fprintf(stderr, "bad log %s\n", files[i]); exit(1); }
        fclose(f);
        for (int l = 0; l < LMAX; l++) for (int e = 0; e < EMAX; e++) { cnt[l][e] += c[l][e]; if (c[l][e] && l + 1 > L) L = l + 1; }
    }
    return L;
}
static void write_rank(const char *out, int L, int E, const int *rank) {
    FILE *f = fopen(out, "wb"); int h[2] = { L, E }; fwrite(h, 4, 2, f); fwrite(rank, 4, (size_t)L * E, f); fclose(f);
    fprintf(stderr, "wrote %s: %d layers x %d experts\n", out, L, E);
}
int main(int argc, char **argv) {
    if (argc < 3) return 1;
    if (!strcmp(argv[1], "-e")) {   // evaluate
        FILE *f = fopen(argv[2], "rb"); int h[2]; if (!f || fread(h, 4, 2, f) != 2) return 1;
        int *rank = malloc(4 * (size_t)h[0] * h[1]); if (fread(rank, 4, (size_t)h[0] * h[1], f) != (size_t)h[0] * h[1]) return 1; fclose(f);
        int hot = atoi(argv[3]); load_logs(argc - 4, argv + 4);
        double tot = 0, cold = 0;
        for (int l = 0; l < h[0]; l++) {
            for (int e = 0; e < h[1]; e++) tot += cnt[l][e];
            for (int r = hot; r < h[1]; r++) cold += cnt[l][rank[l * h[1] + r]];
        }
        // picks per token = n_layer x 8, so cold experts per token = cold / (tot / n_layer / 8) ... / 1 token
        double toks = tot / h[0] / 8;
        printf("hot %d: cold %.2f%% of picks, %.2f cold experts/token (%.0f tokens)\n", hot, 100 * cold / tot, cold / toks, toks);
        return 0;
    }
    if (!strcmp(argv[1], "-c")) {   // from router logs
        const char *out = argv[2]; int a = 3; const char *im = NULL;
        if (a < argc && !strcmp(argv[a], "-i")) { im = argv[a + 1]; a += 2; }
        int L = load_logs(argc - a, argv + a); if (L > 40) L = 40;   // layer 40 is the MTP head: its experts are not in the .nvq
        int E = 256; double w = getenv("NVQ_PRIOR") ? atof(getenv("NVQ_PRIOR")) : 0.2;
        GGUF g; int have = im && !gguf_open(&g, im);
        int *rank = malloc(sizeof(int) * L * E); double sc[EMAX];
        for (int l = 0; l < L; l++) {
            double s = 0; for (int e = 0; e < E; e++) s += cnt[l][e];
            for (int e = 0; e < E; e++) sc[e] = s > 0 ? cnt[l][e] / s : 0;
            if (have) {
                char n[96]; snprintf(n, sizeof n, "blk.%d.ffn_gate_exps.weight.counts", l); const GTensor *t = gguf_find(&g, n);
                if (t) { const float *c = (const float *)t->data; double si = 0; for (int e = 0; e < E; e++) si += c[e]; for (int e = 0; e < E; e++) sc[e] += w * c[e] / si; }
            }
            score_g = sc; for (int e = 0; e < E; e++) rank[l * E + e] = e;
            qsort(rank + l * E, E, sizeof(int), cmp);
        }
        write_rank(out, L, E, rank);
        return 0;
    }
    GGUF g; if (gguf_open(&g, argv[1])) return 1;
    int L = 0, E = 0; int *rank = NULL; double sc[EMAX];
    for (int il = 0; il < LMAX; il++) {
        char n[96]; snprintf(n, sizeof n, "blk.%d.ffn_gate_exps.weight.counts", il); const GTensor *t = gguf_find(&g, n);
        if (!t) break;
        E = (int)(t->nbytes / 4); rank = realloc(rank, sizeof(int) * (L + 1) * E);
        for (int e = 0; e < E; e++) { sc[e] = ((const float *)t->data)[e]; rank[L * E + e] = e; }
        score_g = sc; qsort(rank + L * E, E, sizeof(int), cmp); L++;
    }
    write_rank(argv[2], L, E, rank);
    return 0;
}
