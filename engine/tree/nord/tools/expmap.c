// expmap SRC TARGET OUT: for every layer, which source expert each TARGET expert is (nearest router row).
// OUT: int32 n_layer, int32 E, then n_layer*E int32 source indices. Used to load a subset of a full-expert side file.
#include "../nord.h"
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: expmap SRC TARGET OUT\n"); return 1; }
    GGUF src, tgt; if (gguf_open(&src, argv[1]) || gguf_open(&tgt, argv[2])) return 1;
    int L = gguf_u32(&tgt, "qwen4exp.block_count", 40), E = 0; int *map = NULL;
    for (int il = 0; il < L; il++) {
        char n[96]; snprintf(n, sizeof n, "blk.%d.ffn_gate_inp.weight", il);
        const GTensor *rt = gguf_find(&tgt, n), *rs = gguf_find(&src, n);
        if (rt->type != GT_F32 || rs->type != GT_F32) { fprintf(stderr, "router not f32\n"); return 1; }
        int K = rt->ne[0]; E = rt->ne[1]; if (!map) map = malloc(sizeof(int) * L * E);
        for (int e = 0; e < E; e++) {
            const float *a = (const float *)rt->data + (size_t)e * K; int best = -1; double bd = 1e30;
            for (int s = 0; s < rs->ne[1]; s++) { const float *b = (const float *)rs->data + (size_t)s * K; double d = 0;
                for (int i = 0; i < K; i++) { double t = a[i] - b[i]; d += t * t; } if (d < bd) { bd = d; best = s; } }
            if (bd > 1e-6) fprintf(stderr, "layer %d expert %d: distance %g\n", il, e, bd);
            map[il * E + e] = best;
        }
    }
    FILE *f = fopen(argv[3], "wb"); fwrite(&L, 4, 1, f); fwrite(&E, 4, 1, f); fwrite(map, 4, (size_t)L * E, f); fclose(f);
    printf("wrote %s: %d layers x %d experts\n", argv[3], L, E); return 0;
}
